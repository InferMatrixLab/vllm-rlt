"""Capture Inkling prefill with live MRv2 row offsets and fixed Short Conv buffers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from inspect import signature
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.models.inkling.nvidia.ops.sconv import sconv_seq_metadata
from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadata
from vllm.models.inkling2.nvidia.attention import Inkling2AttentionMetadata
from vllm.models.inkling2.nvidia.ops.attention import plan_decode_attention
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_rlt.core.loop_types import LoopLayout
from vllm_rlt.worker.cuda_graph import same_tensor_view

if TYPE_CHECKING:
    from vllm.models.inkling2.nvidia.loop import Inkling2LoopDecoderLayer, Inkling2LoopModel
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_rlt.worker.model_runner import LoopModelRunner

_TAIL_BLOCK = 256


def supports_triton_attention(device: torch.device) -> bool:
    from vllm.models.inkling2.nvidia.ops import use_sm100_kernels

    return (
        current_platform.is_cuda()
        and torch.cuda.get_device_capability(device)[0] >= 8
        and not use_sm100_kernels()
    )


def attention_error(attn: Any) -> str | None:
    if "_fa4_attention" in vars(attn):
        return "relative attention already overridden"
    if attn.num_kv_heads <= 0 or attn.num_heads <= 0:
        return "invalid attention head counts"
    if attn.num_heads % attn.num_kv_heads:
        return "query heads must be divisible by KV heads"
    try:
        native = signature(attn._fa4_attention)
        expected = signature(_guard_tail(attn._fa4_attention, None))
        if tuple(native.parameters) != tuple(expected.parameters):
            return "incompatible vLLM _fa4_attention signature"
        native.bind(*expected.parameters)
    except (AttributeError, TypeError, ValueError):
        return "incompatible vLLM _fa4_attention signature"
    return None


@triton.jit
def _clear_unused(
    Out,
    Lse,
    Live,
    ROW: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Captured nt is the bucket size. The native out[nt:] cleanup is
    # therefore empty even when the live kernel skips a partial last tile.
    start = tl.load(Live) + tl.program_id(0)
    if start >= T:
        return
    for offset in range(0, ROW, BLOCK):
        col = offset + tl.arange(0, BLOCK)
        tl.store(Out + start * ROW + col, 0.0, mask=col < ROW)
    for offset in range(0, ROW // D, BLOCK):
        head = offset + tl.arange(0, BLOCK)
        tl.store(Lse + head * T + start, 0.0, mask=head < ROW // D)


def _guard_tail(native, query):
    def attention(md, kv_cache, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes):
        if num_decodes or not out.is_contiguous() or not lse.is_contiguous():
            raise RuntimeError("Unsupported attention output in FULL prefill capture")
        native(md, kv_cache, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes)
        t, heads, d = out.shape
        if lse.shape != (heads, t):
            raise RuntimeError("Unexpected attention LSE layout in FULL prefill capture")
        _clear_unused[(t,)](out, lse, query[-1:], heads * d, d, t, _TAIL_BLOCK)

    return attention


@contextmanager
def guard_attention_tail(model: Any, query: torch.Tensor) -> Iterator[None]:
    """Override only these instances during capture, restoring partial installs too."""
    bound = []
    try:
        for layer in model.model.layers:
            attn = layer.attn
            if "_fa4_attention" in vars(attn):
                raise ValueError("relative attention already overridden")
            attn._fa4_attention = _guard_tail(attn._fa4_attention, query)
            bound.append(attn)
        yield
    finally:
        for attn in bound:
            del attn._fa4_attention


def prefill_shapes(
    runner: LoopModelRunner, sizes: tuple[int, ...], max_requests: int
) -> tuple[BatchExecutionDescriptor, ...]:
    """Find at most one equally split dummy batch per native token bucket."""
    config = runner.vllm_config
    if (
        not supports_triton_attention(runner.device)
        or runner.model_config.dtype != torch.bfloat16
        or config.cache_config.enable_prefix_caching
        or runner.extensible_kv_cache is not None
        or LoopLayout.from_model_config(config.model_config).early_exit
        or config.model_config.runner_type != "generate"
        or getattr(config.model_config, "enable_return_routed_experts", False)
    ):
        return ()
    model = cast("Inkling2LoopModel", runner.model.model)
    layers = [cast("Inkling2LoopDecoderLayer", layer).attn for layer in model.layers]
    if not layers or any(attention_error(attn) for attn in layers):
        return ()
    shapes = []
    for tokens in sizes:
        # MRv2 distributes dummy tokens evenly. Keep every row out of decode.
        slots = min(max_requests, tokens // 2)
        while slots and tokens % slots:
            slots -= 1
        if not slots:
            continue
        # FULL capture bounds a single live query by the entire bucket, even
        # when the synthetic queries are shorter. Every layer must use prefill.
        if any(
            plan_decode_attention(
                a.is_local, slots, tokens, a.num_heads, a.num_kv_heads, a.rel_extent
            )
            for a in layers
        ):
            continue
        shapes.append(
            BatchExecutionDescriptor(CUDAGraphMode.FULL, tokens, slots, max_query_len=tokens)
        )
    return tuple(shapes)


def _validate_capture_attention(
    md: Inkling2AttentionMetadata, capacity: BatchExecutionDescriptor
) -> None:
    slots = capacity.num_reqs
    assert slots is not None
    query = capacity.num_tokens // slots
    if not (
        md.max_query_len == capacity.num_tokens
        and md.num_actual_tokens == capacity.num_tokens
        and md.num_decode_reqs == md.num_decode_tokens == 0
        and md.query_lens_cpu.shape == md.seq_lens_cpu.shape == (slots,)
        and (md.query_lens_cpu == query).all()
        and (md.seq_lens_cpu == query).all()
    ):
        raise SystemExit(f"Incompatible Inkling prefill attention metadata for {capacity}")


class InklingPrefillPlan:
    """Borrow live KV views and own one pair of convolution row maps per bucket."""

    def __init__(
        self, runner: LoopModelRunner, capacity: BatchExecutionDescriptor, metadata: dict[str, Any]
    ) -> None:
        n, tokens = capacity.num_reqs, capacity.num_tokens
        assert n is not None
        self.capacity = capacity
        self.groups = runner.attn_groups
        self.cache = runner.kv_cache_config
        self.tables = tuple(t[:n] for t in runner.block_tables.input_block_tables)
        self.slots = runner.block_tables.slot_mappings[:, :tokens]
        self.query = runner.input_buffers.query_start_loc[: n + 1]
        self.seqs = runner.input_buffers.seq_lens[:n]
        owners = {
            name: i
            for i, group in enumerate(self.cache.kv_cache_groups)
            for name in group.layer_names
        }
        if owners.keys() != metadata.keys():
            raise ValueError("Inconsistent Inkling graph layer names")
        conv = next((v for v in metadata.values() if isinstance(v, InklingSconvMetadata)), None)
        if conv is None:
            raise ValueError(f"Missing Inkling short-convolution metadata for {capacity}")
        for buffer in (conv.seq_idx, conv.query_start):
            if (
                buffer.shape != (tokens,)
                or buffer.dtype != torch.int32
                or buffer.device != self.query.device
                or not buffer.is_contiguous()
            ):
                raise ValueError(f"Invalid Inkling short-convolution row map for {capacity}")
        self.seq_idx, self.starts = conv.seq_idx.clone(), conv.query_start.clone()
        self.metadata: dict[str, Any] = {}
        unique: dict[int, Any] = {}
        for name, value in metadata.items():
            idx = owners[name]
            if not isinstance(value, (Inkling2AttentionMetadata, InklingSconvMetadata)):
                raise ValueError(f"Unexpected metadata for Inkling layer {name}")
            if not same_tensor_view(self.tables[idx], value.block_table) or not same_tensor_view(
                self.slots[idx], value.slot_mapping
            ):
                raise ValueError(f"Invalid block table or slot mapping for {name}")
            if id(value) not in unique:
                if isinstance(value, Inkling2AttentionMetadata):
                    if not same_tensor_view(
                        self.query, value.query_start_loc
                    ) or not same_tensor_view(self.seqs, value.seq_lens):
                        raise ValueError(f"Missing live MRv2 query or sequence lengths for {name}")
                    _validate_capture_attention(value, capacity)
                    unique[id(value)] = value
                else:
                    unique[id(value)] = replace(
                        value, seq_idx=self.seq_idx, query_start=self.starts
                    )
            self.metadata[name] = unique[id(value)]
        if not any(isinstance(md, Inkling2AttentionMetadata) for md in unique.values()):
            raise ValueError(f"Missing Inkling attention metadata for {capacity}")

    def persistent_storage(self) -> set[int]:
        return {x.untyped_storage().data_ptr() for x in (self.seq_idx, self.starts)}

    def capture_scope(self, model: Any) -> AbstractContextManager[None]:
        return guard_attention_tail(model, self.query)

    def valid_geometry(self, batch: InputBatch) -> bool:
        n, slots = batch.num_reqs, self.capacity.num_reqs
        return (
            slots is not None
            and 0 < n <= slots == batch.num_reqs_after_padding
            and 0 < batch.num_tokens <= self.capacity.num_tokens == batch.num_tokens_after_padding
            and batch.max_query_len == self.capacity.max_query_len
        )

    def bind(
        self,
        batch: InputBatch,
        tables: tuple[torch.Tensor, ...],
        slots: torch.Tensor,
        groups: list[list[AttentionGroup]],
        cache: KVCacheConfig,
    ) -> dict[str, Any]:
        """Keep the captured attention views and refresh only Inkling's SConv maps."""
        if not (
            self.cache is cache
            and self.groups is groups
            and self.valid_geometry(batch)
            and same_tensor_view(self.slots, slots)
            and same_tensor_view(self.query, batch.query_start_loc)
            and same_tensor_view(self.seqs, batch.seq_lens)
            and len(tables) == len(self.tables)
            and all(map(same_tensor_view, self.tables, tables))
        ):
            raise SystemExit(f"Invalid Inkling prefill bindings for {self.capacity}")
        # Binding and replay are ordered on MRv2's model stream. Only a new
        # prepared batch rewrites these maps, after the previous replay.
        sconv_seq_metadata(
            self.query,
            batch.num_reqs,
            batch.num_tokens,
            self.seq_idx,
            self.starts,
            self.capacity.num_tokens,
        )
        return self.metadata
