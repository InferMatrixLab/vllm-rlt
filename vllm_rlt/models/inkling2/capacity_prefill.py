"""Inkling's fixed-slot capture and live MRv2 prefill views."""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.models.inkling.nvidia.ops.sconv import sconv_seq_metadata
from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadata
from vllm.models.inkling2.nvidia.attention import Inkling2AttentionMetadata

from vllm_rlt.core.loop_types import LoopLayout
from vllm_rlt.models.inkling2.attention_adapter import (
    MIN_PREFILL_QUERY,
    attention_error,
    guard_attention_tail,
    supports_triton_attention,
)
from vllm_rlt.worker.cuda_graph import same_tensor_view
from vllm_rlt.worker.prefill import CapacityPrefill

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.models.inkling2.nvidia.loop import Inkling2LoopDecoderLayer, Inkling2LoopModel
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_rlt.config import PrefillCapacity
    from vllm_rlt.core.loop_types import LoopSpan
    from vllm_rlt.worker.model_runner import LoopModelRunner


def _supported_queries(shortest: int, longest: int) -> bool:
    # A one-token row may be classified as decode by the pinned attention builder.
    return shortest > 1 and longest >= MIN_PREFILL_QUERY


class InklingCapacityPrefill(CapacityPrefill):
    """Only Inkling requires equal synthetic queries, fresh prompts and SConv."""

    def validate(
        self, runner: LoopModelRunner, capacities: tuple[PrefillCapacity, ...]
    ) -> tuple[str, ...]:
        config = runner.vllm_config
        issues = []
        for capacity in capacities:
            query, extra = divmod(capacity.tokens, capacity.slots)
            if extra:
                issues.append(f"{capacity}: Inkling capture requires equal query lengths")
            elif not _supported_queries(query, query):
                issues.append(f"{capacity}: synthetic query {query} must be >= {MIN_PREFILL_QUERY}")
        if not supports_triton_attention(runner.device):
            issues.append("requires Inkling Triton attention on SM80+ without SM100 kernels")
        if runner.model_config.dtype != torch.bfloat16:
            issues.append("requires BF16")
        if config.cache_config.enable_prefix_caching:
            issues.append("disable prefix caching")
        if runner.extensible_kv_cache is not None:
            issues.append("requires fixed KV allocation")
        if (
            runner.pcp_manager is not None
            or runner.dcp_size != 1
            or runner.ubatch_runner is not None
        ):
            issues.append("context parallelism and microbatching are unsupported")
        if LoopLayout.from_model_config(config.model_config).early_exit:
            issues.append("requires fixed loop depth")
        if config.model_config.runner_type != "generate" or getattr(
            config.model_config, "enable_return_routed_experts", False
        ):
            issues.append("requires generation without routed expert outputs")
        model = cast("Inkling2LoopModel", runner.model.model)
        for index, layer in enumerate(model.layers):
            if error := attention_error(cast("Inkling2LoopDecoderLayer", layer).attn):
                issues.append(f"layer {index}: {error}")
                break
        return tuple(issues)

    def supports_batch(self, spans: tuple[LoopSpan, ...]) -> bool:
        if not spans or any(s.token_start or s.coda_remainder for s in spans):
            return False
        return _supported_queries(
            min(s.token_count for s in spans), max(s.token_count for s in spans)
        )

    def create_plan(
        self, runner: LoopModelRunner, capacity: PrefillCapacity, metadata: dict[str, Any]
    ) -> InklingPrefillPlan:
        return InklingPrefillPlan(runner, capacity, metadata)


def _validate_capture_attention(md: Inkling2AttentionMetadata, capacity: PrefillCapacity) -> None:
    slots = capacity.slots
    query = capacity.tokens // slots
    if not (
        md.max_query_len == capacity.tokens
        and md.num_actual_tokens == capacity.tokens
        and md.num_decode_reqs == md.num_decode_tokens == 0
        and md.query_lens_cpu.shape == md.seq_lens_cpu.shape == (slots,)
        and (md.query_lens_cpu == query).all()
        and (md.seq_lens_cpu == query).all()
    ):
        raise SystemExit(f"Incompatible Inkling prefill attention metadata for {capacity}")


class InklingPrefillPlan:
    """Borrow live KV views and own one pair of convolution row maps per bucket."""

    def __init__(
        self, runner: LoopModelRunner, capacity: PrefillCapacity, metadata: dict[str, Any]
    ) -> None:
        n, tokens = capacity.slots, capacity.tokens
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
        n, slots = batch.num_reqs, self.capacity.slots
        lengths = batch.num_scheduled_tokens
        offsets = batch.query_start_loc_np
        return bool(
            0 < n <= slots == batch.num_reqs_after_padding
            and 0 < batch.num_tokens <= self.capacity.tokens == batch.num_tokens_after_padding
            and len(lengths) == len(batch.is_prefilling_np) == n
            and len(batch.seq_lens_cpu_upper_bound) == slots
            and _supported_queries(min(lengths), max(lengths))
            and batch.max_query_len in (None, max(lengths), self.capacity.tokens)
            and len(offsets) == slots + 1
            and offsets[0] == 0
            and offsets[n] == batch.num_tokens
            and all(
                offsets[i + 1] - offsets[i] == lengths[i]
                and batch.seq_lens_cpu_upper_bound[i].item() == lengths[i]
                and batch.is_prefilling_np[i]
                for i in range(n)
            )
            and all(
                offsets[i + 1] == batch.num_tokens and batch.seq_lens_cpu_upper_bound[i].item() == 0
                for i in range(n, slots)
            )
        )

    def bind(
        self,
        batch: InputBatch,
        tables: tuple[torch.Tensor, ...],
        slots: torch.Tensor,
        groups: list[list[AttentionGroup]],
        cache: KVCacheConfig,
        *,
        build: Callable[[], dict[str, Any]],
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
            self.capacity.tokens,
        )
        return self.metadata
