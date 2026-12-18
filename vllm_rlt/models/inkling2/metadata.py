"""Adapt vLLM attention metadata for Inkling capture, replay, and short convolution."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from types import MethodType
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.models.inkling.nvidia.sconv_swa_attn import (
    InklingSconvMetadata,
    InklingSconvMetadataBuilder,
)
from vllm.models.inkling2.nvidia.attention import Inkling2AttentionMetadataBuilder
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import num_compute_units

from vllm_rlt.worker.cuda_graph import same_tensor_view
from vllm_rlt.worker.loop_execution import loop_execution

if TYPE_CHECKING:
    from vllm.models.inkling2.nvidia.attention import Inkling2Attention
    from vllm.v1.attention.backend import AttentionMetadataBuilder, CommonAttentionMetadata
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata
    from vllm.v1.worker.utils import AttentionGroup

sconv_sequence_metadata: ContextVar[dict[tuple[int, int, int], InklingSconvMetadata] | None] = (
    ContextVar("rlt_sconv_sequence_metadata", default=None)
)
inkling_attn_metadata: ContextVar[dict[tuple[Any, ...], Any] | None] = ContextVar(
    "rlt_inkling_attn_metadata", default=None
)


def _share_sconv_sequence_metadata(builder: AttentionMetadataBuilder) -> None:
    if type(builder) is not InklingSconvMetadataBuilder or getattr(
        builder, "_rlt_shared_sequence", False
    ):
        return
    native = builder.build

    def build(
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> InklingSconvMetadata:
        common = common_attn_metadata
        cache = sconv_sequence_metadata.get()
        if cache is None:
            return native(common_prefix_len, common, fast_build)
        key = (id(common.query_start_loc), common.num_reqs, common.slot_mapping.shape[0])
        source = cache.get(key)
        if source is not None:
            return InklingSconvMetadata(
                block_table=common.block_table_tensor,
                slot_mapping=common.slot_mapping,
                seq_idx=source.seq_idx,
                query_start=source.query_start,
            )
        result = native(common_prefix_len, common, fast_build)
        cache[key] = result
        return result

    builder.build = build  # type: ignore[method-assign]
    builder._rlt_shared_sequence = True  # type: ignore[attr-defined]


def _share_inkling_attn_metadata(builder: Inkling2AttentionMetadataBuilder) -> None:
    if getattr(builder, "_rlt_shared_attn", False):
        return
    native = builder.build

    def build(
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Any:
        common = common_attn_metadata
        cache = inkling_attn_metadata.get()
        if (
            cache is None
            or builder.aot_schedule
            or builder.dcp_world_size > 1
            or builder.rswa_window is not None
            or common.mm_req_doc_ranges is not None
            or isinstance(common.causal, torch.Tensor)
        ):
            return native(common_prefix_len, common, fast_build)
        key = (
            id(common.query_start_loc),
            common.num_reqs,
            common.num_actual_tokens,
            common.max_query_len,
            common.max_seq_len,
            common.causal,
            builder.reorder_batch_threshold,
            builder.use_full_cuda_graph,
            builder.max_num_splits,
            builder.max_cudagraph_size,
        )
        source = cache.get(key)
        if source is not None:
            return builder.update_block_table(
                source,
                common.block_table_tensor,
                common.slot_mapping,
            )
        result = native(common_prefix_len, common, fast_build)
        cache[key] = result
        return result

    builder.build = build  # type: ignore[method-assign]
    builder._rlt_shared_attn = True  # type: ignore[attr-defined]


def configure_metadata_builders(group: AttentionGroup) -> None:
    for builder in group.metadata_builders:
        if type(builder) is Inkling2AttentionMetadataBuilder:
            # Inkling's relative attention never reads FlashAttention's FA3
            # schedule. Its size can differ between FULL capture and replay.
            builder.aot_schedule = False
            _share_inkling_attn_metadata(builder)
        else:
            _share_sconv_sequence_metadata(builder)


def bind_uniform_decode_plan(layer: Inkling2Attention) -> None:
    native = layer._plan_decode

    def plan(
        self: Inkling2Attention, metadata: FlashAttentionMetadata, tokens: int
    ) -> tuple[int, int, int]:
        requests, decode_tokens, splits = native(metadata, tokens)
        step = loop_execution.get()
        warming_full = (
            step is not None
            and step.cudagraph_manager is not None
            and step.cudagraph_manager.warming_up
            and not any(span.prefill for span in step.ordered_spans)
        )
        if (
            step is not None
            and splits
            and requests
            and decode_tokens == tokens
            and metadata.max_query_len == 1
            and (warming_full or get_forward_context().cudagraph_runtime_mode is CUDAGraphMode.FULL)
        ):
            work_per_split = requests * self.num_kv_heads
            splits = min(splits, cdiv(2 * num_compute_units(), work_per_split))
        return requests, decode_tokens, splits

    if not layer.is_local:
        layer._plan_decode = MethodType(plan, layer)  # type: ignore[method-assign]


@contextmanager
def use_attention_metadata(metadata: dict[str, Any]) -> Iterator[None]:
    context = get_forward_context()
    previous = context.attn_metadata
    context.attn_metadata = metadata
    try:
        yield
    finally:
        context.attn_metadata = previous


_SCONV_TOKEN_FIELDS = ("slot_mapping", "seq_idx", "query_start")


class SconvGraphMetadata:
    """Stage the SConv inputs read by captured segments, keeping attention live."""

    def __init__(self, metadata, max_reqs, persistent_storage=frozenset()):
        aliases = defaultdict(list)
        for name, value in metadata.items():
            if isinstance(value, InklingSconvMetadata):
                aliases[id(value)].append(name)
        self.bindings = []
        self.borrowed = []
        self.max_reqs = max_reqs
        self.source = None
        self.staged = None
        for names in aliases.values():
            value = metadata[names[0]]
            if all(
                getattr(value, field).untyped_storage().data_ptr() in persistent_storage
                for field in ("block_table", *_SCONV_TOKEN_FIELDS)
            ):
                self.borrowed.append((tuple(names), value))
                continue
            target = InklingSconvMetadata(
                block_table=value.block_table.new_zeros((max_reqs, value.block_table.shape[1])),
                **{name: getattr(value, name).clone() for name in _SCONV_TOKEN_FIELDS},
            )
            self.bindings.append((tuple(names), target))

    def stage(self, metadata):
        if metadata is self.source:
            return self.staged
        for names, target in self.borrowed:
            source = metadata.get(names[0])
            if not isinstance(source, InklingSconvMetadata) or any(
                metadata.get(name) is not source for name in names[1:]
            ):
                return None
            table = source.block_table
            # SConv specializes on the column count and stride. Its runtime
            # token-to-request map chooses which rows of the MRv2 table to read.
            if (
                table.shape[0] > self.max_reqs
                or not same_tensor_view(target.block_table[:1], table[:1])
                or any(
                    not same_tensor_view(getattr(target, field), getattr(source, field))
                    for field in _SCONV_TOKEN_FIELDS
                )
            ):
                return None
        sources = []
        for names, target in self.bindings:
            source = metadata.get(names[0])
            if not isinstance(source, InklingSconvMetadata) or any(
                metadata.get(name) is not source for name in names[1:]
            ):
                return None
            rows, columns = source.block_table.shape
            if (
                rows > target.block_table.shape[0]
                or columns != target.block_table.shape[1]
                or source.block_table.dtype != target.block_table.dtype
                or any(
                    getattr(source, field).shape != getattr(target, field).shape
                    or getattr(source, field).dtype != getattr(target, field).dtype
                    for field in _SCONV_TOKEN_FIELDS
                )
            ):
                return None
            sources.append(source)

        # Eager attention reads the runtime batch offsets and decode/prefill split.
        staged = dict(metadata) if self.bindings else metadata
        for (names, target), source in zip(self.bindings, sources, strict=True):
            target.block_table[: source.block_table.shape[0]].copy_(source.block_table)
            for field in _SCONV_TOKEN_FIELDS:
                getattr(target, field).copy_(getattr(source, field))
            for name in names:
                staged[name] = target
        self.source = metadata
        self.staged = staged
        return staged
