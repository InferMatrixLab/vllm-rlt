"""CUDA Graph capture capabilities and recursive metadata staging for GLM-5.4."""

from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import init_logger

from vllm_rlt.worker.cuda_graph import GraphMetadata, LoopGraphCapture, same_tensor_view

if TYPE_CHECKING:
    from vllm_rlt.worker.model_runner import LoopModelRunner

logger = init_logger("vllm.rlt.glm_loop.graph")

_BUILDER_PERSISTENT_ATTRS: tuple[str, ...] = (
    # FlashMLASparseMetadataBuilder / SparseMLACommonMetadataBuilder
    "req_id_per_token_buffer",
    "topk_tokens_tensor",
    "max_model_len_tensor",
    "dummy_block_table",
    # DeepseekV32IndexerMetadataBuilder
    "decode_lens_buffer",
    "per_req_decode_lens_buffer",
    "decode_seq_lens_buffer",
    "expanded_block_table_buffer",
    "scheduler_metadata_buffer",
    "decode_indices_buffer",
    "global_decode_seq_lens_buffer",
    "compressed_slot_mapping_buffer",
    "expanded_seq_lens_buffer",
)

# Metadata fields whose presence makes FULL decode graph staging unsafe or
# requires dedicated non-BF16 staging not yet enabled.
_UNSUPPORTED_NON_NONE_ATTRS: tuple[str, ...] = (
    "prefill",
    "shardq",
    "fp8_extra_metadata",
    "wrapper",
)

# Structural scalar fields that control kernel dispatch/branching inside
# captured FULL decode graphs and must match capture time. Dynamic sequence
# length upper bounds (`max_seq_len`, `prefill_max_seq_len`,
# `prefill_total_seq_len`) and padded-decode uniformity flags
# (`requires_padding`, `decode_is_uniform`, which flip when trailing graph
# padding requests have decode_len=0 under write_max_decode_len=1) vary safely
# across decode replays, matching native vLLM `run_fullgraph`.
_STRUCTURAL_SCALAR_ATTRS: frozenset[str] = frozenset(
    {
        "num_actual_tokens",
        "num_reqs",
        "num_decodes",
        "num_decode_tokens",
        "num_prefills",
        "num_prefill_tokens",
        "block_size",
        "topk_start",
        "fp8_use_mixed_batch",
        "write_max_decode_len",
        "dcp_world_size",
        "cp_kv_cache_interleave_size",
    }
)


def _has_cuda_tensor(obj: Any) -> bool:
    if isinstance(obj, torch.Tensor):
        return obj.is_cuda
    if isinstance(obj, dict):
        return any(_has_cuda_tensor(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_has_cuda_tensor(v) for v in obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return any(_has_cuda_tensor(getattr(obj, f.name)) for f in fields(obj))
    return False


def _resolve_path(root: Any, path: tuple[str, ...]) -> Any:
    cur = root
    for attr in path:
        if cur is None:
            return None
        cur = getattr(cur, attr, None)
    return cur


def _clone_and_bind_dataclass(
    value: Any,
    persistent_storage: set[int],
    prefix: tuple[str, ...],
    borrowed: list[tuple[tuple[str, ...], torch.Tensor]],
    copied: list[tuple[tuple[str, ...], torch.Tensor]],
    subtypes: list[tuple[tuple[str, ...], type]],
    scalars: list[tuple[tuple[str, ...], Any]],
) -> tuple[Any, bool]:
    """Recursively bind CUDA tensors in a dataclass, failing closed on unsupported fields."""
    if not is_dataclass(value) or isinstance(value, type):
        return value, False

    for forbidden in _UNSUPPORTED_NON_NONE_ATTRS:
        if getattr(value, forbidden, None) is not None:
            return value, False
    bank_sched = getattr(value, "bank_scheduler_metadata", None)
    if isinstance(bank_sched, dict) and bank_sched:
        return value, False

    updates: dict[str, Any] = {}
    for f in fields(value):
        attr_val = getattr(value, f.name)
        path = (*prefix, f.name)
        if f.name in _STRUCTURAL_SCALAR_ATTRS:
            scalars.append((path, attr_val))
        if attr_val is None:
            continue
        if isinstance(attr_val, torch.Tensor):
            if not attr_val.is_cuda:
                continue
            if attr_val.untyped_storage().data_ptr() in persistent_storage:
                borrowed.append((path, attr_val))
            else:
                buf = attr_val.clone()
                copied.append((path, buf))
                updates[f.name] = buf
        elif is_dataclass(attr_val) and not isinstance(attr_val, type):
            subtypes.append((path, type(attr_val)))
            staged_sub, ok = _clone_and_bind_dataclass(
                attr_val, persistent_storage, path, borrowed, copied, subtypes, scalars
            )
            if not ok:
                return value, False
            if staged_sub is not attr_val:
                updates[f.name] = staged_sub
        elif isinstance(attr_val, (dict, list, tuple)):
            if _has_cuda_tensor(attr_val):
                # Do not silently skip CUDA tensors inside dynamic containers.
                return value, False

    staged = replace(value, **updates) if updates else value
    return staged, True


class GlmLoopFullGraphMetadata:
    """Recursive FULL-decode metadata stager for FlashMLA Sparse + DeepSeek V3.2 Indexer.

    Borrows persistent MRv2/builder buffers with exact view validation on every
    replay, clones and copies any non-persistent CUDA tensors, validates
    structural scalar invariants while allowing dynamic `max_seq_len`, and fails
    closed (`return None`) on any unexpected prefill, FP8 extra metadata, shardq,
    shape/stride mismatch, or nested type change.
    """

    def __init__(
        self,
        metadata: dict[str, Any],
        staged_metadata: dict[str, Any],
        bindings: list[
            tuple[
                str,
                type,
                tuple[tuple[tuple[str, ...], torch.Tensor], ...],
                tuple[tuple[tuple[str, ...], torch.Tensor], ...],
                tuple[tuple[tuple[str, ...], type], ...],
                tuple[tuple[tuple[str, ...], Any], ...],
            ]
        ],
        aliases: list[tuple[str, str]],
    ) -> None:
        self.source: dict[str, Any] = metadata
        self.metadata = staged_metadata
        self.bindings = bindings
        self.aliases = aliases
        self.staged: dict[str, Any] | None = staged_metadata

    @classmethod
    def try_create(
        cls,
        metadata: dict[str, Any],
        persistent_storage: set[int],
    ) -> GlmLoopFullGraphMetadata | None:
        staged_metadata: dict[str, Any] = {}
        bindings = []
        aliases: list[tuple[str, str]] = []
        by_source: dict[int, tuple[str, Any]] = {}

        for layer, value in metadata.items():
            if id(value) not in by_source:
                borrowed: list[tuple[tuple[str, ...], torch.Tensor]] = []
                copied: list[tuple[tuple[str, ...], torch.Tensor]] = []
                subtypes: list[tuple[tuple[str, ...], type]] = []
                scalars: list[tuple[tuple[str, ...], Any]] = []
                staged_val, ok = _clone_and_bind_dataclass(
                    value, persistent_storage, (), borrowed, copied, subtypes, scalars
                )
                if not ok:
                    return None
                by_source[id(value)] = (layer, staged_val)
                bindings.append(
                    (
                        layer,
                        type(value),
                        tuple(borrowed),
                        tuple(copied),
                        tuple(subtypes),
                        tuple(scalars),
                    )
                )
            original_layer, staged_metadata[layer] = by_source[id(value)]
            if layer != original_layer:
                aliases.append((layer, original_layer))

        return cls(metadata, staged_metadata, bindings, aliases)

    def stage(self, metadata: dict[str, Any]) -> dict[str, Any] | None:
        if metadata is self.source:
            return self.staged
        self.source = metadata
        if len(metadata) != len(self.metadata):
            self.staged = None
            return None
        for layer, original in self.aliases:
            if metadata.get(layer) is not metadata.get(original):
                self.staged = None
                return None

        copies_to_run: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer, expected_type, borrowed, copied, subtypes, scalars in self.bindings:
            value = metadata.get(layer)
            if type(value) is not expected_type:
                self.staged = None
                return None
            for forbidden in _UNSUPPORTED_NON_NONE_ATTRS:
                if getattr(value, forbidden, None) is not None:
                    self.staged = None
                    return None
            bank_sched = getattr(value, "bank_scheduler_metadata", None)
            if isinstance(bank_sched, dict) and bank_sched:
                self.staged = None
                return None
            for path, sub_type in subtypes:
                sub = _resolve_path(value, path)
                if type(sub) is not sub_type:
                    self.staged = None
                    return None
                for forbidden in _UNSUPPORTED_NON_NONE_ATTRS:
                    if getattr(sub, forbidden, None) is not None:
                        self.staged = None
                        return None
            for path, expected_scalar in scalars:
                live_scalar = _resolve_path(value, path)
                if live_scalar != expected_scalar:
                    logger.warning(
                        "GLM-5.4 FULL graph metadata scalar mismatch at %s.%s: expected %r, got %r",
                        layer,
                        ".".join(path),
                        expected_scalar,
                        live_scalar,
                    )
                    self.staged = None
                    return None
            for path, expected_tensor in borrowed:
                live = _resolve_path(value, path)
                if not same_tensor_view(expected_tensor, live):
                    logger.warning(
                        "GLM-5.4 FULL graph borrowed tensor view mismatch at %s.%s",
                        layer,
                        ".".join(path),
                    )
                    self.staged = None
                    return None
            for path, target_buf in copied:
                live = _resolve_path(value, path)
                if (
                    not isinstance(live, torch.Tensor)
                    or live.shape != target_buf.shape
                    or live.dtype != target_buf.dtype
                    or live.device != target_buf.device
                ):
                    logger.warning(
                        "GLM-5.4 FULL graph copied tensor layout mismatch at %s.%s",
                        layer,
                        ".".join(path),
                    )
                    self.staged = None
                    return None
                copies_to_run.append((target_buf, live))

        for target_buf, live in copies_to_run:
            target_buf.copy_(live)
        self.staged = self.metadata
        return self.staged


class GlmLoopGraphCapture(LoopGraphCapture):
    """Supply persistent builder storage and recursive FULL-decode metadata staging."""

    def __init__(self, runner: LoopModelRunner, *, disabled: bool = False) -> None:
        self.runner = runner
        self.disabled = disabled
        self.supports_piecewise = not disabled

    def persistent_metadata_storage(self) -> set[int]:
        if self.disabled:
            return set()
        storage: set[int] = set()
        for groups in getattr(self.runner, "attn_groups", None) or ():
            for group in groups:
                for builder in getattr(group, "metadata_builders", ()) or ():
                    for attr in _BUILDER_PERSISTENT_ATTRS:
                        tensor = getattr(builder, attr, None)
                        if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
                            storage.add(tensor.untyped_storage().data_ptr())
        return storage

    def full_metadata(
        self, metadata: dict[str, Any], persistent_storage: set[int]
    ) -> GraphMetadata | None:
        if self.disabled:
            return None
        return GlmLoopFullGraphMetadata.try_create(metadata, persistent_storage)
