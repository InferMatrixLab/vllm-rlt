"""Capture and replay loop operations with vLLM CUDA Graph wrappers."""

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, is_dataclass, replace
from functools import cache, cached_property
from typing import Any, Protocol

import torch
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
from vllm.compilation.cuda_graph import CUDAGraphOptions, CUDAGraphWrapper
from vllm.config.compilation import (
    CUDAGraphMode,
    decode_cudagraph_capture_max_tokens,
    decode_cudagraph_capture_shapes,
)
from vllm.distributed.parallel_state import graph_capture
from vllm.forward_context import BatchDescriptor, get_forward_context, set_forward_context
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, prepare_inputs_to_capture

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.worker.graph_utils import get_full_decode_sizes, get_padded_size
from vllm_rlt.worker.loop_execution import LoopExecution, LoopStateStore, loop_execution
from vllm_rlt.worker.parallel_graph import check_graph_fallback, plan_full_prefill

logger = init_logger("vllm.rlt.loop_graph")
_capturing_full_graph: ContextVar[bool] = ContextVar("rlt_capturing_full_graph", default=False)


class GraphMetadata(Protocol):
    """Prepare a replay's metadata for the buffers used during capture."""

    def stage(self, metadata: dict[str, Any]) -> dict[str, Any] | None: ...


class PrefillPlan(Protocol):
    """Live input views and persistent buffers for one FULL prefill descriptor."""

    metadata: dict[str, Any]

    def persistent_storage(self) -> set[int]: ...

    def capture_scope(self, model: Any) -> AbstractContextManager[None]: ...

    def bind(self, batch, tables, slots, groups, cache) -> dict[str, Any]: ...


class PackedCoreReplay(Protocol):
    def stage_replay_inputs(self, positions: torch.Tensor, execution: Any) -> bool: ...

    def copy_replay_outputs(self, execution: Any) -> None: ...


@dataclass(slots=True)
class CoreGraphCapture:
    forward: Callable[..., torch.Tensor]
    workspaces: tuple[torch.Tensor, ...] = ()
    packed_replay: PackedCoreReplay | None = None


class _LiveGraphMetadata:
    @staticmethod
    def stage(metadata: dict[str, Any]) -> dict[str, Any]:
        return metadata


class LoopGraphCapture:
    """Model-owned inputs and capabilities for one KV cache generation."""

    supports_piecewise: bool = True
    full_packed_decode: Callable[[LoopExecution, torch.Tensor, torch.Tensor], None] | None = None
    builder_persistent_attrs: tuple[str, ...] = ()

    def capture_positions(self, runner, requests, tokens):
        return runner.input_buffers.positions[:tokens]

    def persistent_metadata_storage(self) -> set[int]:
        return set()

    def full_metadata(
        self, metadata: dict[str, Any], persistent_storage: set[int]
    ) -> GraphMetadata | None:
        if not _supports_full_graph_metadata(metadata, persistent_storage):
            return None
        return _FullGraphMetadata.try_create(metadata, persistent_storage)

    def piecewise_metadata(
        self, metadata: dict[str, Any], max_reqs: int, persistent_storage: set[int]
    ) -> GraphMetadata:
        # Dense attention re-enters Python at each breakable graph attention call.
        return _LiveGraphMetadata()

    def core_graph(self, tokens: int) -> CoreGraphCapture | None:
        return None

    supports_full_prefill: bool = False

    def prefill_shapes(
        self, sizes: tuple[int, ...], max_requests: int
    ) -> tuple[BatchExecutionDescriptor, ...]:
        return ()

    @staticmethod
    def supports_prefill_batch(spans: tuple[LoopSpan, ...]) -> bool:
        return False

    def create_prefill_plan(
        self, shape: BatchExecutionDescriptor, metadata: dict[str, Any]
    ) -> PrefillPlan:
        raise NotImplementedError

    def supports_verify(self, requests: int, query_len: int) -> bool:
        return False


@triton.jit
def _copy_field(dst, src, index, n, tile: tl.constexpr):
    offset = index * tile + tl.arange(0, tile)
    data = tl.load(src + offset, offset < n, other=0)
    tl.store(dst + offset, data, offset < n)


@triton.jit
def _copy_graph_inputs(DstA, SrcA, DstB, SrcB, DstC, SrcC, a, b, c, tile: tl.constexpr):
    block = tl.program_id(0)
    end_a = tl.cdiv(a, tile)
    end_b = end_a + tl.cdiv(b, tile)
    if block < end_a:
        _copy_field(DstA, SrcA, block, a, tile)
    elif block < end_b:
        _copy_field(DstB, SrcB, block - end_a, b, tile)
    else:
        _copy_field(DstC, SrcC, block - end_b, c, tile)


def _tensor_layout(tensor):
    return tensor.shape, tensor.stride(), tensor.dtype


def _graph_input_layout(tensor):
    if tensor is None:
        return None
    # Packing a single request out of a batch can leave arbitrary strides on
    # singleton axes. Staging copies logical elements into the captured inputs.
    shape = tensor.shape
    dtype = tensor.dtype
    if tensor.is_contiguous():
        return shape, None, dtype
    return shape, tuple(stride for size, stride in zip(shape, tensor.stride()) if size != 1), dtype


def same_tensor_view(left, right):
    return left is right or (
        isinstance(right, torch.Tensor)
        and left.data_ptr() == right.data_ptr()
        and left.device == right.device
        and left.shape == right.shape
        and left.stride() == right.stride()
        and left.dtype == right.dtype
    )


def _view_signature(tensor):
    if tensor is None:
        return None
    return tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, tensor.device


def _matches_view(tensor, signature):
    if tensor is None or signature is None:
        return tensor is signature
    ptr, shape, stride, dtype, device = signature
    return (
        tensor.data_ptr() == ptr
        and tensor.shape == shape
        and tensor.stride() == stride
        and tensor.dtype == dtype
        and tensor.device == device
    )


def _persistent_metadata_storage(runner, capture):
    # These buffers are written by MRv2 on the replay stream and live for the
    # lifetime of the worker. Leave any temporary backend tensors staged.
    inputs = runner.input_buffers
    tables = runner.block_tables
    owners = [inputs.query_start_loc, inputs.seq_lens, tables.slot_mappings]
    owners.extend(tables.input_block_tables)
    builder_attrs = capture.builder_persistent_attrs
    for groups in getattr(runner, "attn_groups", None) or ():
        for group in groups:
            builders = getattr(group, "metadata_builders", None) or ()
            if not builders and (single := getattr(group, "metadata_builder", None)) is not None:
                builders = (single,)
            for builder in builders:
                for name in ("softmax_segm_output", "softmax_segm_max", "softmax_segm_expsum"):
                    scratch = getattr(builder, name, None)
                    if isinstance(scratch, torch.Tensor):
                        owners.append(scratch)
                sched = getattr(builder, "scheduler_metadata", None)
                if getattr(builder, "_rlt_full_graph_splits", False) and isinstance(
                    sched, torch.Tensor
                ):
                    owners.append(sched)
                for attr in builder_attrs:
                    tensor = getattr(builder, attr, None)
                    if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
                        owners.append(tensor)
    return {
        tensor.untyped_storage().data_ptr() for tensor in owners
    } | capture.persistent_metadata_storage()


def _nested_sub_metadata(value):
    for attr in ("decode", "prefill"):
        sub = getattr(value, attr, None)
        if sub is not None:
            yield attr, sub


def _supports_full_graph_metadata(metadata, persistent_storage=None) -> bool:
    # Native FlashInfer decode/prefill hold non-graph wrappers whose plan()
    # replaces internal buffers, and FP8 TRTLLM prefill dequant allocates a
    # context-dependent block_tables tensor outside persistent storage.
    for value in metadata.values():
        for _, sub in _nested_sub_metadata(value):
            if getattr(sub, "wrapper", None) is not None:
                return False
            tables = getattr(sub, "block_tables", None)
            if (
                persistent_storage
                and isinstance(tables, torch.Tensor)
                and tables.untyped_storage().data_ptr() not in persistent_storage
            ):
                return False
    return True


def _configure_full_graph_builders(runner, config, max_tokens: int) -> None:
    """Enable vLLM's fixed-split FA3 schedule only for FULL loop decode."""
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder
    from vllm.v1.worker.utils import groups_with_metadata_builders

    for groups in getattr(runner, "attn_groups", None) or ():
        for group in groups_with_metadata_builders(groups):
            for builder in group.metadata_builders:
                if type(builder) is FlashAttentionMetadataBuilder and builder.aot_schedule:
                    builder.max_cudagraph_size = max(builder.max_cudagraph_size or 0, max_tokens)
                    fixed_splits = builder.attention_config.flash_attn_max_num_splits_for_cuda_graph
                    if getattr(builder, "scheduler_metadata", None) is None:
                        max_batch_size = max(
                            config.scheduler_config.max_num_seqs,
                            builder.max_cudagraph_size,
                        )
                        builder.scheduler_metadata = torch.zeros(
                            1 + round_up(max_batch_size, 4) * 4,
                            dtype=torch.int32,
                            device=builder.device,
                        )
                    if not getattr(builder, "_rlt_full_graph_splits", False):
                        native = builder.build

                        def build(
                            common_prefix_len,
                            common_attn_metadata,
                            fast_build=False,
                            *,
                            _builder=builder,
                            _native=native,
                            _splits=fixed_splits,
                        ):
                            step = loop_execution.get()
                            graphs = step.cudagraph_manager if step is not None else None
                            full_step = _capturing_full_graph.get() or (
                                step is not None
                                and graphs is not None
                                and graphs.mode_for(
                                    step,
                                    step.num_tokens_after_padding
                                    or common_attn_metadata.num_actual_tokens,
                                )
                                is CUDAGraphMode.FULL
                            )
                            previous = _builder.use_full_cuda_graph, _builder.max_num_splits
                            _builder.use_full_cuda_graph = full_step
                            _builder.max_num_splits = _splits if full_step else 0
                            try:
                                return _native(common_prefix_len, common_attn_metadata, fast_build)
                            finally:
                                _builder.use_full_cuda_graph, _builder.max_num_splits = previous

                        builder.build = build  # type: ignore[method-assign]
                        builder._rlt_full_graph_splits = True  # type: ignore[attr-defined]


def _is_dataclass_instance(obj: Any) -> bool:
    return is_dataclass(obj) and not isinstance(obj, type)


@cache
def _metadata_field_names(metadata_type):
    return tuple(field.name for field in fields(metadata_type))


def _metadata_fields(metadata):
    if not _is_dataclass_instance(metadata):
        return
    for name in _metadata_field_names(metadata.__class__):
        tensor = getattr(metadata, name)
        if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
            yield name, tensor


def _resolve_path(root: Any, path: tuple[str, ...]) -> Any:
    cur = root
    for attr in path:
        if cur is None:
            return None
        cur = getattr(cur, attr, None)
    return cur


def _has_unsupported_container_item(val: Any) -> bool:
    if isinstance(val, torch.Tensor):
        return val.is_cuda
    if _is_dataclass_instance(val):
        return True
    if isinstance(val, dict):
        return any(_has_unsupported_container_item(v) for v in val.values())
    if isinstance(val, (list, tuple)):
        return any(_has_unsupported_container_item(v) for v in val)
    return False


def _is_unexpected_unbound_value(val: Any, *, reject_containers: bool = False) -> bool:
    if val is None or isinstance(val, (int, float, str, bytes)):
        return False
    if isinstance(val, torch.Tensor):
        return val.is_cuda
    if _is_dataclass_instance(val):
        return True
    if reject_containers and isinstance(val, (dict, list, tuple)):
        return _has_unsupported_container_item(val)
    return False


def _is_valid_structural_scalar(val: Any) -> bool:
    if isinstance(val, torch.Tensor):
        return False
    try:
        hash(val)
    except TypeError:
        return False
    return True


def _walk_nested_dataclass(
    sub: Any,
    path: tuple[str, ...],
    nested_types: list[tuple[tuple[str, ...], type]],
    nested_tensors: list[tuple[str, ...]],
    nested_unbound: list[tuple[str, ...]],
    scalar_paths: list[tuple[str, ...]],
    *,
    reject_containers: bool = False,
    structural_scalars: frozenset[str] = frozenset(),
) -> bool:
    nested_types.append((path, type(sub)))
    has_container_cuda = False
    for name in _metadata_field_names(sub.__class__):
        val = getattr(sub, name)
        sub_path = (*path, name)
        if name in structural_scalars:
            scalar_paths.append(sub_path)
        if isinstance(val, torch.Tensor) and val.is_cuda:
            nested_tensors.append(sub_path)
        elif _is_dataclass_instance(val):
            if _walk_nested_dataclass(
                val,
                sub_path,
                nested_types,
                nested_tensors,
                nested_unbound,
                scalar_paths,
                reject_containers=reject_containers,
                structural_scalars=structural_scalars,
            ):
                has_container_cuda = True
        else:
            nested_unbound.append(sub_path)
            if (
                reject_containers
                and isinstance(val, (dict, list, tuple))
                and _has_unsupported_container_item(val)
            ):
                has_container_cuda = True
    return has_container_cuda


@dataclass(frozen=True, slots=True)
class _ValueSchema:
    value_type: type
    flat_tensors: tuple[str, ...]
    flat_unbound: tuple[str, ...]
    flat_cuda_only: bool
    nested_types: tuple[tuple[tuple[str, ...], type], ...]
    nested_tensors: tuple[tuple[str, ...], ...]
    nested_unbound: tuple[tuple[str, ...], ...]
    opaque_subs: tuple[tuple[str, type, bool, bool], ...]
    absent_sub_attrs: tuple[str, ...]
    scalar_paths: tuple[tuple[str, ...], ...] = ()
    reject_containers: bool = False
    has_container_cuda: bool = False

    @property
    def has_nested(self) -> bool:
        return bool(
            self.nested_types or self.nested_tensors or self.nested_unbound or self.opaque_subs
        )

    def layout(self, value: Any) -> tuple[Any, ...] | None:
        if type(value) is not self.value_type:
            return None
        cuda_only = self.flat_cuda_only
        reject_containers = self.reject_containers
        top_entries = []
        for name in self.flat_tensors:
            tensor = getattr(value, name, None)
            if not isinstance(tensor, torch.Tensor) or (cuda_only and not tensor.is_cuda):
                return None
            top_entries.append((name, _tensor_layout(tensor)))
        if any(
            _is_unexpected_unbound_value(
                getattr(value, n, None), reject_containers=reject_containers
            )
            for n in self.flat_unbound
        ):
            return None
        if any(getattr(value, a, None) is not None for a in self.absent_sub_attrs):
            return None
        if not self.has_nested and not self.scalar_paths:
            return self.value_type, tuple(top_entries)
        opaque_entries = []
        for attr, sub_type, has_bt, bt_cuda_only in self.opaque_subs:
            sub = getattr(value, attr, None)
            if type(sub) is not sub_type:
                return None
            bt = getattr(sub, "block_tables", None)
            if has_bt:
                if not isinstance(bt, torch.Tensor) or (bt_cuda_only and not bt.is_cuda):
                    return None
                opaque_entries.append((attr, sub_type, _tensor_layout(bt)))
            else:
                if bt is not None:
                    return None
                opaque_entries.append((attr, sub_type, None))
        if any(type(_resolve_path(value, p)) is not t for p, t in self.nested_types):
            return None
        if any(
            _is_unexpected_unbound_value(
                _resolve_path(value, p), reject_containers=reject_containers
            )
            for p in self.nested_unbound
        ):
            return None
        nested_entries = []
        for path in self.nested_tensors:
            tensor = _resolve_path(value, path)
            if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
                return None
            nested_entries.append((path, _tensor_layout(tensor)))
        scalar_entries = []
        for path in self.scalar_paths:
            sval = _resolve_path(value, path)
            if not _is_valid_structural_scalar(sval):
                return None
            scalar_entries.append((path, sval))
        return (
            self.value_type,
            tuple(top_entries),
            self.nested_types,
            tuple(nested_entries),
            tuple(opaque_entries),
            tuple(scalar_entries),
        )


def _discover_value_schema(
    value: Any,
    *,
    reject_containers: bool = False,
    structural_scalars: frozenset[str] = frozenset(),
) -> _ValueSchema:
    top_pairs = tuple(_metadata_fields(value))
    flat_tensors = tuple(name for name, _ in top_pairs)
    flat_set = set(flat_tensors)
    flat_cuda_only = all(t.is_cuda for _, t in top_pairs) if top_pairs else True
    flat_unbound: list[str] = []
    nested_types: list[tuple[tuple[str, ...], type]] = []
    nested_tensors: list[tuple[str, ...]] = []
    nested_unbound: list[tuple[str, ...]] = []
    opaque_subs: list[tuple[str, type, bool, bool]] = []
    absent_sub_attrs: list[str] = []
    scalar_paths: list[tuple[str, ...]] = []
    has_container_cuda = False

    field_names = (
        _metadata_field_names(value.__class__)
        if _is_dataclass_instance(value)
        else tuple(a for a in ("decode", "prefill") if hasattr(value, a))
    )
    for name in field_names:
        if name in structural_scalars:
            scalar_paths.append((name,))
        if name in flat_set:
            continue
        attr_val = getattr(value, name)
        if attr_val is None:
            (absent_sub_attrs if name in ("decode", "prefill") else flat_unbound).append(name)
        elif isinstance(attr_val, torch.Tensor):
            flat_unbound.append(name)
        elif _is_dataclass_instance(attr_val):
            if _walk_nested_dataclass(
                attr_val,
                (name,),
                nested_types,
                nested_tensors,
                nested_unbound,
                scalar_paths,
                reject_containers=reject_containers,
                structural_scalars=structural_scalars,
            ):
                has_container_cuda = True
        elif name in ("decode", "prefill") and not isinstance(
            attr_val, (int, float, str, bytes, dict, list, tuple)
        ):
            bt = getattr(attr_val, "block_tables", None)
            has_bt = isinstance(bt, torch.Tensor)
            opaque_subs.append(
                (
                    name,
                    type(attr_val),
                    has_bt,
                    bt.is_cuda if isinstance(bt, torch.Tensor) else False,
                )
            )
        else:
            flat_unbound.append(name)
            if (
                reject_containers
                and isinstance(attr_val, (dict, list, tuple))
                and _has_unsupported_container_item(attr_val)
            ):
                has_container_cuda = True

    return _ValueSchema(
        value_type=type(value),
        flat_tensors=flat_tensors,
        flat_unbound=tuple(flat_unbound),
        flat_cuda_only=flat_cuda_only,
        nested_types=tuple(nested_types),
        nested_tensors=tuple(nested_tensors),
        nested_unbound=tuple(nested_unbound),
        opaque_subs=tuple(opaque_subs),
        absent_sub_attrs=tuple(absent_sub_attrs),
        scalar_paths=tuple(scalar_paths),
        reject_containers=reject_containers,
        has_container_cuda=has_container_cuda,
    )


@dataclass(frozen=True, slots=True)
class _MetadataSchema:
    num_layers: int
    unique_layers: tuple[tuple[str, _ValueSchema], ...]
    aliases: tuple[tuple[str, str], ...]

    def layout(self, metadata: dict[str, Any]) -> tuple[Any, ...] | None:
        if len(metadata) != self.num_layers:
            return None
        if any(metadata.get(layer) is not metadata.get(orig) for layer, orig in self.aliases):
            return None
        seen_ids: set[int] = set()
        entries = []
        for layer, vschema in self.unique_layers:
            value = metadata.get(layer)
            if value is None or id(value) in seen_ids:
                return None
            seen_ids.add(id(value))
            entry = vschema.layout(value)
            if entry is None:
                return None
            entries.append(entry)
        return tuple(entries)

    def signature(self, metadata: dict[str, Any]) -> tuple[Any, ...] | None:
        entries = self.layout(metadata)
        if entries is None:
            return None
        return (
            tuple(layer for layer, _ in self.unique_layers),
            self.aliases,
            entries,
        )


def _discover_metadata_schema(
    metadata: dict[str, Any],
    *,
    reject_containers: bool = False,
    structural_scalars: frozenset[str] = frozenset(),
) -> _MetadataSchema:
    by_source: dict[int, str] = {}
    unique_layers: list[tuple[str, _ValueSchema]] = []
    aliases: list[tuple[str, str]] = []
    for layer, value in metadata.items():
        original = by_source.get(id(value))
        if original is None:
            by_source[id(value)] = layer
            unique_layers.append(
                (
                    layer,
                    _discover_value_schema(
                        value,
                        reject_containers=reject_containers,
                        structural_scalars=structural_scalars,
                    ),
                )
            )
        else:
            aliases.append((layer, original))
    return _MetadataSchema(len(metadata), tuple(unique_layers), tuple(aliases))


def _metadata_layout(metadata: dict[str, Any]) -> tuple[Any, ...]:
    layout = _discover_metadata_schema(metadata).layout(metadata)
    assert layout is not None
    return layout


def _same_tensor_spec(live: Any, target: torch.Tensor) -> bool:
    return (
        isinstance(live, torch.Tensor)
        and live.shape == target.shape
        and live.dtype == target.dtype
        and live.device == target.device
    )


def _apply_nested_replacements(
    node: Any,
    top_updates: dict[str, Any],
    nested_replacements: dict[tuple[str, ...], torch.Tensor],
) -> Any:
    updates: dict[str, Any] = dict(top_updates)
    child_groups: dict[str, dict[tuple[str, ...], torch.Tensor]] = {}
    for path, buf in nested_replacements.items():
        if len(path) == 1:
            updates[path[0]] = buf
        else:
            child_groups.setdefault(path[0], {})[path[1:]] = buf
    for head, sub_repls in child_groups.items():
        updates[head] = _apply_nested_replacements(getattr(node, head), {}, sub_repls)
    return replace(node, **updates) if updates else node


class _FullGraphMetadata:
    """Keep the same device metadata addresses in all op graphs of one shape."""

    def __init__(
        self,
        metadata: dict[str, Any],
        persistent_storage: set[int] | frozenset[int] = frozenset(),
        *,
        structural_scalars: frozenset[str] = frozenset(),
        node_validator: Callable[[Any], bool] | None = None,
        schema: _MetadataSchema | None = None,
    ) -> None:
        self.schema = (
            schema
            if schema is not None
            else _discover_metadata_schema(metadata, structural_scalars=structural_scalars)
        )
        self._node_validator = node_validator
        self.metadata: dict[str, Any] = {}
        self.bindings = []
        self.aliases = list(self.schema.aliases)

        staged_by_layer: dict[str, Any] = {}
        for layer, vschema in self.schema.unique_layers:
            value = metadata[layer]
            flat_copied: dict[str, torch.Tensor] = {}
            flat_borrowed: list[tuple[str, torch.Tensor]] = []
            for name in vschema.flat_tensors:
                tensor = getattr(value, name)
                if tensor.untyped_storage().data_ptr() in persistent_storage:
                    flat_borrowed.append((name, tensor))
                else:
                    flat_copied[name] = tensor.clone()

            nested_copied: dict[tuple[str, ...], torch.Tensor] = {}
            nested_borrowed: list[tuple[tuple[str, ...], torch.Tensor]] = [
                ((attr, "block_tables"), getattr(getattr(value, attr), "block_tables"))
                for attr, _, has_bt, _ in vschema.opaque_subs
                if has_bt
            ]
            for path in vschema.nested_tensors:
                tensor = _resolve_path(value, path)
                if tensor.untyped_storage().data_ptr() in persistent_storage:
                    nested_borrowed.append((path, tensor))
                else:
                    nested_copied[path] = tensor.clone()

            scalars = tuple((path, _resolve_path(value, path)) for path in vschema.scalar_paths)

            if nested_copied:
                staged_val = _apply_nested_replacements(value, flat_copied, nested_copied)
            elif flat_copied:
                staged_val = replace(value, **flat_copied)
            else:
                staged_val = value

            staged_by_layer[layer] = self.metadata[layer] = staged_val
            self.bindings.append(
                (
                    layer,
                    vschema,
                    tuple(flat_copied.items()),
                    tuple(flat_borrowed),
                    tuple(nested_copied.items()),
                    tuple(nested_borrowed),
                    scalars,
                )
            )
        for layer, original_layer in self.aliases:
            self.metadata[layer] = staged_by_layer[original_layer]
        self.source = metadata
        self.staged: dict[str, Any] | None = self.metadata

    @classmethod
    def try_create(
        cls,
        metadata: dict[str, Any],
        persistent_storage: set[int] | frozenset[int] = frozenset(),
        *,
        structural_scalars: frozenset[str] = frozenset(),
        node_validator: Callable[[Any], bool] | None = None,
        reject_containers: bool = False,
    ) -> "_FullGraphMetadata | None":
        if not all(_is_dataclass_instance(v) for v in metadata.values()):
            return None
        schema = _discover_metadata_schema(
            metadata,
            reject_containers=reject_containers,
            structural_scalars=structural_scalars,
        )
        for layer, vschema in schema.unique_layers:
            if reject_containers and vschema.has_container_cuda:
                return None
            value = metadata[layer]
            if node_validator is not None:
                if not node_validator(value) or any(
                    not node_validator(_resolve_path(value, p)) for p, _ in vschema.nested_types
                ):
                    return None
            else:
                if any(
                    getattr(_resolve_path(value, p), "wrapper", None) is not None
                    for p, _ in vschema.nested_types
                ):
                    return None
            for attr, _, has_bt, _ in vschema.opaque_subs:
                sub = getattr(value, attr)
                if (
                    not node_validator(sub)
                    if node_validator is not None
                    else getattr(sub, "wrapper", None) is not None
                ):
                    return None
                bt = getattr(sub, "block_tables", None)
                if has_bt and not isinstance(bt, torch.Tensor):
                    return None
                if not has_bt and bt is not None:
                    return None
                if (
                    isinstance(bt, torch.Tensor)
                    and persistent_storage
                    and bt.untyped_storage().data_ptr() not in persistent_storage
                ):
                    return None
            if any(
                not _is_valid_structural_scalar(_resolve_path(value, p))
                for p in vschema.scalar_paths
            ):
                return None
        return cls(
            metadata,
            persistent_storage,
            structural_scalars=structural_scalars,
            node_validator=node_validator,
            schema=schema,
        )

    def _validate_and_collect_copies(
        self, metadata: dict[str, Any]
    ) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        if len(metadata) != len(self.metadata) or any(
            metadata.get(layer) is not metadata.get(orig) for layer, orig in self.aliases
        ):
            return None
        node_validator = self._node_validator
        seen_ids: set[int] = set()
        nested_copies: list[tuple[torch.Tensor, torch.Tensor]] = []
        for (
            layer,
            vschema,
            flat_copied,
            flat_borrowed,
            nested_copied,
            nested_borrowed,
            scalars,
        ) in self.bindings:
            value = metadata.get(layer)
            if type(value) is not vschema.value_type or id(value) in seen_ids:
                return None
            seen_ids.add(id(value))
            if node_validator is not None and not node_validator(value):
                return None
            reject_containers = vschema.reject_containers
            if (
                any(
                    _is_unexpected_unbound_value(
                        getattr(value, n, None), reject_containers=reject_containers
                    )
                    for n in vschema.flat_unbound
                )
                or any(getattr(value, a, None) is not None for a in vschema.absent_sub_attrs)
                or any(not same_tensor_view(t, getattr(value, n)) for n, t in flat_borrowed)
                or any(not _same_tensor_spec(getattr(value, n), t) for n, t in flat_copied)
            ):
                return None
            if vschema.has_nested:
                for attr, sub_type, has_bt, _ in vschema.opaque_subs:
                    sub = getattr(value, attr, None)
                    if type(sub) is not sub_type:
                        return None
                    if (
                        not node_validator(sub)
                        if node_validator is not None
                        else getattr(sub, "wrapper", None) is not None
                    ):
                        return None
                    if not has_bt and getattr(sub, "block_tables", None) is not None:
                        return None
                for path, sub_type in vschema.nested_types:
                    sub = _resolve_path(value, path)
                    if type(sub) is not sub_type:
                        return None
                    if (
                        not node_validator(sub)
                        if node_validator is not None
                        else getattr(sub, "wrapper", None) is not None
                    ):
                        return None
                if any(
                    _is_unexpected_unbound_value(
                        _resolve_path(value, p), reject_containers=reject_containers
                    )
                    for p in vschema.nested_unbound
                ) or any(
                    not same_tensor_view(t, _resolve_path(value, p)) for p, t in nested_borrowed
                ):
                    return None
                for path, target in nested_copied:
                    live = _resolve_path(value, path)
                    if not _same_tensor_spec(live, target):
                        return None
                    nested_copies.append((target, live))
            if scalars:
                for path, expected in scalars:
                    live_val = _resolve_path(value, path)
                    if not _is_valid_structural_scalar(live_val) or live_val != expected:
                        return None
        return nested_copies

    def stage(self, metadata: dict[str, Any]) -> dict[str, Any] | None:
        if metadata is not self.source:
            self.source = metadata
            self.staged = None
            nested_copies = self._validate_and_collect_copies(metadata)
            if nested_copies is None:
                return None
            for layer, _, flat_copied, _, _, _, _ in self.bindings:
                if flat_copied:
                    value = metadata[layer]
                    for name, target in flat_copied:
                        target.copy_(getattr(value, name))
            for target, live in nested_copies:
                target.copy_(live)
            self.staged = self.metadata
        return self.staged


class _GraphEntry:
    batch_descriptor: BatchDescriptor
    forward: CUDAGraphWrapper | BreakableCUDAGraphWrapper

    def __init__(
        self,
        config,
        mode,
        function,
        inputs,
        metadata: GraphMetadata,
        *,
        stack_input_blocks,
        padding,
        persistent_inputs,
        positions_index,
        shared_stack=None,
        persistent_positions=None,
    ):
        self.positions_index = positions_index
        positions = inputs[positions_index]
        if persistent_positions is None and persistent_inputs is not None:
            persistent_positions = persistent_inputs.positions[: positions.numel()]
        self.borrowed_positions = same_tensor_view(positions, persistent_positions)
        self.borrowed_padding = (
            persistent_inputs is not None
            and padding is not None
            and same_tensor_view(padding, persistent_inputs.is_padding[: padding.numel()])
        )
        self.inputs = (
            shared_stack if shared_stack is not None else inputs[0].clone(),
            *(
                tensor
                if tensor is None or (i == positions_index and self.borrowed_positions)
                else tensor.clone()
                for i, tensor in enumerate(inputs[1:], 1)
            ),
        )
        self.metadata = metadata
        self.stack_input_blocks = stack_input_blocks
        self.padding = padding if self.borrowed_padding else None
        self.positions_view = _view_signature(positions) if self.borrowed_positions else None
        self.padding_view = _view_signature(self.padding)
        if mode is CUDAGraphMode.FULL:
            self.forward = CUDAGraphWrapper(
                function, config, mode, CUDAGraphOptions(gc_disable=True)
            )
        else:
            self.forward = BreakableCUDAGraphWrapper(function, config, mode)

    @cached_property
    def copy_targets(self):
        return tuple(
            (index, buffer)
            for index, buffer in enumerate(self.inputs[1:], 1)
            if buffer is not None and (index != self.positions_index or not self.borrowed_positions)
        )

    def stage_inputs(self, inputs):
        copies = []
        if self.stack_input_blocks and self.inputs[0] is not inputs[0]:
            blocks = self.stack_input_blocks
            copies.append((self.inputs[0][:blocks], inputs[0][:blocks]))
        for index, buffer in self.copy_targets:
            source = inputs[index]
            if buffer is not source:
                copies.append((buffer, source))
        if 2 <= len(copies) <= 3 and all(
            dst.is_cuda and dst.is_contiguous() and src.is_contiguous() for dst, src in copies
        ):
            tile = 1024
            lengths = [dst.numel() for dst, _ in copies]
            grid = sum(cdiv(n, tile) for n in lengths)
            if len(copies) == 2:
                copies.append(copies[0])
                lengths.append(0)
            tensors = [tensor for pair in copies for tensor in pair]
            _copy_graph_inputs[(grid,)](*tensors, *lengths, tile)
        else:
            for target, source in copies:
                target.copy_(source)

    def matches_borrowed_inputs(self, inputs, padding):
        return (
            not self.borrowed_positions
            or _matches_view(inputs[self.positions_index], self.positions_view)
        ) and (not self.borrowed_padding or _matches_view(padding, self.padding_view))


@dataclass(slots=True)
class _PreparedGraphCache:
    source: dict
    full_layout_id: int | None = None
    hits: dict = field(default_factory=dict)

    def match(self, key, inputs, padding):
        hit = self.hits.get(key)
        if hit is not None:
            entry, views, padding_view = hit
            if (
                _matches_view(padding, padding_view)
                and len(inputs) == len(views)
                and all(map(_matches_view, inputs, views))
            ):
                return entry
        return None

    def remember(self, key, entry, inputs, padding):
        # Keep addresses and geometry. Retaining source tensors here would pin activations.
        views = tuple(
            entry.positions_view
            if index == entry.positions_index and entry.borrowed_positions
            else _view_signature(tensor)
            for index, tensor in enumerate(inputs)
        )
        padding_view = entry.padding_view if entry.borrowed_padding else _view_signature(padding)
        self.hits[key] = entry, views, padding_view


class LoopCudaGraphManager:
    _capture_positions: torch.Tensor | None = None
    full_prefill_shapes: tuple[BatchExecutionDescriptor, ...] = ()

    def __init__(self, config, mode):
        self.config = config
        self._configure_mode(mode)
        self.prefill_plans: dict[BatchExecutionDescriptor, PrefillPlan] = {}
        self.entries = {}
        self._full_layout_ids = {}
        self._full_layout_schemas: set[_MetadataSchema] = set()
        self.compact_core_graphs = {}
        self.packed_core_graphs = {}
        self.capture_stream = torch.cuda.Stream()
        self._capture_metadata: GraphMetadata | None = None
        self._capture_inputs = None
        self._capture_stacks = {}
        self.full_decode_sizes: tuple[int, ...] = ()
        self.full_verify_sizes: dict[int, tuple[int, ...]] = {}
        self.piecewise_sizes: tuple[int, ...] = ()
        self.warming_up = False
        self.warmed_up = False

    def _configure_mode(self, mode: CUDAGraphMode) -> None:
        self.mode = mode
        compilation = self.config.compilation_config
        scheduler = self.config.scheduler_config
        prefill_limit = min(
            scheduler.max_num_batched_tokens,
            scheduler.max_num_seqs * self.config.model_config.max_model_len,
        )
        prefill_sizes = sorted(set(compilation.prefill_cudagraph_capture_token_sizes or ()))
        self.prefill_sizes = tuple(
            size
            for size in prefill_sizes
            if mode.mixed_mode() is CUDAGraphMode.PIECEWISE and 0 < size <= prefill_limit
        )
        decode_limit = min(scheduler.max_num_seqs, scheduler.max_num_batched_tokens)
        full_decode = mode.decode_mode() is CUDAGraphMode.FULL
        if full_decode:
            self.decode_sizes = get_full_decode_sizes(self.config)
        elif mode.decode_mode() is CUDAGraphMode.PIECEWISE:
            self.decode_sizes = tuple(size for size in prefill_sizes if 0 < size <= decode_limit)
        else:
            self.decode_sizes = ()
        options = LoopRuntimeConfig.from_additional_config(
            getattr(self.config, "additional_config", None)
        )
        verify_sizes: dict[int, list[int]] = {}
        verify_tokens: list[int] = []
        if options.self_speculation and not options.decode_pipeline and full_decode:
            verify_limit = min(prefill_limit, decode_cudagraph_capture_max_tokens(compilation))
            widths = {
                width: decode_limit
                for width in range(2, min(options.speculative_tokens + 1, verify_limit) + 1)
            }
            for requests, width in decode_cudagraph_capture_shapes(
                compilation.decode_cudagraph_capture_request_sizes or (), widths, verify_limit
            ):
                verify_sizes.setdefault(width, []).append(requests)
                verify_tokens.append(requests * width)
        self.verify_sizes = {
            width: tuple(sizes) for width, sizes in sorted(verify_sizes.items(), reverse=True)
        }
        full_tokens = (*self.decode_sizes, *verify_tokens) if full_decode else ()
        self._max_full_tokens = max(full_tokens, default=0)
        self.sizes = frozenset((*self.prefill_sizes, *self.decode_sizes, *verify_tokens))

    def warmup(self, runner, layout: LoopLayout, *, profile_only=False):
        depth = layout.num_loops
        # Each CORE graph serves both continuing and terminal rows.
        graphs_per_size = depth + layout.has_prelude + layout.has_coda
        self.warming_up = True
        captured_decode_sizes = []
        captured_piecewise_sizes = []
        try:
            capture: LoopGraphCapture = runner.model_state.create_loop_graph_capture(
                runner, has_prefill_shapes=bool(self.prefill_sizes)
            )
            shapes: tuple[BatchExecutionDescriptor, ...] = ()
            if self.mode is CUDAGraphMode.FULL_AND_PIECEWISE and capture.supports_full_prefill:
                shapes = plan_full_prefill(runner, capture, self.prefill_sizes)
            if not capture.supports_piecewise:
                self._configure_mode(self.mode.without_piecewise())
            full_decode = self.mode.decode_mode() is CUDAGraphMode.FULL
            max_full = max(self._max_full_tokens, shapes[-1].num_tokens if shapes else 0)
            if full_decode and max_full:
                _configure_full_graph_builders(runner, self.config, max_full)
            caller_stream = torch.cuda.current_stream()
            try:
                with graph_capture(runner.device, self.capture_stream):
                    for tokens in reversed(self.decode_sizes):
                        before = len(self.entries)
                        if (
                            self._warm_shape(
                                runner,
                                capture,
                                layout,
                                BatchExecutionDescriptor(
                                    self.mode.decode_mode(), tokens, tokens, 1, 1
                                ),
                                False,
                                (depth,),
                            )
                            is False
                        ):
                            break
                        if full_decode:
                            captured = len(self.entries) - before
                            expected = graphs_per_size + (capture.full_packed_decode is not None)
                            if captured == expected:
                                captured_decode_sizes.append(tokens)
                            else:
                                logger.warning(
                                    "RLT FULL batch %d captured %d/%d per-op graphs",
                                    tokens,
                                    captured,
                                    expected,
                                )
                    for tokens in reversed(self.prefill_sizes):
                        requests = cdiv(tokens, self.config.model_config.max_model_len)
                        self._warm_shape(
                            runner,
                            capture,
                            layout,
                            BatchExecutionDescriptor(self.mode.mixed_mode(), tokens, requests),
                            True,
                            (depth,),
                        )
                        captured = sum(
                            key[0] is CUDAGraphMode.PIECEWISE and key[2] == tokens
                            for key in self.entries
                        )
                        if captured >= graphs_per_size:
                            captured_piecewise_sizes.append(tokens)
                        core_capture = capture.core_graph(tokens)
                        if core_capture is not None:
                            entry = self._capture_core_graph(
                                runner, tokens, core_capture.forward, *core_capture.workspaces
                            )
                            if core_capture.packed_replay is None:
                                self.compact_core_graphs[tokens] = entry, core_capture.workspaces
                            else:
                                self.packed_core_graphs[tokens] = entry, core_capture.packed_replay
                    for shape in reversed(shapes):
                        before = len(self.entries)
                        ok = self._warm_shape(runner, capture, layout, shape, True, (depth,))
                        if not ok or len(self.entries) - before != graphs_per_size:
                            raise RuntimeError(f"Incomplete FULL prefill capture for {shape}")
                    captured_verify_sizes: dict[int, tuple[int, ...]] = {}
                    if self.verify_sizes and depth > 1:
                        verify_targets = (
                            (depth, *range(2, depth))
                            if layout.variable_depth and layout.has_coda
                            else (depth,)
                        )
                        verify_steps = depth - 1 + layout.has_coda + len(verify_targets) - 1
                        for width, sizes in self.verify_sizes.items():
                            captured_requests = []
                            for size in sizes:
                                if not capture.supports_verify(size, width):
                                    continue
                                count = len(self.entries)
                                if (
                                    self._warm_shape(
                                        runner,
                                        capture,
                                        layout,
                                        BatchExecutionDescriptor(
                                            CUDAGraphMode.FULL, size * width, size, width, width
                                        ),
                                        False,
                                        verify_targets,
                                    )
                                    is False
                                ):
                                    break
                                if len(self.entries) - count == verify_steps:
                                    captured_requests.append(size)
                            if captured_requests:
                                captured_verify_sizes[width] = tuple(captured_requests)
                            logger.info(
                                "RLT FULL verify query width=%d request sizes=%s",
                                width,
                                captured_requests,
                            )
            finally:
                if caller_stream != self.capture_stream:
                    caller_stream.wait_stream(self.capture_stream)
            logger.info(
                "RLT CUDA Graph %s complete: %d per-op graphs, "
                "FULL decode batches=%s, "
                "PIECEWISE prefill capture sizes=%s",
                "memory estimate capture" if profile_only else "startup warmup",
                len(self.entries),
                sorted(captured_decode_sizes),
                sorted(captured_piecewise_sizes),
            )
            self.warmed_up = not profile_only
            if self.warmed_up:
                self.full_decode_sizes = tuple(sorted(captured_decode_sizes))
                self.full_verify_sizes = captured_verify_sizes
                self.full_prefill_shapes = shapes
                if shapes:
                    self._supports_prefill_batch = capture.supports_prefill_batch
                    logger.info(
                        "RLT FULL prefill (tokens, requests)=%s",
                        [(d.num_tokens, d.num_reqs) for d in shapes],
                    )
                self.piecewise_sizes = tuple(sorted(captured_piecewise_sizes))
        except BaseException:
            self.clear_captures()
            raise
        finally:
            self.warming_up = False
            self._capture_stacks.clear()

    def capture_inventory(self, layout: LoopLayout) -> dict:
        """Identify complete direct buckets without sharing rank-local addresses."""
        if not self.warmed_up:
            return {}
        expected = {(LoopOp.CORE, i) for i in range(layout.num_loops)}
        if layout.has_prelude:
            expected.add((LoopOp.PRELUDE, 0))
        if layout.has_coda:
            expected.add((LoopOp.CODA, 0))
        buckets = defaultdict(set)
        for (
            mode,
            variant,
            num_tokens,
            query_len,
            inputs,
            _,
            padding,
        ), entry in self.entries.items():
            if isinstance(num_tokens, BatchExecutionDescriptor):
                if num_tokens not in self.full_prefill_shapes:
                    continue
            elif mode is CUDAGraphMode.FULL:
                if query_len != 1 or num_tokens not in self.full_decode_sizes:
                    continue
            elif num_tokens not in self.piecewise_sizes:
                continue
            buckets[mode, num_tokens].add(
                (entry.operation, variant, inputs, padding, entry.metadata_layout)
            )
        return {
            key: signatures
            for key, signatures in buckets.items()
            if {op for op, *_ in signatures} == expected
        }

    def discard_profile_captures(self) -> None:
        self.clear_captures()

    def clear_captures(self) -> None:
        """Release complete and partial captures before replacing the KV allocation."""
        self.warmed_up = False
        self._capture_positions = None
        self._capture_inputs = None
        self._capture_metadata = None
        self._capture_stacks.clear()
        self.full_prefill_shapes = ()
        self.prefill_plans.clear()
        self.full_decode_sizes = ()
        self.full_verify_sizes = {}
        self.piecewise_sizes = ()
        self.entries.clear()
        self._full_layout_ids.clear()
        self._full_layout_schemas.clear()
        self.compact_core_graphs.clear()
        self.packed_core_graphs.clear()

    def retain_prefill_shapes(self, shared: tuple[BatchExecutionDescriptor, ...]) -> None:
        if shared == self.full_prefill_shapes:
            return
        for key in tuple(self.entries):
            bucket = key[2]
            if isinstance(bucket, BatchExecutionDescriptor) and bucket not in shared:
                del self.entries[key]
        for shape in self.prefill_plans.keys() - set(shared):
            del self.prefill_plans[shape]
        self.full_prefill_shapes = shared

    def select_prefill(
        self, spans: tuple[LoopSpan, ...], tokens: int
    ) -> BatchExecutionDescriptor | None:
        if not self.full_prefill_shapes or not spans or not all(s.prefill for s in spans):
            return None
        if not self._supports_prefill_batch(spans):
            return None
        piecewise = self.padded_piecewise_size(tokens)
        for shape in self.full_prefill_shapes:
            if shape.num_tokens > 2 * tokens or (piecewise and shape.num_tokens > piecewise):
                break
            if tokens <= shape.num_tokens and len(spans) <= (shape.num_reqs or 0):
                return shape
        return None

    def _full_sizes(self, query_len: int) -> tuple[int, ...]:
        return (
            self.full_decode_sizes if query_len == 1 else self.full_verify_sizes.get(query_len, ())
        )

    def get_padded_num_reqs(self, num_reqs: int, query_len: int = 1) -> int | None:
        return get_padded_size(self._full_sizes(query_len), num_reqs)

    def padded_piecewise_size(self, tokens):
        return get_padded_size(self.piecewise_sizes, tokens)

    def padded_compact_size(self, tokens, packed):
        index = bisect_left(self.prefill_sizes, tokens)
        return next(
            (
                width
                for width in self.prefill_sizes[index:]
                if width in self.compact_core_graphs
                or (packed and width in self.packed_core_graphs)
            ),
            None,
        )

    def replay_packed_core(self, positions, execution):
        tokens = positions.numel()
        captured = self.packed_core_graphs.get(tokens)
        if captured is None:
            return False
        graph, inputs = captured
        if not inputs.stage_replay_inputs(positions, execution):
            return False
        self._replay_core_graph(tokens, graph)
        inputs.copy_replay_outputs(execution)
        return True

    def _capture_core_graph(self, runner, tokens, runnable, *workspaces):
        mode = CUDAGraphMode.PIECEWISE
        entry = BreakableCUDAGraphWrapper(runnable, self.config, mode)
        padding = runner.input_buffers.is_padding[:tokens]
        padding.fill_(False)
        with set_forward_context(
            {},
            self.config,
            num_tokens=tokens,
            is_padding=padding,
            batch_descriptor=BatchDescriptor(num_tokens=tokens),
        ):
            entry(*workspaces)
            get_forward_context().cudagraph_runtime_mode = mode
            entry(*workspaces)
        return entry

    def replay_compact_core(self, tokens):
        captured = self.compact_core_graphs.get(tokens)
        if captured is None:
            return False
        entry, workspaces = captured
        self._replay_core_graph(tokens, entry, *workspaces)
        return True

    @staticmethod
    def _replay_core_graph(tokens, entry, *workspaces):
        context = get_forward_context()
        previous = context.cudagraph_runtime_mode, context.batch_descriptor
        context.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
        context.batch_descriptor = BatchDescriptor(num_tokens=tokens)
        try:
            entry(*workspaces)
        finally:
            context.cudagraph_runtime_mode, context.batch_descriptor = previous

    def _warm_shape(
        self,
        runner,
        capture: LoopGraphCapture,
        layout: LoopLayout,
        shape: BatchExecutionDescriptor,
        prefill,
        targets,
    ):
        model = runner.get_model()
        mode, tokens, requests = shape.cg_mode, shape.num_tokens, shape.num_reqs
        assert requests is not None
        full_prefill = prefill and mode is CUDAGraphMode.FULL
        query_len, extra = divmod(tokens, requests)
        token = _capturing_full_graph.set(mode is CUDAGraphMode.FULL)
        try:
            attn = prepare_inputs_to_capture(
                requests,
                tokens,
                runner.model_state,
                runner.input_buffers,
                runner.block_tables,
                runner.attn_groups,
                runner.kv_cache_config,
                full_cudagraph=mode is CUDAGraphMode.FULL,
                # MRv2 uses the entire bucket as the FULL prefill query bound.
                max_query_len=None if full_prefill else query_len + bool(extra),
                pcp_manager=runner.pcp_manager,
            )
        finally:
            _capturing_full_graph.reset(token)
        fixed = None
        if full_prefill:
            if not isinstance(attn.attn_metadata, dict):
                raise ValueError(f"Missing FULL prefill metadata for {shape}")
            fixed = capture.create_prefill_plan(shape, attn.attn_metadata)
            attn = attn._replace(attn_metadata=fixed.metadata)
        inputs = runner.input_buffers
        positions = capture.capture_positions(runner, requests, tokens)
        # Match MRv2 InputBatch.make_dummy's distribution, including the remainder.
        rows = [
            LoopSpan(str(index), 0, query_len + (index >= requests - extra), 0, prefill=prefill)
            for index in range(requests)
        ]
        if isinstance(attn.attn_metadata, dict) and mode in (
            CUDAGraphMode.FULL,
            CUDAGraphMode.PIECEWISE,
        ):
            storage = set()
            if runner.pcp_manager is None and runner.dcp_size == 1 and runner.ubatch_runner is None:
                self._capture_inputs = inputs
                self._capture_positions = positions
                storage = _persistent_metadata_storage(runner, capture)
            if mode is CUDAGraphMode.FULL:
                if fixed is not None:
                    storage.update(fixed.persistent_storage())
                self._capture_metadata = capture.full_metadata(attn.attn_metadata, storage)
                if self._capture_metadata is None:
                    self._capture_inputs = None
                    self._capture_positions = None
                    return False
            else:
                self._capture_metadata = capture.piecewise_metadata(
                    attn.attn_metadata,
                    min(tokens, self.config.scheduler_config.max_num_seqs),
                    storage,
                )
        try:
            dp_size = getattr(getattr(runner, "parallel_config", None), "data_parallel_size", 1)
            num_tokens_across_dp = (
                torch.full((dp_size,), tokens, dtype=torch.int32, device="cpu")
                if dp_size > 1
                else None
            )
            if dp_size > 1:
                inputs.is_padding[:tokens].fill_(True)
            with (
                fixed.capture_scope(model) if fixed is not None else nullcontext(),
                set_forward_context(
                    attn.attn_metadata,
                    runner.vllm_config,
                    num_tokens=tokens,
                    num_tokens_across_dp=num_tokens_across_dp,
                    slot_mapping=attn.slot_mappings,
                    is_padding=inputs.is_padding[:tokens],
                ),
            ):
                tail_moe = getattr(runner, "_coda_tail_moe", False)
                verify_shape = not prefill and query_len > 1 and mode is CUDAGraphMode.FULL
                for num_loops in targets:
                    coda_tail_moe = tail_moe
                    states: LoopStateStore = {}
                    plan = (
                        ([(LoopOp.PRELUDE, 0)] if layout.has_prelude else [])
                        + [(LoopOp.CORE, depth) for depth in range(num_loops)]
                        + ([(LoopOp.CODA, 0)] if layout.has_coda else [])
                    )
                    for op, depth in plan:
                        spans = tuple(
                            replace(
                                row,
                                depth=depth,
                                last_core=op is LoopOp.CORE and depth + 1 == num_loops,
                            )
                            for row in rows
                        )
                        step = LoopExecution(op, spans, states, {}, self)
                        step.max_model_len = self.config.model_config.max_model_len
                        if full_prefill:
                            step.prefill_capacity = shape
                            step.cudagraph_mode_override = mode
                        if verify_shape:
                            step.is_uniform_decode = True
                            if op is LoopOp.PRELUDE or (op is LoopOp.CORE and depth == 0):
                                # Verification runs at width > 1 from CORE 1 onward.
                                step.cudagraph_mode_override = CUDAGraphMode.NONE
                        step.coda_tail_moe = coda_tail_moe
                        step.ordered_spans = spans
                        context = loop_execution.set(step)
                        try:
                            model(
                                input_ids=inputs.input_ids[:tokens],
                                positions=positions,
                            )
                        finally:
                            loop_execution.reset(context)
                if (
                    not prefill
                    and tokens == requests
                    and mode is CUDAGraphMode.FULL
                    and capture.full_packed_decode is not None
                ):
                    step = LoopExecution(LoopOp.CORE, tuple(rows), {}, {}, self)
                    step.is_uniform_decode = True
                    step.ordered_spans = step.spans
                    context = loop_execution.set(step)
                    try:
                        capture.full_packed_decode(
                            step, inputs.input_ids[:tokens], inputs.positions[:tokens]
                        )
                    finally:
                        loop_execution.reset(context)
        finally:
            self._capture_metadata = None
            self._capture_inputs = None
            self._capture_positions = None
        if fixed is not None:
            self.prefill_plans[shape] = fixed
        return True

    def _has_full_graph(self, query_len: int, tokens: int) -> bool:
        return tokens % query_len == 0 and tokens // query_len in self._full_sizes(query_len)

    def mode_for(self, step, tokens: int | None = None):
        if step.cudagraph_mode_override is not None:
            return step.cudagraph_mode_override
        spans = step.ordered_spans or step.spans
        uniform_decode = step.is_uniform_decode
        if uniform_decode is None:
            uniform_decode = all(not span.prefill and span.token_count == 1 for span in spans)
        if uniform_decode:
            mode = self.mode.decode_mode()
            if mode is CUDAGraphMode.FULL and self.warmed_up:
                query_len = spans[0].token_count if spans else 1
                resolved = tokens or step.num_tokens_after_padding or len(spans) * query_len
                if not self._has_full_graph(query_len, resolved):
                    return CUDAGraphMode.NONE
            return mode
        mode = self.mode.mixed_mode()
        # Prefill attention plans use live host sequence lengths.
        return CUDAGraphMode.NONE if mode is CUDAGraphMode.FULL else mode

    def _resolve_full_metadata_layout(self, metadata: dict[str, Any]) -> tuple[Any, ...] | None:
        schemas = self._full_layout_schemas
        if self.warming_up:
            schema = getattr(self._capture_metadata, "schema", None)
            if schema is None:
                schema = _discover_metadata_schema(metadata)
            signature = schema.signature(metadata)
            if signature is not None:
                schemas.add(schema)
            return signature
        for schema in schemas:
            candidate = schema.signature(metadata)
            if candidate is not None and candidate in self._full_layout_ids:
                return candidate
        return None

    def _entry_key(self, mode, variant, tokens, inputs, padding, metadata, cache, query_len):
        layout = None
        if mode is CUDAGraphMode.FULL:
            layout = cache.full_layout_id if cache is not None else None
            if layout is None:
                # Resolve the full backend layout once for all variants in this batch.
                # Only capture registers layouts. Runtime misses cannot grow the table.
                metadata_layout = self._resolve_full_metadata_layout(metadata)
                if metadata_layout is None:
                    return None
                if self.warming_up:
                    layout = self._full_layout_ids.setdefault(
                        metadata_layout, len(self._full_layout_ids)
                    )
                else:
                    layout = self._full_layout_ids.get(metadata_layout)
                    if layout is None:
                        return None
                if cache is not None:
                    cache.full_layout_id = layout
        return (
            mode,
            variant,
            tokens,
            query_len,
            tuple(map(_graph_input_layout, inputs)),
            layout,
            _tensor_layout(padding) if padding is not None else None,
        )

    def _new_entry(
        self, mode, function, inputs, padding, tokens, stack_input_blocks, positions_index
    ):
        assert self._capture_metadata is not None
        stack_layout = _tensor_layout(inputs[0])
        stack = self._capture_stacks.get(stack_layout)
        if stack is None:
            stack = self._capture_stacks[stack_layout] = torch.empty_like(inputs[0])
        entry = _GraphEntry(
            self.config,
            mode,
            function,
            inputs,
            self._capture_metadata,
            stack_input_blocks=stack_input_blocks,
            padding=padding,
            persistent_inputs=self._capture_inputs,
            shared_stack=stack,
            persistent_positions=self._capture_positions,
            positions_index=positions_index,
        )
        entry.batch_descriptor = BatchDescriptor(num_tokens=tokens)
        return entry

    def _fallback(self, step, reason, function, inputs):
        check_graph_fallback(self.config, step, reason)
        return function(*inputs), False

    def run(
        self,
        variant,
        step,
        function,
        *inputs,
        mode,
        stack_input_blocks,
        stack_output_blocks,
        positions_index,
    ):
        context = get_forward_context()
        metadata = context.attn_metadata
        prepared = step.prepared_batch
        tokens = step.num_tokens_after_padding or (
            prepared.input_batch.num_tokens
            if prepared is not None
            else (
                sum(span.token_count for span in step.ordered_spans)
                if step.ordered_spans
                else int(inputs[positions_index].shape[-1])
            )
        )
        if tokens not in self.sizes or mode is CUDAGraphMode.NONE or not isinstance(metadata, dict):
            return self._fallback(step, "incompatible dispatch", function, inputs)
        spans = step.ordered_spans or step.spans
        bucket = step.prefill_capacity or tokens
        query_len = None
        if mode is CUDAGraphMode.FULL and step.prefill_capacity is None:
            query_len = spans[0].token_count if spans else 1

        padding = context.is_padding
        cache = entry = None
        is_new = False
        if prepared is not None and prepared.attn_metadata is metadata and not self.warming_up:
            cache = prepared.graph_cache
            if cache is None or cache.source is not metadata:
                cache = prepared.graph_cache = _PreparedGraphCache(metadata)
            variant_key = mode, variant, bucket, query_len
            entry = cache.match(variant_key, inputs, padding)
        cache_miss = entry is None
        if cache_miss:
            key = self._entry_key(
                mode, variant, bucket, inputs, padding, metadata, cache, query_len
            )
            entry = self.entries.get(key) if key is not None else None
            if entry is None:
                if not self.warming_up:
                    return self._fallback(step, "missing graph entry", function, inputs)
                if key is None:
                    return self._fallback(step, "incompatible metadata", function, inputs)
                is_new = True
                entry = self._new_entry(
                    mode, function, inputs, padding, tokens, stack_input_blocks, positions_index
                )
            if not entry.matches_borrowed_inputs(inputs, padding):
                return self._fallback(step, "borrowed input mismatch", function, inputs)
        assert entry is not None
        # Even a cached entry can share metadata buffers with an intervening forward.
        # The model's stager reuses the current source or restores the displaced one.
        staged_metadata = entry.metadata.stage(metadata)
        if staged_metadata is None:
            return self._fallback(step, "incompatible metadata", function, inputs)
        if cache_miss and cache is not None:
            cache.remember(variant_key, entry, inputs, padding)
        entry.stage_inputs(inputs)
        previous = context.cudagraph_runtime_mode, context.batch_descriptor
        if padding is not None and not entry.borrowed_padding:
            if entry.padding is None:
                entry.padding = padding.clone()
            else:
                entry.padding.copy_(padding)
        context.attn_metadata = staged_metadata
        context.is_padding = entry.padding
        context.batch_descriptor = entry.batch_descriptor
        try:
            if is_new:
                context.cudagraph_runtime_mode = CUDAGraphMode.NONE
                entry.forward(*entry.inputs)
                entry.stage_inputs(inputs)
                context.cudagraph_runtime_mode = mode
                output = entry.forward(*entry.inputs)
                span = step.ordered_spans[0]
                entry.operation = step.op, span.depth
                if isinstance(entry.metadata, _LiveGraphMetadata):
                    entry.metadata_layout = None
                else:
                    entry_schema = getattr(entry.metadata, "schema", None)
                    entry.metadata_layout = (
                        entry_schema.signature(metadata)
                        if entry_schema is not None
                        else _discover_metadata_schema(metadata).signature(metadata)
                    )
                self.entries[key] = entry
                logger.debug(
                    "rlt captured %s %s for %d tokens (depth=%d, terminal=%s)",
                    mode.name,
                    step.op.value,
                    tokens,
                    span.depth,
                    span.last_core,
                )
            else:
                # Never replay a freshly captured graph before graph_capture() exits
                # and registers CustomAllReduce IPC graph buffers.
                context.cudagraph_runtime_mode = CUDAGraphMode.NONE if self.warming_up else mode
                output = entry.forward(*entry.inputs)
            if stack_output_blocks:
                if prepared is not None and prepared.keep_model_state:
                    # A batch change unpacks live state before another replay
                    # can overwrite this shared stack on the same stream.
                    step.graph_stack = entry.inputs[0]
                elif inputs[0] is not entry.inputs[0]:
                    inputs[0][:stack_output_blocks].copy_(entry.inputs[0][:stack_output_blocks])
            return output, True
        finally:
            context.attn_metadata = metadata
            context.is_padding = padding
            context.cudagraph_runtime_mode, context.batch_descriptor = previous
