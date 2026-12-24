"""Capture and replay loop operations with vLLM CUDA Graph wrappers."""

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, replace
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
from vllm.v1.worker.gpu.cudagraph_utils import prepare_inputs_to_capture

from vllm_rlt.config import LoopRuntimeConfig, PrefillCapacity
from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.worker.graph_utils import get_full_decode_sizes, get_padded_size
from vllm_rlt.worker.loop_execution import LoopExecution, LoopStateStore, loop_execution
from vllm_rlt.worker.parallel_graph import check_graph_fallback, validate_capacity_prefill
from vllm_rlt.worker.prefill import (
    CapacityPrefill,
    CapacityPrefillPlan,
    CapacityVariant,
    PrefillPolicy,
)

logger = init_logger("vllm.rlt.loop_graph")
_capturing_full_graph: ContextVar[bool] = ContextVar("rlt_capturing_full_graph", default=False)


class GraphMetadata(Protocol):
    """Prepare a replay's metadata for the buffers used during capture."""

    def stage(self, metadata: dict[str, Any]) -> dict[str, Any] | None: ...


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

    def persistent_metadata_storage(self) -> set[int]:
        return set()

    def piecewise_metadata(
        self, metadata: dict[str, Any], max_reqs: int, persistent_storage: set[int]
    ) -> GraphMetadata:
        # Dense attention re-enters Python at each breakable graph attention call.
        return _LiveGraphMetadata()

    def core_graph(self, tokens: int) -> CoreGraphCapture | None:
        return None

    def capacity_prefill(self) -> CapacityPrefill | None:
        return None

    def supports_verify(self, requests: int, query_len: int) -> bool:
        return False


@triton.jit
def _copy_field(dst, src, index, n, tile: tl.constexpr):
    offset = index * tile + tl.arange(0, tile)
    data = tl.load(src + offset, offset < n, other=0)
    tl.store(dst + offset, data, offset < n)


GRAPH_COPY_TILE = 1024


@triton.jit
def copy_graph_inputs(DstA, SrcA, DstB, SrcB, DstC, SrcC, a, b, c, tile: tl.constexpr):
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
    for groups in getattr(runner, "attn_groups", None) or ():
        for group in groups:
            for builder in getattr(group, "metadata_builders", ()):
                sched = getattr(builder, "scheduler_metadata", None)
                if getattr(builder, "_rlt_full_graph_splits", False) and isinstance(
                    sched, torch.Tensor
                ):
                    owners.append(sched)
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


@cache
def _metadata_field_names(metadata_type):
    return tuple(field.name for field in fields(metadata_type))


def _metadata_fields(metadata):
    for name in _metadata_field_names(metadata.__class__):
        tensor = getattr(metadata, name)
        if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
            yield name, tensor


def _metadata_layout(metadata):
    layout = {}
    for value in metadata.values():
        if id(value) not in layout:
            layout[id(value)] = (
                type(value),
                tuple((name, _tensor_layout(tensor)) for name, tensor in _metadata_fields(value)),
            )
    return tuple(layout.values())


class _FullGraphMetadata:
    """Keep the same device metadata addresses in all op graphs of one shape."""

    def __init__(self, metadata, persistent_storage=frozenset()):
        self.metadata = {}
        self.bindings = []
        self.aliases = []
        by_source = {}
        for layer, value in metadata.items():
            if id(value) not in by_source:
                buffers = {}
                borrowed = {}
                for name, tensor in _metadata_fields(value):
                    if tensor.untyped_storage().data_ptr() in persistent_storage:
                        borrowed[name] = tensor
                    else:
                        buffers[name] = tensor.clone()
                by_source[id(value)] = layer, replace(value, **buffers) if buffers else value
                nested = tuple(
                    (attr, tables)
                    for attr, sub in _nested_sub_metadata(value)
                    if isinstance(tables := getattr(sub, "block_tables", None), torch.Tensor)
                )
                self.bindings.append(
                    (layer, tuple(buffers.items()), tuple(borrowed.items()), nested)
                )
            original_layer, self.metadata[layer] = by_source[id(value)]
            if layer != original_layer:
                self.aliases.append((layer, original_layer))
        self.source = metadata
        self.staged: dict[str, Any] | None = self.metadata

    def stage(self, metadata):
        if metadata is not self.source:
            self.source = metadata
            valid = all(
                metadata.get(layer) is metadata.get(original) for layer, original in self.aliases
            ) and all(
                type(value := metadata.get(layer)) is type(self.metadata[layer])
                and all(
                    getattr(sub, "wrapper", None) is None for _, sub in _nested_sub_metadata(value)
                )
                and all(same_tensor_view(target, getattr(value, name)) for name, target in borrowed)
                and all(
                    same_tensor_view(
                        target, getattr(getattr(value, attr, None), "block_tables", None)
                    )
                    for attr, target in nested
                )
                for layer, _, borrowed, nested in self.bindings
            )
            self.staged = self.metadata if valid else None
            if valid:
                for layer, fields, _, _ in self.bindings:
                    value = metadata[layer]
                    for name, target in fields:
                        target.copy_(getattr(value, name))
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
    ):
        self.positions_index = positions_index
        positions = inputs[positions_index]
        self.borrowed_positions = persistent_inputs is not None and same_tensor_view(
            positions, persistent_inputs.positions[: positions.numel()]
        )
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
            tile = GRAPH_COPY_TILE
            lengths = [dst.numel() for dst, _ in copies]
            grid = sum(cdiv(n, tile) for n in lengths)
            if len(copies) == 2:
                copies.append(copies[0])
                lengths.append(0)
            tensors = [tensor for pair in copies for tensor in pair]
            copy_graph_inputs[(grid,)](*tensors, *lengths, tile)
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
    captured_prefill_capacities: tuple[PrefillCapacity, ...] = ()
    prefill_provider: CapacityPrefill | None = None
    prefill_policy = PrefillPolicy()

    def __init__(self, config, mode):
        self.config = config
        self._configure_mode(mode)
        self.prefill_plans: dict[PrefillCapacity, CapacityPrefillPlan] = {}
        self.entries = {}
        self._full_layout_ids = {}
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
        self.requested_prefill_capacities = options.prefill_capacities
        if self.requested_prefill_capacities:
            if mode is not CUDAGraphMode.FULL_AND_PIECEWISE or options.self_speculation:
                raise ValueError(
                    "Incompatible capacity prefill: requires FULL_AND_PIECEWISE without speculation"
                )
            for capacity in self.requested_prefill_capacities:
                if capacity.tokens > max(self.prefill_sizes, default=0):
                    raise ValueError(f"Incompatible capacity {capacity}: no PIECEWISE fallback")
                if (
                    capacity.tokens > self.config.model_config.max_model_len
                    or capacity.slots > scheduler.max_num_seqs
                ):
                    raise ValueError(
                        f"Incompatible capacity {capacity}: exceeds model or request limit"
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
        capacity_tokens = tuple(c.tokens for c in self.requested_prefill_capacities)
        full_tokens = (*self.decode_sizes, *verify_tokens, *capacity_tokens) if full_decode else ()
        self._max_full_tokens = max(full_tokens, default=0)
        self.sizes = frozenset(
            (*self.prefill_sizes, *self.decode_sizes, *verify_tokens, *capacity_tokens)
        )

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
            if self.requested_prefill_capacities:
                self.prefill_provider = validate_capacity_prefill(
                    runner, capture, self.requested_prefill_capacities, self.prefill_sizes
                )
            if not capture.supports_piecewise:
                self._configure_mode(self.mode.without_piecewise())
            full_decode = self.mode.decode_mode() is CUDAGraphMode.FULL
            if full_decode and self._max_full_tokens:
                _configure_full_graph_builders(runner, self.config, self._max_full_tokens)
            caller_stream = torch.cuda.current_stream()
            try:
                with graph_capture(runner.device, self.capture_stream):
                    for tokens in reversed(self.decode_sizes):
                        before = len(self.entries)
                        if (
                            self._warm_shape(
                                runner, capture, layout, tokens, tokens, False, (depth,)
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
                        self._warm_shape(runner, capture, layout, requests, tokens, True, (depth,))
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
                    for capacity in reversed(self.requested_prefill_capacities):
                        before = len(self.entries)
                        ok = self._warm_shape(
                            runner,
                            capture,
                            layout,
                            capacity.slots,
                            capacity.tokens,
                            True,
                            (depth,),
                            capacity=capacity,
                        )
                        if not ok or len(self.entries) - before != graphs_per_size:
                            raise RuntimeError(f"Incomplete FULL prefill capture for {capacity}")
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
                                        size,
                                        size * width,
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
                self.captured_prefill_capacities = self.requested_prefill_capacities
                self.piecewise_sizes = tuple(sorted(captured_piecewise_sizes))
        except BaseException:
            # Even a failed capture can own KV views. Release them after leaving
            # graph_capture and ordering the caller stream behind the capture stream.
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
            bucket: int | PrefillCapacity = num_tokens
            if isinstance(variant, CapacityVariant):
                bucket = variant.capacity
                if bucket not in self.captured_prefill_capacities:
                    continue
            elif mode is CUDAGraphMode.FULL:
                if query_len != 1 or num_tokens not in self.full_decode_sizes:
                    continue
            elif num_tokens not in self.piecewise_sizes:
                continue
            buckets[mode, bucket].add(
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
        """Drop every graph and plan borrowing the previous KV allocation."""
        self._capture_inputs = None
        self._capture_metadata = None
        self._capture_stacks.clear()
        self.entries.clear()
        self.prefill_plans.clear()
        self.captured_prefill_capacities = ()
        self.prefill_provider = None
        self.warmed_up = False
        self.full_decode_sizes = ()
        self.full_verify_sizes = {}
        self.piecewise_sizes = ()
        self._full_layout_ids.clear()
        self.compact_core_graphs.clear()
        self.packed_core_graphs.clear()

    def retain_prefill_capacities(self, shared: tuple[PrefillCapacity, ...]) -> None:
        """Release rejected TP captures before the first prepared batch can borrow them."""
        if shared == self.captured_prefill_capacities:
            return
        # Entries retain staged tensors independently of the plan. Other graph
        # variants may use exactly the same physical token width.
        for key in tuple(self.entries):
            variant = key[1]
            if isinstance(variant, CapacityVariant) and variant.capacity not in shared:
                del self.entries[key]
        for capacity in self.prefill_plans.keys() - set(shared):
            del self.prefill_plans[capacity]
        self.captured_prefill_capacities = shared
        if not shared:
            self.prefill_provider = None

    def select_prefill(self, spans: tuple[LoopSpan, ...], tokens: int) -> PrefillCapacity | None:
        if not self.captured_prefill_capacities or not spans or not all(s.prefill for s in spans):
            return None
        if self.prefill_provider is None or not self.prefill_provider.supports_batch(spans):
            return None
        return self.prefill_policy.select(
            self.captured_prefill_capacities,
            tokens=tokens,
            requests=len(spans),
            piecewise_size=self.padded_piecewise_size(tokens),
        )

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
        requests,
        tokens,
        prefill,
        targets,
        *,
        capacity: PrefillCapacity | None = None,
    ):
        model = runner.get_model()
        mode = self.mode.mixed_mode() if prefill else self.mode.decode_mode()
        if capacity is not None:
            mode = CUDAGraphMode.FULL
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
                # A single live request can occupy the whole capacity, even
                # though MRv2 distributes dummy tokens across all slots.
                max_query_len=capacity.tokens if capacity is not None else query_len + bool(extra),
                pcp_manager=runner.pcp_manager,
            )
        finally:
            _capturing_full_graph.reset(token)
        fixed = None
        if capacity is not None:
            assert self.prefill_provider is not None
            if attn.attn_metadata is None:
                raise ValueError(f"No attention metadata available for {capacity}")
            fixed = self.prefill_provider.create_plan(runner, capacity, attn.attn_metadata)
            attn = attn._replace(attn_metadata=fixed.metadata)
        inputs = runner.input_buffers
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
                storage = _persistent_metadata_storage(runner, capture)
            if mode is CUDAGraphMode.FULL:
                if fixed is not None:
                    storage.update(fixed.persistent_storage())
                if not _supports_full_graph_metadata(attn.attn_metadata, storage):
                    self._capture_inputs = None
                    return False
                self._capture_metadata = _FullGraphMetadata(attn.attn_metadata, storage)
            else:
                self._capture_metadata = capture.piecewise_metadata(
                    attn.attn_metadata,
                    min(tokens, self.config.scheduler_config.max_num_seqs),
                    storage,
                )
        try:
            with (
                fixed.capture_scope(model) if fixed is not None else nullcontext(),
                set_forward_context(
                    attn.attn_metadata,
                    runner.vllm_config,
                    num_tokens=tokens,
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
                        if capacity is not None:
                            step.prefill_capacity = capacity
                            step.cudagraph_mode_override = CUDAGraphMode.FULL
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
                                positions=inputs.positions[:tokens],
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
        if capacity is not None and fixed is not None:
            self.prefill_plans[capacity] = fixed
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
                query_len = spans[0].token_count
                resolved = tokens or step.num_tokens_after_padding or len(spans) * query_len
                if not self._has_full_graph(query_len, resolved):
                    return CUDAGraphMode.NONE
            return mode
        mode = self.mode.mixed_mode()
        # Prefill attention plans use live host sequence lengths.
        return CUDAGraphMode.NONE if mode is CUDAGraphMode.FULL else mode

    def _entry_key(self, mode, variant, tokens, inputs, padding, metadata, cache, query_len):
        layout = None
        if mode is CUDAGraphMode.FULL:
            layout = cache.full_layout_id if cache is not None else None
            if layout is None:
                # Resolve the full backend layout once for all variants in this batch.
                # Only capture registers layouts. Runtime misses cannot grow the table.
                metadata_layout = _metadata_layout(metadata)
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
            else sum(span.token_count for span in step.ordered_spans)
        )
        if tokens not in self.sizes or mode is CUDAGraphMode.NONE or not isinstance(metadata, dict):
            return self._fallback(step, "incompatible dispatch", function, inputs)
        # Both the prepared cache and global entries use this identity. A
        # capacity capture's synthetic first row is not a replay constraint.
        query_len = None
        if step.prefill_capacity is not None:
            variant = CapacityVariant(step.prefill_capacity, variant)
        elif mode is CUDAGraphMode.FULL:
            query_len = (step.ordered_spans or step.spans)[0].token_count

        padding = context.is_padding
        cache = entry = None
        is_new = False
        if prepared is not None and prepared.attn_metadata is metadata and not self.warming_up:
            cache = prepared.graph_cache
            if cache is None or cache.source is not metadata:
                cache = prepared.graph_cache = _PreparedGraphCache(metadata)
            variant_key = mode, variant, tokens, query_len
            entry = cache.match(variant_key, inputs, padding)
        cache_miss = entry is None
        if cache_miss:
            key = self._entry_key(
                mode, variant, tokens, inputs, padding, metadata, cache, query_len
            )
            entry = self.entries.get(key)
            if entry is None:
                if not self.warming_up:
                    return self._fallback(step, "missing graph entry", function, inputs)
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
                entry.metadata_layout = (
                    None
                    if isinstance(entry.metadata, _LiveGraphMetadata)
                    else _metadata_layout(metadata)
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
