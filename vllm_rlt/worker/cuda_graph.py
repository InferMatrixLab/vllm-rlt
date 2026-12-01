"""Capture and replay loop operations and uniform decode tokens with vLLM CUDA graphs."""

from bisect import bisect_left
from collections.abc import Callable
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
from vllm.forward_context import BatchDescriptor, get_forward_context, set_forward_context
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu.cudagraph_utils import prepare_inputs_to_capture

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

logger = init_logger("vllm.rlt.loop_graph")
_POSITIONS_INPUT = 3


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


class LoopGraphCapture(Protocol):
    """Model-owned inputs and capabilities for one KV cache generation."""

    def persistent_metadata_storage(self) -> set[int]: ...

    def piecewise_metadata(
        self, metadata: dict[str, Any], max_reqs: int, persistent_storage: set[int]
    ) -> GraphMetadata: ...

    def core_graph(self, tokens: int) -> CoreGraphCapture | None: ...

    def supports_verify(self, requests: int, query_len: int) -> bool: ...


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
    return {
        tensor.untyped_storage().data_ptr() for tensor in owners
    } | capture.persistent_metadata_storage()


@cache
def _metadata_field_names(metadata_type):
    return tuple(field.name for field in fields(metadata_type))


def _metadata_fields(metadata):
    for name in _metadata_field_names(type(metadata)):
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
                self.bindings.append((layer, tuple(buffers.items()), tuple(borrowed.items())))
            original_layer, self.metadata[layer] = by_source[id(value)]
            if layer != original_layer:
                self.aliases.append((layer, original_layer))
        self.source = metadata
        self.staged = self.metadata

    def stage(self, metadata):
        if metadata is not self.source:
            self.source = metadata
            valid = all(
                metadata.get(layer) is metadata.get(original) for layer, original in self.aliases
            ) and all(
                type(metadata.get(layer)) is type(self.metadata[layer])
                and all(
                    same_tensor_view(target, getattr(metadata[layer], name))
                    for name, target in borrowed
                )
                for layer, _, borrowed in self.bindings
            )
            self.staged = self.metadata if valid else None
            if valid:
                for layer, fields, _ in self.bindings:
                    value = metadata[layer]
                    for name, target in fields:
                        target.copy_(getattr(value, name))
        return self.staged


class _GraphEntry:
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
        shared_stack=None,
    ):
        self.stack_input_blocks = stack_input_blocks
        if stack_input_blocks:
            positions = inputs[_POSITIONS_INPUT]
            self.borrowed_positions = persistent_inputs is not None and same_tensor_view(
                positions, persistent_inputs.positions[: positions.numel()]
            )
            self.inputs = (
                shared_stack if shared_stack is not None else inputs[0].clone(),
                *(
                    tensor
                    if tensor is None or (i == _POSITIONS_INPUT and self.borrowed_positions)
                    else tensor.clone()
                    for i, tensor in enumerate(inputs[1:], 1)
                ),
            )
            self.borrowed_padding = (
                persistent_inputs is not None
                and padding is not None
                and same_tensor_view(padding, persistent_inputs.is_padding[: padding.numel()])
            )
            self.padding = padding if self.borrowed_padding else None
        else:
            assert persistent_inputs is not None and padding is not None
            ids = persistent_inputs.input_ids[: inputs[0].numel()]
            positions = persistent_inputs.positions[: inputs[1].numel()]
            self.inputs = ids, positions
            self.input_ids_view = _view_signature(ids)
            self.padding = persistent_inputs.is_padding[: padding.numel()]
            self.borrowed_positions = self.borrowed_padding = True
        self.metadata = metadata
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
        if not self.stack_input_blocks:
            return ()
        return tuple(
            (index, buffer)
            for index, buffer in enumerate(self.inputs[1:], 1)
            if buffer is not None and (index != _POSITIONS_INPUT or not self.borrowed_positions)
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
        if not self.stack_input_blocks:
            return (
                _matches_view(inputs[0], self.input_ids_view)
                and _matches_view(inputs[1], self.positions_view)
                and _matches_view(padding, self.padding_view)
            )
        return (
            not self.borrowed_positions
            or _matches_view(inputs[_POSITIONS_INPUT], self.positions_view)
        ) and (not self.borrowed_padding or _matches_view(padding, self.padding_view))

    def replay_with_alternate_views(self, positions, padding):
        """Stage alternate per-op inputs on the replay stream, then restore MRv2's values."""
        saved = []
        try:
            for borrowed, target, source in (
                (self.borrowed_positions, self.inputs[_POSITIONS_INPUT], positions),
                (self.borrowed_padding, self.padding, padding),
            ):
                if borrowed and not same_tensor_view(target, source):
                    saved.append((target, target.clone()))
                    if target.untyped_storage().data_ptr() == source.untyped_storage().data_ptr():
                        source = source.clone()
                    target.copy_(source)
            return self.forward(*self.inputs)
        finally:
            for target, original in saved:
                target.copy_(original)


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
            if index == _POSITIONS_INPUT and entry.borrowed_positions
            else _view_signature(tensor)
            for index, tensor in enumerate(inputs)
        )
        padding_view = entry.padding_view if entry.borrowed_padding else _view_signature(padding)
        self.hits[key] = entry, views, padding_view


class LoopCudaGraphManager:
    def __init__(self, config, mode):
        self.config = config
        self.mode = mode
        compilation = config.compilation_config
        scheduler = config.scheduler_config
        prefill_limit = min(
            scheduler.max_num_batched_tokens,
            scheduler.max_num_seqs * config.model_config.max_model_len,
        )
        prefill_sizes = sorted(set(compilation.prefill_cudagraph_capture_token_sizes or ()))
        self.prefill_sizes = tuple(
            size
            for size in prefill_sizes
            if mode.mixed_mode() is CUDAGraphMode.PIECEWISE and 0 < size <= prefill_limit
        )
        decode_limit = min(scheduler.max_num_seqs, scheduler.max_num_batched_tokens)
        if mode.decode_mode() is CUDAGraphMode.FULL:
            self.decode_sizes = tuple(
                requests
                for requests, _ in decode_cudagraph_capture_shapes(
                    compilation.decode_cudagraph_capture_request_sizes or (),
                    {1: decode_limit},
                    decode_cudagraph_capture_max_tokens(compilation),
                )
            )
        elif mode.decode_mode() is CUDAGraphMode.PIECEWISE:
            self.decode_sizes = tuple(size for size in prefill_sizes if 0 < size <= decode_limit)
        else:
            self.decode_sizes = ()
        options = LoopRuntimeConfig.from_additional_config(
            getattr(config, "additional_config", None)
        )
        self.verify_query_len = options.speculative_tokens + 1
        verify_limit = min(prefill_limit, decode_cudagraph_capture_max_tokens(compilation))
        self.verify_sizes = (
            tuple(
                size for size in self.decode_sizes if size * self.verify_query_len <= verify_limit
            )
            if options.speculative_tokens > 1 and mode.decode_mode() is CUDAGraphMode.FULL
            else ()
        )
        self.sizes = frozenset(
            self.prefill_sizes
            + self.decode_sizes
            + tuple(size * self.verify_query_len for size in self.verify_sizes)
        )
        self.entries = {}
        self._full_layout_ids = {}
        self.compact_core_graphs = {}
        self.packed_core_graphs = {}
        self.capture_stream = torch.cuda.Stream()
        self._capture_metadata: GraphMetadata | None = None
        self._capture_inputs = None
        self._capture_stacks = {}
        self.full_decode_sizes: tuple[int, ...] = ()
        self.full_verify_sizes: tuple[int, ...] = ()
        self.piecewise_sizes: tuple[int, ...] = ()
        self.warming_up = False
        self.warmed_up = False

    def warmup(self, runner, layout: LoopLayout, *, profile_only=False):
        depth = layout.num_loops
        fused_depths = ()
        if layout.has_prelude and layout.has_coda and not layout.early_exit:
            fused_depths = range(1, depth + 1) if layout.variable_depth else (depth,)
        # Each CORE graph serves both continuing and terminal rows.
        graphs_per_size = depth + 2
        self.warming_up = True
        full_decode = self.mode.decode_mode() is CUDAGraphMode.FULL
        captured_decode_sizes = []
        captured_piecewise_sizes = []
        try:
            capture: LoopGraphCapture = runner.model_state.create_loop_graph_capture(
                runner, has_prefill_shapes=bool(self.prefill_sizes)
            )
            for tokens in reversed(self.decode_sizes):
                captured = self._warm_shape(
                    runner, capture, tokens, tokens, False, (depth,), fused_depths
                )
                if full_decode:
                    if captured == graphs_per_size:
                        captured_decode_sizes.append(tokens)
                    else:
                        logger.warning(
                            "RLT FULL batch %d captured %d/%d per-op graphs",
                            tokens,
                            captured,
                            graphs_per_size,
                        )
            for tokens in reversed(self.prefill_sizes):
                requests = cdiv(tokens, self.config.model_config.max_model_len)
                self._warm_shape(runner, capture, requests, tokens, True, (depth,))
                captured = sum(
                    key[0] is CUDAGraphMode.PIECEWISE and key[2] == tokens for key in self.entries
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
            verify_sizes = []
            if self.verify_sizes and depth > 1:
                verify_targets = (depth, *range(2, depth)) if layout.variable_depth else (depth,)
                verify_steps = graphs_per_size + len(verify_targets) - 1
                for size in self.verify_sizes:
                    if capture.supports_verify(size, self.verify_query_len):
                        count = len(self.entries)
                        self._warm_shape(
                            runner,
                            capture,
                            size,
                            size * self.verify_query_len,
                            False,
                            verify_targets,
                        )
                        if len(self.entries) - count == verify_steps:
                            verify_sizes.append(size)
                logger.info(
                    "RLT FULL verify query width=%d request sizes=%s",
                    self.verify_query_len,
                    verify_sizes,
                )
            fused_count = sum(entry.stack_input_blocks == 0 for entry in self.entries.values())
            logger.info(
                "RLT CUDA Graph %s complete: %d per-op graphs, %d whole-token graphs, "
                "FULL decode batches=%s with %d per-op graphs per batch, "
                "PIECEWISE prefill capture sizes=%s",
                "memory estimate capture" if profile_only else "startup warmup",
                len(self.entries) - fused_count,
                fused_count,
                sorted(captured_decode_sizes),
                graphs_per_size,
                sorted(captured_piecewise_sizes),
            )
            self.warmed_up = not profile_only
            if self.warmed_up:
                self.full_decode_sizes = tuple(sorted(captured_decode_sizes))
                self.full_verify_sizes = tuple(verify_sizes)
                self.piecewise_sizes = tuple(sorted(captured_piecewise_sizes))
        finally:
            self.warming_up = False
            self._capture_stacks.clear()

    def discard_profile_captures(self) -> None:
        self.entries.clear()
        self._full_layout_ids.clear()
        self.compact_core_graphs.clear()
        self.packed_core_graphs.clear()

    def padded_decode_size(self, tokens):
        index = bisect_left(self.full_decode_sizes, tokens)
        if index >= len(self.full_decode_sizes):
            return None
        return self.full_decode_sizes[index]

    def get_padded_verify_num_reqs(self, requests):
        index = bisect_left(self.full_verify_sizes, requests)
        if index < len(self.full_verify_sizes):
            return self.full_verify_sizes[index]
        return None

    def padded_piecewise_size(self, tokens):
        index = bisect_left(self.piecewise_sizes, tokens)
        if index >= len(self.piecewise_sizes):
            return None
        return self.piecewise_sizes[index]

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
            current = torch.cuda.current_stream()
            self.capture_stream.wait_stream(current)
            with torch.cuda.stream(self.capture_stream):
                entry(*workspaces)
            current.wait_stream(self.capture_stream)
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
        self, runner, capture: LoopGraphCapture, requests, tokens, prefill, targets, fused_depths=()
    ):
        model = runner.get_model()
        mode = self.mode.mixed_mode() if prefill else self.mode.decode_mode()
        query_len, extra = divmod(tokens, requests)
        attn = prepare_inputs_to_capture(
            requests,
            tokens,
            runner.model_state,
            runner.input_buffers,
            runner.block_tables,
            runner.attn_groups,
            runner.kv_cache_config,
            full_cudagraph=mode is CUDAGraphMode.FULL,
            max_query_len=query_len + bool(extra),
            pcp_manager=runner.pcp_manager,
        )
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
                self._capture_metadata = _FullGraphMetadata(attn.attn_metadata, storage)
            else:
                self._capture_metadata = capture.piecewise_metadata(
                    attn.attn_metadata,
                    min(tokens, self.config.scheduler_config.max_num_seqs),
                    storage,
                )
        try:
            with set_forward_context(
                attn.attn_metadata,
                runner.vllm_config,
                num_tokens=tokens,
                slot_mapping=attn.slot_mappings,
                is_padding=inputs.is_padding[:tokens],
            ):

                def warm(step):
                    step.max_model_len = self.config.model_config.max_model_len
                    step.coda_tail_moe = getattr(runner, "_coda_tail_moe", False)
                    step.ordered_spans = step.spans
                    context = loop_execution.set(step)
                    try:
                        model(
                            input_ids=inputs.input_ids[:tokens], positions=inputs.positions[:tokens]
                        )
                    finally:
                        loop_execution.reset(context)

                before = len(self.entries)
                for num_loops in targets:
                    states = {}
                    plan = (
                        [(LoopOp.PRELUDE, 0)]
                        + [(LoopOp.CORE, depth) for depth in range(num_loops)]
                        + [(LoopOp.CODA, 0)]
                    )
                    for op, depth in plan:
                        spans = tuple(
                            replace(
                                row,
                                depth=depth,
                                last_core=op is LoopOp.CORE and depth == num_loops - 1,
                            )
                            for row in rows
                        )
                        step = LoopExecution(op, spans, states, {}, self)
                        if not prefill and query_len > 1 and mode is CUDAGraphMode.FULL:
                            step.is_uniform_decode = True
                        warm(step)
                per_op = len(self.entries) - before
                if (
                    fused_depths
                    and not prefill
                    and tokens == requests
                    and mode is CUDAGraphMode.FULL
                    and self._capture_inputs is not None
                    and getattr(model, "rlt_chained_core", False)
                ):
                    spans = tuple(replace(row, last_core=True, sample=True) for row in rows)
                    for depth_limit in fused_depths:
                        step = LoopExecution(LoopOp.CODA, spans, {}, {}, self)
                        step.fused_token = step.is_uniform_decode = True
                        step.core_end_depth = depth_limit - 1
                        warm(step)
                return per_op
        finally:
            self._capture_metadata = None
            self._capture_inputs = None

    def mode_for(self, step):
        uniform_decode = step.is_uniform_decode
        if uniform_decode is None:
            uniform_decode = all(
                not span.prefill and span.token_count == 1 for span in step.ordered_spans
            )
        if uniform_decode:
            return self.mode.decode_mode()
        mode = self.mode.mixed_mode()
        # Prefill attention plans use live host sequence lengths.
        return CUDAGraphMode.NONE if mode is CUDAGraphMode.FULL else mode

    def _entry_key(self, mode, variant, tokens, inputs, padding, metadata, cache):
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
            tuple(map(_graph_input_layout, inputs)),
            layout,
            _tensor_layout(padding) if padding is not None else None,
        )

    def _new_entry(self, mode, function, inputs, padding, tokens, stack_input_blocks):
        assert self._capture_metadata is not None
        stack = None
        if stack_input_blocks:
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
        )
        entry.batch_descriptor = BatchDescriptor(num_tokens=tokens)
        return entry

    def run(
        self,
        variant,
        step,
        function,
        *inputs,
        mode,
        stack_input_blocks,
        stack_output_blocks,
        fallback=None,
    ):
        """Capture or replay; on a miss use the caller's staged path, or the op itself."""
        on_miss = function if fallback is None else fallback
        context = get_forward_context()
        metadata = context.attn_metadata
        prepared = step.prepared_batch
        if stack_input_blocks:
            tokens = step.num_tokens_after_padding or (
                prepared.input_batch.num_tokens
                if prepared is not None
                else sum(span.token_count for span in step.ordered_spans)
            )
        else:
            tokens = inputs[0].numel()
        if tokens not in self.sizes or mode is CUDAGraphMode.NONE or not isinstance(metadata, dict):
            return on_miss(*inputs)

        padding = context.is_padding
        cache = entry = variant_key = None
        is_new = False
        alternate_views = False
        owner = prepared if prepared is not None and prepared.attn_metadata is metadata else None
        if owner is None and step.fused_token:
            owner = step
        if owner is not None and not self.warming_up:
            cache = owner.graph_cache
            if cache is None or cache.source is not metadata:
                cache = owner.graph_cache = _PreparedGraphCache(metadata)
            # Each fused stage visits its graph once. Only the layout is reused.
            if not step.fused_token:
                variant_key = mode, variant, tokens
                entry = cache.match(variant_key, inputs, padding)
        cache_miss = entry is None
        if cache_miss:
            key = self._entry_key(mode, variant, tokens, inputs, padding, metadata, cache)
            entry = self.entries.get(key)
            if entry is None:
                if not self.warming_up:
                    return on_miss(*inputs)
                is_new = True
                entry = self._new_entry(mode, function, inputs, padding, tokens, stack_input_blocks)
            if not entry.matches_borrowed_inputs(inputs, padding):
                if not (step.fused_token and stack_input_blocks and not self.warming_up):
                    return on_miss(*inputs)
                alternate_views = True
        # Even a cached entry can share metadata buffers with an intervening forward.
        # The model's stager reuses the current source or restores the displaced one.
        staged_metadata = entry.metadata.stage(metadata)
        if staged_metadata is None:
            return on_miss(*inputs)
        if cache_miss and variant_key is not None:
            cache.remember(variant_key, entry, inputs, padding)
        if stack_input_blocks:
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
                if stack_input_blocks:
                    entry.stage_inputs(inputs)
                context.cudagraph_runtime_mode = mode
                current = torch.cuda.current_stream()
                self.capture_stream.wait_stream(current)
                with torch.cuda.stream(self.capture_stream):
                    entry.forward(*entry.inputs)
                current.wait_stream(self.capture_stream)
                self.entries[key] = entry
                span = step.ordered_spans[0]
                logger.debug(
                    "rlt captured %s %s for %d tokens (depth=%d, terminal=%s)",
                    mode.name,
                    step.op.value,
                    tokens,
                    span.depth,
                    span.last_core,
                )
            context.cudagraph_runtime_mode = mode
            output = (
                entry.replay_with_alternate_views(inputs[_POSITIONS_INPUT], padding)
                if alternate_views
                else entry.forward(*entry.inputs)
            )
            if stack_output_blocks:
                if step.fused_token or (prepared is not None and prepared.keep_model_state):
                    # A fused token consumes the shared stack within this forward.
                    # Other live frames are unpacked before changing batches.
                    step.graph_stack = entry.inputs[0]
                elif inputs[0] is not entry.inputs[0]:
                    inputs[0][:stack_output_blocks].copy_(entry.inputs[0][:stack_output_blocks])
            return output
        finally:
            context.attn_metadata = metadata
            context.is_padding = padding
            context.cudagraph_runtime_mode, context.batch_descriptor = previous
