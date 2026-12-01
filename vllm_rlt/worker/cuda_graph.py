"""Capture one Inkling loop operation with vLLM's CUDA graph wrappers."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import fields, replace
from functools import partial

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
from vllm.models.inkling.nvidia.sconv_swa_attn import (
    InklingSconvMetadata,
    InklingSconvMetadataBuilder,
)
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu.cudagraph_utils import prepare_inputs_to_capture

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

logger = init_logger("vllm.rlt.loop_graph")
_SCONV_TOKEN_FIELDS = ("slot_mapping", "seq_idx", "query_start")
_POSITIONS_INPUT = 3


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
    # Packing a single request out of a batch can leave arbitrary strides on
    # singleton axes. Staging copies logical elements into the captured inputs.
    shape = tensor.shape
    dtype = tensor.dtype
    if tensor.is_contiguous():
        return shape, None, dtype
    return shape, tuple(stride for size, stride in zip(shape, tensor.stride()) if size != 1), dtype


def _same_view(left, right):
    return (
        isinstance(right, torch.Tensor)
        and left.data_ptr() == right.data_ptr()
        and left.device == right.device
        and _tensor_layout(left) == _tensor_layout(right)
    )


def _persistent_metadata_storage(runner):
    # These buffers are written by MRv2 on the replay stream and live for the
    # lifetime of the worker. Leave any temporary backend tensors staged.
    inputs = runner.input_buffers
    tables = runner.block_tables
    owners = [inputs.query_start_loc, inputs.seq_lens, tables.slot_mappings]
    owners.extend(tables.input_block_tables)
    for groups in runner.attn_groups:
        for group in groups:
            builder = group.get_metadata_builder()
            if isinstance(builder, InklingSconvMetadataBuilder):
                owners.extend((builder.seq_idx_buffer, builder.query_start_buffer))
    return {tensor.untyped_storage().data_ptr() for tensor in owners}


def _metadata_fields(metadata):
    return {
        field.name: tensor
        for field in fields(metadata)
        if isinstance(tensor := getattr(metadata, field.name), torch.Tensor) and tensor.is_cuda
    }


def _metadata_layout(metadata):
    layout = {}
    for value in metadata.values():
        if id(value) not in layout:
            layout[id(value)] = (
                type(value),
                tuple(
                    (name, _tensor_layout(tensor))
                    for name, tensor in _metadata_fields(value).items()
                ),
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
                for name, tensor in _metadata_fields(value).items():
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
        self.valid = True

    def stage(self, metadata):
        if metadata is not self.source:
            self.source = metadata
            self.valid = all(
                metadata.get(layer) is metadata.get(original) for layer, original in self.aliases
            ) and all(
                type(metadata.get(layer)) is type(self.metadata[layer])
                and all(
                    _same_view(target, getattr(metadata[layer], name)) for name, target in borrowed
                )
                for layer, _, borrowed in self.bindings
            )
            if self.valid:
                for layer, fields, _ in self.bindings:
                    value = metadata[layer]
                    for name, target in fields:
                        target.copy_(getattr(value, name))
        return self.metadata if self.valid else None


class _PiecewiseGraphMetadata:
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
                or not _same_view(target.block_table[:1], table[:1])
                or any(
                    not _same_view(getattr(target, field), getattr(source, field))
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


class _GraphEntry:
    def __init__(
        self,
        config,
        mode,
        function,
        inputs,
        full_metadata,
        piecewise_metadata,
        *,
        stack_input_blocks,
        padding,
        persistent_inputs,
        shared_stack=None,
    ):
        positions = inputs[_POSITIONS_INPUT]
        self.borrowed_positions = persistent_inputs is not None and _same_view(
            positions, persistent_inputs.positions[: positions.numel()]
        )
        self.borrowed_padding = (
            persistent_inputs is not None
            and padding is not None
            and _same_view(padding, persistent_inputs.is_padding[: padding.numel()])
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
        self.full_metadata = full_metadata
        self.piecewise_metadata = piecewise_metadata
        self.stack_input_blocks = stack_input_blocks
        self.padding = padding if self.borrowed_padding else None
        if mode is CUDAGraphMode.FULL:
            self.forward = CUDAGraphWrapper(
                function, config, mode, CUDAGraphOptions(gc_disable=True)
            )
        else:
            self.forward = BreakableCUDAGraphWrapper(function, config, mode)

    def stage_metadata(self, metadata):
        if self.full_metadata is not None:
            return self.full_metadata.stage(metadata)
        assert self.piecewise_metadata is not None
        return self.piecewise_metadata.stage(metadata)

    def stage_inputs(self, inputs):
        copies = []
        if self.inputs[0] is not inputs[0]:
            blocks = self.stack_input_blocks
            copies.append((self.inputs[0][:blocks], inputs[0][:blocks]))
        for index, (buffer, source) in enumerate(zip(self.inputs[1:], inputs[1:], strict=True), 1):
            if (
                buffer is not None
                and buffer is not source
                and (index != _POSITIONS_INPUT or not self.borrowed_positions)
            ):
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
            or _same_view(self.inputs[_POSITIONS_INPUT], inputs[_POSITIONS_INPUT])
        ) and (not self.borrowed_padding or _same_view(self.padding, padding))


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
        self.compact_core_graphs = {}
        self.packed_core_graphs = {}
        self.capture_stream = torch.cuda.Stream()
        self._capture_metadata: _FullGraphMetadata | None = None
        self._capture_piecewise: _PiecewiseGraphMetadata | None = None
        self._capture_inputs = None
        self._capture_stacks = {}
        self.full_decode_sizes: tuple[int, ...] = ()
        self.full_verify_sizes: tuple[int, ...] = ()
        self.piecewise_sizes: tuple[int, ...] = ()
        self.warming_up = False
        self.warmed_up = False

    def warmup(self, runner, layout: LoopLayout, *, profile_only=False):
        depth = layout.num_loops
        # Inkling shares each CORE graph between continuing and terminal rows.
        graphs_per_size = depth + 2
        self.warming_up = True
        full_decode = self.mode.decode_mode() is CUDAGraphMode.FULL
        captured_decode_sizes = []
        captured_piecewise_sizes = []
        prefill_pipeline = getattr(runner, "_prefill_pipeline", False)
        try:
            packed_cache = None
            if (
                prefill_pipeline
                and self.prefill_sizes
                and runner.parallel_config.tensor_parallel_size == 1
                and self.config.kv_transfer_config is None
                and self.config.lora_config is None
                and runner.fast_prefill is None
                and runner._supports_input_layout(())
            ):
                from vllm_rlt.models.inkling2.kv_cache_view import PackedInklingCache

                candidate = PackedInklingCache(runner.get_model().model)
                if candidate.available:
                    packed_cache = candidate
            for tokens in reversed(self.decode_sizes):
                before = len(self.entries)
                self._warm_shape(runner, tokens, tokens, False, (depth,))
                if full_decode:
                    captured = len(self.entries) - before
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
                self._warm_shape(runner, requests, tokens, True, (depth,))
                captured = sum(
                    key[0] is CUDAGraphMode.PIECEWISE and key[2] == tokens for key in self.entries
                )
                if captured >= graphs_per_size:
                    captured_piecewise_sizes.append(tokens)
                if prefill_pipeline:
                    if packed_cache is None:
                        self._warm_compact_core(runner, tokens)
                    else:
                        self._warm_packed_core(runner, tokens, packed_cache)
            verify_sizes = []
            if self.verify_sizes and depth > 1:
                from vllm.models.inkling2.nvidia.ops.attention import plan_decode_attention

                layers = runner.get_model().model.layers
                verify_targets = (depth, *range(2, depth)) if layout.variable_depth else (depth,)
                verify_steps = graphs_per_size + len(verify_targets) - 1
                for size in self.verify_sizes:
                    if all(
                        plan_decode_attention(
                            layer.attn.is_local,
                            size,
                            self.verify_query_len,
                            layer.attn.num_heads,
                            layer.attn.num_kv_heads,
                            layer.attn.rel_extent,
                        )
                        for layer in layers
                    ):
                        count = len(self.entries)
                        self._warm_shape(
                            runner,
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
            logger.info(
                "RLT CUDA Graph %s complete: %d per-op graphs, "
                "FULL decode batches=%s with %d graphs per batch, "
                "PIECEWISE prefill capture sizes=%s",
                "memory estimate capture" if profile_only else "startup warmup",
                len(self.entries),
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

    def _warm_packed_core(self, runner, tokens, cache):
        from vllm_rlt.models.inkling2.packed_core_graph import PackedCoreGraphBuffers

        inputs = PackedCoreGraphBuffers(runner, runner.get_model().model, cache, tokens)
        inputs.warm_initial_inputs()
        graph = self._capture_core_graph(runner, tokens, inputs.forward)
        self.packed_core_graphs[tokens] = graph, inputs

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

    def _warm_compact_core(self, runner, tokens):
        from vllm_rlt.models.inkling2.compact_core import run_compact_layers

        model = runner.get_model().model
        prototype = model.layers[model.loop_core.start].attn_norm.weight
        hidden = prototype.shape[-1]
        workspaces = (
            prototype.new_empty((3, tokens, hidden), dtype=runner.model_config.dtype),
            prototype.new_empty((tokens, hidden), dtype=runner.model_config.dtype),
        )
        runnable = partial(run_compact_layers, model)
        entry = self._capture_core_graph(runner, tokens, runnable, *workspaces)
        self.compact_core_graphs[tokens] = entry, workspaces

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

    def _warm_shape(self, runner, requests, tokens, prefill, targets):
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
        if isinstance(attn.attn_metadata, dict):
            if mode is CUDAGraphMode.FULL:
                storage = frozenset()
                if (
                    runner.pcp_manager is None
                    and runner.dcp_size == 1
                    and runner.ubatch_runner is None
                ):
                    self._capture_inputs = inputs
                    storage = _persistent_metadata_storage(runner)
                self._capture_metadata = _FullGraphMetadata(attn.attn_metadata, storage)
            elif mode is CUDAGraphMode.PIECEWISE:
                # Every op of this shape reads the same runtime SConv layout.
                storage = frozenset()
                if (
                    runner.pcp_manager is None
                    and runner.dcp_size == 1
                    and runner.ubatch_runner is None
                ):
                    self._capture_inputs = inputs
                    storage = _persistent_metadata_storage(runner)
                self._capture_piecewise = _PiecewiseGraphMetadata(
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
                tail_moe = getattr(runner, "_coda_tail_moe", False)
                for num_loops in targets:
                    coda_tail_moe = tail_moe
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
                        step.max_model_len = self.config.model_config.max_model_len
                        if not prefill and query_len > 1 and mode is CUDAGraphMode.FULL:
                            step.is_uniform_decode = True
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
        finally:
            self._capture_metadata = None
            self._capture_piecewise = None
            self._capture_inputs = None

    def run(self, variant, step, function, *inputs, stack_input_blocks, stack_output_blocks):
        context = get_forward_context()
        metadata = context.attn_metadata
        prepared = step.prepared_batch
        uniform_decode = step.is_uniform_decode
        if uniform_decode is None:
            uniform_decode = all(
                not span.prefill and span.token_count == 1 for span in step.ordered_spans
            )
        tokens = step.num_tokens_after_padding or (
            prepared.input_batch.num_tokens
            if prepared is not None
            else sum(span.token_count for span in step.ordered_spans)
        )
        mode = self.mode.decode_mode() if uniform_decode else self.mode.mixed_mode()
        if mode is CUDAGraphMode.FULL and not uniform_decode:
            # Inkling's full prefill attention chooses its plan with host sequence lengths.
            mode = CUDAGraphMode.NONE
        if tokens not in self.sizes or mode is CUDAGraphMode.NONE or not isinstance(metadata, dict):
            return function(*inputs)

        layout = None
        if mode is CUDAGraphMode.FULL:
            if prepared is not None and prepared.attn_metadata is metadata:
                if prepared.attn_metadata_layout is None:
                    prepared.attn_metadata_layout = _metadata_layout(metadata)
                layout = prepared.attn_metadata_layout
            else:
                layout = _metadata_layout(metadata)
        key = (
            mode,
            variant,
            tokens,
            tuple(_graph_input_layout(tensor) if tensor is not None else None for tensor in inputs),
            layout,
            _tensor_layout(context.is_padding) if context.is_padding is not None else None,
        )
        entry = self.entries.get(key)
        if entry is None and not self.warming_up:
            return function(*inputs)
        padding = context.is_padding
        is_new = entry is None
        if is_new:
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
                self._capture_piecewise,
                stack_input_blocks=stack_input_blocks,
                padding=padding,
                persistent_inputs=self._capture_inputs,
                shared_stack=stack,
            )
        if not entry.matches_borrowed_inputs(inputs, padding):
            return function(*inputs)
        staged_metadata = entry.stage_metadata(metadata)
        if staged_metadata is None:
            return function(*inputs)
        entry.stage_inputs(inputs)
        previous = context.cudagraph_runtime_mode, context.batch_descriptor
        if padding is not None and not entry.borrowed_padding:
            if entry.padding is None:
                entry.padding = padding.clone()
            else:
                entry.padding.copy_(padding)
        context.attn_metadata = staged_metadata
        context.is_padding = entry.padding
        context.batch_descriptor = BatchDescriptor(num_tokens=tokens)
        try:
            if is_new:
                context.cudagraph_runtime_mode = CUDAGraphMode.NONE
                entry.forward(*entry.inputs)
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
            output = entry.forward(*entry.inputs)
            if stack_output_blocks:
                if prepared is not None and prepared.keep_model_state:
                    # A batch change unpacks live state before another replay
                    # can overwrite this shared stack on the same stream.
                    step.graph_stack = entry.inputs[0]
                elif inputs[0] is not entry.inputs[0]:
                    inputs[0][:stack_output_blocks].copy_(entry.inputs[0][:stack_output_blocks])
            return output
        finally:
            context.attn_metadata = metadata
            context.is_padding = padding
            context.cudagraph_runtime_mode, context.batch_descriptor = previous
