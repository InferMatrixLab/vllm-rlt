"""Inkling's loop graph capture inputs and attention capabilities."""

from functools import partial

import torch
from vllm.models.inkling.nvidia.sconv_swa_attn import (
    InklingSconvMetadata,
    InklingSconvMetadataBuilder,
)

from vllm_rlt.models.inkling2.compact_core import (
    finish_packed_layer,
    prepare_packed_mlp,
    prepare_packed_qkv,
    project_core_attention,
    run_compact_layers,
)
from vllm_rlt.models.inkling2.metadata import SconvGraphMetadata, use_attention_metadata
from vllm_rlt.models.inkling2.state import pack_core_inputs
from vllm_rlt.worker.cuda_graph import CoreGraphCapture, LoopGraphCapture


class InklingGraphCapture(LoopGraphCapture):
    """Supply model-specific buffers for one capture pass."""

    def __init__(self, runner, model, prefill_pipeline, packed_cache):
        self.runner = runner
        self.model = model
        self.prefill_pipeline = prefill_pipeline
        self.packed_cache = packed_cache

    supports_full_prefill = True

    def prefill_shapes(self, sizes, max_requests):
        from vllm_rlt.models.inkling2.capacity_prefill import prefill_shapes

        return prefill_shapes(self.runner, sizes, max_requests)

    @staticmethod
    def supports_prefill_batch(spans):
        # A single-token row may be classified as decode by the attention builder.
        return all(s.token_start == 0 and s.token_count > 1 and not s.coda_remainder for s in spans)

    def create_prefill_plan(self, shape, metadata):
        from vllm_rlt.models.inkling2.capacity_prefill import InklingPrefillPlan

        return InklingPrefillPlan(self.runner, shape, metadata)

    def persistent_metadata_storage(self) -> set[int]:
        storage: set[int] = set()
        for groups in self.runner.attn_groups:
            for group in groups:
                builder = group.get_metadata_builder()
                if isinstance(builder, InklingSconvMetadataBuilder):
                    storage.update(
                        tensor.untyped_storage().data_ptr()
                        for tensor in (builder.seq_idx_buffer, builder.query_start_buffer)
                    )
        return storage

    @staticmethod
    def piecewise_metadata(metadata, max_reqs, persistent_storage) -> SconvGraphMetadata:
        # Captured short convolution reads fixed buffers and attention reads live metadata.
        return SconvGraphMetadata(metadata, max_reqs, persistent_storage)

    def core_graph(self, tokens: int) -> CoreGraphCapture | None:
        if not self.prefill_pipeline:
            return None
        if self.packed_cache is not None:
            inputs = PackedCoreGraphBuffers(self.runner, self.model, self.packed_cache, tokens)
            inputs.warm_initial_inputs()
            return CoreGraphCapture(inputs.forward, packed_replay=inputs)
        prototype = self.model.layers[self.model.loop_core.start].attn_norm.weight
        hidden = prototype.shape[-1]
        dtype = self.runner.model_config.dtype
        workspaces = (
            prototype.new_empty((3, tokens, hidden), dtype=dtype),
            prototype.new_empty((tokens, hidden), dtype=dtype),
        )
        return CoreGraphCapture(partial(run_compact_layers, self.model), workspaces)

    def supports_verify(self, requests: int, query_len: int) -> bool:
        from vllm.models.inkling2.nvidia.ops.attention import plan_decode_attention

        return all(
            plan_decode_attention(
                layer.attn.is_local,
                requests,
                query_len,
                layer.attn.num_heads,
                layer.attn.num_kv_heads,
                layer.attn.rel_extent,
            )
            for layer in self.model.layers
        )


class PackedCoreGraphBuffers:
    def __init__(self, runner, model, cache, width):
        self.model = model
        self.width = width
        core = model.loop_core
        block_size = model.block_size
        self.prelude_blocks = sum(i % block_size == 0 for i in range(core.start))
        self.core_blocks = sum(i % block_size == 0 for i in core)
        self.completed = self.prelude_blocks + self.core_blocks
        prototype = model.layers[core.start].attn_norm.weight
        hidden = prototype.shape[-1]
        dtype = runner.model_config.dtype
        self.stack = prototype.new_zeros((model._max_loop_blocks() + 1, width, hidden), dtype=dtype)
        self.bank = prototype.new_zeros((self.core_blocks, width, hidden), dtype=dtype)
        self.positions = prototype.new_zeros(width, dtype=torch.int64)
        self.routes = prototype.new_full((width,), -1, dtype=torch.int64)
        self.rows = torch.arange(width, device=prototype.device)
        # The native controller mixes FP32 inputs. First-pass BF16 values can
        # be stored here exactly and are selected without another norm.
        self.initial = prototype.new_zeros(
            (model.layers[core.start].num_attn_inputs, width, hidden), dtype=torch.float32
        )
        self.qkv = prototype.new_empty((3, width, hidden), dtype=dtype)
        self.mlp = prototype.new_empty((1, width, hidden), dtype=dtype)
        self.coda = prototype.new_empty(
            (model.layers[core.stop].num_attn_inputs, width, hidden), dtype=dtype
        )
        self.seq_idx = prototype.new_zeros(width, dtype=torch.int32)
        self.query_start = prototype.new_zeros(width, dtype=torch.int32)

        group_for = {
            name: index
            for index, group in enumerate(runner.kv_cache_config.kv_cache_groups)
            for name in group.layer_names
        }
        by_route: dict[tuple[tuple[int, ...], tuple[int, ...]], InklingSconvMetadata] = {}
        self.conv_metadata = {}
        self.conv_sources = []
        self.conv_owners = []
        for i, layer in enumerate(cache.layers):
            groups = tuple(group_for[name] for name in layer.conv_names)
            key = groups, layer.conv_view.first_pages
            owner = layer.attention.conv_states[0]
            metadata = by_route.get(key)
            if metadata is None:
                tables = runner.block_tables.input_block_tables
                columns = max(tables[group].shape[1] for group in groups)
                metadata = InklingSconvMetadata(
                    prototype.new_zeros((runner.max_num_reqs, columns), dtype=torch.int32),
                    prototype.new_full((width,), -1, dtype=torch.int64),
                    self.seq_idx,
                    self.query_start,
                )
                by_route[key] = metadata
                self.conv_sources.append((i, owner.prefix, metadata))
            self.conv_metadata[owner.prefix] = metadata
            self.conv_owners.append(owner)

    def warm_initial_inputs(self):
        # Staging is outside the graph and can receive BF16 first-pass rows
        # alongside FP32 continuation rows, or FP32 continuation rows only.
        norm = self.model.layers[self.model.loop_core.start].attn_norm
        first = self.initial[:, :1].to(self.qkv.dtype)
        for source in (first, self.initial):
            pack_core_inputs(
                self.initial,
                source,
                self.initial,
                self.routes,
                0,
                norm,
                normalize_first=False,
                first_is_full=False,
            )

    def stage_replay_inputs(self, positions, execution):
        live = execution.positions.numel()
        if execution.num_blocks != self.prelude_blocks or positions.numel() != self.width:
            return False
        sources = [execution.metadata[i][1][name] for i, name, _ in self.conv_sources]
        if any(
            source.block_table.shape[1] != target.block_table.shape[1]
            or source.block_table.shape[0] > target.block_table.shape[0]
            for source, (_, _, target) in zip(sources, self.conv_sources, strict=True)
        ):
            return False
        blocks = execution.num_blocks + 1
        self.stack[:blocks, :live].copy_(execution.stack[:blocks])
        self.stack[:blocks, live:].zero_()
        self.positions.copy_(positions)
        self.bank.zero_()
        if execution.later_rows is not None:
            self.bank.index_copy_(1, execution.later_rows, execution.bank)
        self.routes[:live].copy_(torch.where(execution.row_routes >= 0, self.rows[:live], -1))
        self.routes[live:].fill_(-1)
        pack_core_inputs(
            self.initial,
            execution.first_inputs,
            execution.later_inputs,
            execution.row_routes,
            live,
            self.model.layers[self.model.loop_core.start].attn_norm,
            normalize_first=False,
            first_is_full=False,
        )
        self.seq_idx[:live].copy_(sources[0].seq_idx[:live])
        self.seq_idx[live:].zero_()
        self.query_start[:live].copy_(sources[0].query_start[:live])
        self.query_start[live:].zero_()
        for source, (_, _, target) in zip(sources, self.conv_sources, strict=True):
            target.block_table[: source.block_table.shape[0]].copy_(source.block_table)
            target.slot_mapping[:live].copy_(source.slot_mapping[:live])
            target.slot_mapping[live:].fill_(-1)
        return True

    def copy_replay_outputs(self, execution):
        live = execution.positions.numel()
        execution.num_blocks = self.completed
        execution.stack[: self.completed + 1].copy_(self.stack[: self.completed + 1, :live])
        # Decode rows may survive another replay before their CODA consumes them.
        execution.coda_inputs = self.coda[:, :live].clone(memory_format=torch.contiguous_format)

    def forward(self):
        model = self.model
        core = model.loop_core
        stack, blocks = self.stack, self.prelude_blocks
        inputs = self.initial
        with use_attention_metadata(self.conv_metadata):
            for i in core:
                layer = model.layers[i]
                messages = prepare_packed_qkv(
                    model,
                    i,
                    self.qkv,
                    inputs,
                    inputs,
                    self.bank,
                    self.routes,
                    self.width,
                    normalize_first=i != core.start,
                    first_is_full=True,
                )
                projected = project_core_attention(
                    model, i, self.qkv, memory_format=torch.preserve_format
                )
                owner = self.conv_owners[i - core.start]
                first = i % model.block_size == 0
                partial = stack[blocks]
                attention = torch.empty_like(partial)
                prepare_packed_mlp(
                    model,
                    i,
                    projected,
                    self.mlp,
                    self.positions,
                    stack[: blocks + first],
                    None if first else partial,
                    attention,
                    owner,
                    messages,
                    self.routes,
                )
                next_blocks = blocks + first
                inputs = finish_packed_layer(
                    model,
                    i,
                    layer.mlp(self.mlp[0]),
                    self.positions,
                    stack,
                    next_blocks,
                    attention,
                    None if first else partial,
                    owner,
                )
                blocks = next_blocks
        self.coda.copy_(inputs)
        return self.coda
