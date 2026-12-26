"""Prepare MRv2 model inputs and attention metadata for Inkling loop execution."""

from __future__ import annotations

from dataclasses import replace
from itertools import groupby
from operator import attrgetter
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.config import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.ubatch_utils import UBatchSlice, _slice_input_batch
from vllm.v1.worker.utils import groups_with_metadata_builders

from vllm_rlt.core.loop_types import LoopLayout
from vllm_rlt.models.inkling2.compact_core import CompactCoreGroup
from vllm_rlt.models.inkling2.kv_cache_view import PackedInklingCache
from vllm_rlt.models.inkling2.metadata import (
    configure_metadata_builders,
    step_metadata_cache,
)
from vllm_rlt.worker.loop_execution import (
    LoopExecution,
    loop_execution,
    prepare_cached_attn_metadata,
)

if TYPE_CHECKING:
    from vllm.models.inkling2.nvidia.loop import Inkling2LoopDecoderLayer, Inkling2LoopModel
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
    from vllm.v1.worker.gpu.states import RequestState
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_rlt.worker.cuda_graph import LoopGraphCapture
    from vllm_rlt.worker.model_runner import LoopModelRunner

logger = init_logger("vllm_rlt.models.inkling2.model")


class LoopInklingModelState(DefaultModelState):
    """Prepare per-operation state while preserving MRv2 buffer ownership."""

    _packed_loop_cache: PackedInklingCache | None = None

    def register_loop_warmup(self, runner: LoopModelRunner) -> None:
        """Warm the BF16 Triton path only after local KV owners have been bound."""
        from vllm_rlt.models.inkling2.attention_adapter import supports_triton_attention

        config = self.vllm_config
        parallel = config.parallel_config
        text = self.model_config.hf_text_config
        if (
            not runner.loop_options.self_speculation
            and parallel.tensor_parallel_size == parallel.world_size
            and parallel.data_parallel_size == 1
            and not parallel.enable_expert_parallel
            and parallel.decode_context_parallel_size == 1
            and parallel.prefill_context_parallel_size == 1
            and not parallel.use_ubatching
            and not text.loop_share_cache
            and self.dtype == torch.bfloat16
            and config.kv_transfer_config is None
            and config.speculative_config is None
            and config.lora_config is None
            and supports_triton_attention(self.device)
        ):
            from vllm_rlt.models.inkling2.attention_warmup import register_attention_warmup

            register_attention_warmup(runner)

    def supports_tp_graph_padding(self, runner: LoopModelRunner) -> bool:
        from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvBackend
        from vllm.models.inkling2.nvidia.attention import Inkling2AttentionBackend

        # Each pass must own its KV. These builders mask padded slots and
        # provide the live attention and fixed short-conv views for replay.
        text = self.vllm_config.model_config.hf_text_config
        backends = {g.backend for groups in runner.attn_groups for g in groups}
        return not text.loop_share_cache and backends == {
            Inkling2AttentionBackend,
            InklingSconvBackend,
        }

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        self._packed_loop_cache = None

    def _splits_kv_storage_after_capture(self, runner: LoopModelRunner) -> bool:
        if runner.extensible_kv_cache is None:
            return False
        layout = self.vllm_config.cache_config.get_resolved_kv_cache_layout()
        # The extensible cache commits layer-local storage views after capture.
        # Packed CORE needs one storage spanning all passes of each loop layer.
        return layout.is_block_compact and not layout.is_block_outermost

    def create_loop_graph_capture(
        self, runner: LoopModelRunner, *, has_prefill_shapes: bool
    ) -> LoopGraphCapture:
        from vllm_rlt.models.inkling2.packed_core_graph import InklingGraphCapture

        prefill_pipeline = runner._prefill_pipeline
        packed_cache = None
        if (
            prefill_pipeline
            and has_prefill_shapes
            and runner.parallel_config.tensor_parallel_size == 1
            and self.vllm_config.kv_transfer_config is None
            and self.vllm_config.lora_config is None
            and runner.fast_prefill is None
            and runner._supports_input_layout(())
            and not self._splits_kv_storage_after_capture(runner)
        ):
            # Capture only needs the fixed SConv owners from this KV allocation.
            # Lazily bind the serving view after the model's decode setup.
            candidate = PackedInklingCache(self.model.model)
            if candidate.available:
                packed_cache = candidate
        return InklingGraphCapture(runner, self.model.model, prefill_pipeline, packed_cache)

    def can_pack_core(self) -> bool:
        cache = self._packed_loop_cache
        if cache is None:
            cache = self._packed_loop_cache = PackedInklingCache(self.model.model)
            if not cache.available:
                logger.warning("WCPB uses grouped CORE for this KV cache layout")
        return cache.available

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        step = loop_execution.get()
        if step is not None and step.release_uva_inputs is not None:
            step.release_uva_inputs()
            step.release_uva_inputs = None
        return model_inputs

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        step = loop_execution.get()
        if step is not None and step.compact_core and not step.packed_core:
            return self._prepare_compact_core(
                step, input_batch, block_tables, slot_mappings, attn_groups, kv_cache_config
            )

        def build(mode: CUDAGraphMode) -> dict[str, Any]:
            if getattr(self, "_bound_attn_groups", None) is not attn_groups:
                for groups in attn_groups:
                    for group in groups_with_metadata_builders(groups):
                        configure_metadata_builders(group)
                self._bound_attn_groups = attn_groups

            # MRv2 already shares query geometry across KV groups. Compute the
            # short-conv row map and relative-attention split once, keeping each
            # group's own KV slots and block table.
            cache_token = step_metadata_cache.set({} if ubatch_idx == 0 else None)
            try:
                metadata = super(LoopInklingModelState, self).prepare_attn(
                    input_batch,
                    mode,
                    block_tables,
                    slot_mappings,
                    attn_groups,
                    kv_cache_config,
                    for_capture,
                    ubatch_idx,
                    model_specific_attn_metadata,
                )
            finally:
                step_metadata_cache.reset(cache_token)
            if step is not None and step.packed_core:
                cache = self._packed_loop_cache
                assert cache is not None
                step.packed_core_metadata = cache.prepare(step.ordered_spans, metadata, input_batch)
            return metadata

        return prepare_cached_attn_metadata(
            step,
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups=attn_groups,
            kv_cache_config=kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
            build=build,
        )

    def _prepare_compact_core(
        self,
        step: LoopExecution,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
    ) -> dict[str, Any]:
        # MRv2's metadata builders can own persistent scratch tensors. Each
        # sub-batch needs its own slot because the layer loop interleaves them.
        groups_by_depth = getattr(self, "_compact_core_attn_groups", None)
        if groups_by_depth is None:
            layout = LoopLayout.from_model_config(self.model_config)
            model = cast("Inkling2LoopModel", self.model.model)
            groups_by_depth = []
            for depth in range(layout.num_loops):
                layer_names = set()
                for index in model.loop_core:
                    layer = cast("Inkling2LoopDecoderLayer", model.layers[index])
                    layer_names.add(layer.attn._pass_cache(depth)[0])
                    layer_names.add(layer.conv_states[depth].prefix)
                groups = []
                for kv_group, original in zip(
                    kv_cache_config.kv_cache_groups, attn_groups, strict=True
                ):
                    copies = []
                    for group in original:
                        names = [name for name in group.layer_names if name in layer_names]
                        if not names or not group.metadata_builders:
                            continue
                        copied = replace(group, layer_names=names)
                        copied.create_metadata_builders(
                            self.vllm_config,
                            self.device,
                            kernel_block_size=group.kernel_block_size,
                            num_metadata_builders=2,
                            kv_cache_group=kv_group,
                        )
                        configure_metadata_builders(copied)
                        copies.append(copied)
                    groups.append(copies)
                groups_by_depth.append(groups)
            self._compact_core_attn_groups = groups_by_depth

        req_start = token_start = 0
        core_groups = []
        for (depth, terminal), variant_spans in groupby(
            step.ordered_spans, attrgetter("depth", "last_core")
        ):
            spans = tuple(variant_spans)
            req_end = req_start + len(spans)
            token_end = token_start + sum(span.token_count for span in spans)
            requests = slice(req_start, req_end)
            tokens = slice(token_start, token_end)
            batch = _slice_input_batch(
                input_batch,
                UBatchSlice(requests, tokens),
                input_batch.query_start_loc.new_empty(len(spans) + 1),
                input_batch.seq_lens.new_empty(len(spans)),
            )
            batch.max_query_len = max(span.token_count for span in spans)
            metadata = super().prepare_attn(
                batch,
                CUDAGraphMode.NONE,
                tuple(table[requests] for table in block_tables),
                slot_mappings[:, tokens],
                groups_by_depth[depth],
                kv_cache_config,
                ubatch_idx=int(terminal),
            )
            core_groups.append(CompactCoreGroup(depth, terminal, spans, tokens, metadata))
            req_start, token_start = req_end, token_end
        step.core_groups = tuple(core_groups)
        # Only the per-group metadata is consumed by this CORE execution.
        return {}
