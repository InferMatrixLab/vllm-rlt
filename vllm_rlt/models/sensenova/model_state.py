"""MRv2 state and per-depth hybrid attention metadata for SenseNova."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from itertools import groupby
from operator import attrgetter
from typing import TYPE_CHECKING, Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.ubatch_utils import UBatchSlice, _slice_input_batch

from vllm_rlt.core.loop_types import LoopSpan
from vllm_rlt.models.sensenova.cache import SenseNovaPackedCache
from vllm_rlt.models.sensenova.graph import SenseNovaGraphCapture
from vllm_rlt.worker.loop_execution import loop_execution, prepare_cached_attn_metadata

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
    from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
    from vllm.v1.worker.gpu.states import RequestState
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_rlt.models.sensenova.model import LoopSenseNovaForConditionalGeneration
    from vllm_rlt.worker.model_runner import LoopModelRunner


logger = init_logger(__name__)


def core_batch_slices(
    spans: tuple[LoopSpan, ...],
) -> Iterator[tuple[int, slice, slice, tuple[LoopSpan, ...]]]:
    """Return each depth's contiguous request and token ranges."""
    request_start = token_start = 0
    previous_depth = -1
    for depth, values in groupby(spans, attrgetter("depth")):
        if depth <= previous_depth:
            raise ValueError("Mixed SenseNova Core rows must be ordered by depth")
        previous_depth = depth
        group = tuple(values)
        request_end = request_start + len(group)
        token_end = token_start + sum(span.token_count for span in group)
        yield depth, slice(request_start, request_end), slice(token_start, token_end), group
        request_start, token_start = request_end, token_end


class SenseNovaModelState(MambaHybridModelState):
    model: LoopSenseNovaForConditionalGeneration

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: LoopSenseNovaForConditionalGeneration,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self._core_attn_groups: list[list[list[AttentionGroup]]] | None = None

        self._packed_cache: SenseNovaPackedCache | None = None
        self._packed_cache_checked = not self.model.packed_core

    def can_pack_core(self) -> bool:
        return self._packed_cache is not None

    def _bind_packed_cache(self, attn_groups, kv_cache_config):
        self._packed_cache_checked = True
        # Bind only after warmup, when MRv2 has installed its serving KV layout.
        modules = self.vllm_config.compilation_config.static_forward_context
        model = self.model
        names = [
            [
                getattr(model.model.layers[i], "cache_name")
                for i in range(first, model.coda_start, model.core_size)
            ]
            for first in range(model.core_start, model.core_start + model.core_size)
        ]
        owners = [tuple((name, modules[name]) for name in layer) for layer in names]
        try:
            self._packed_cache = SenseNovaPackedCache(owners, attn_groups, kv_cache_config)
        except ValueError as exc:
            logger.warning("SenseNova packed Core unavailable: %s", exc)
        else:
            logger.info("SenseNova packed Core enabled for %d layers", len(owners))

    def create_loop_graph_capture(
        self, runner: LoopModelRunner, *, has_prefill_shapes: bool
    ) -> SenseNovaGraphCapture:
        return SenseNovaGraphCapture(runner.attn_groups)

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        inputs = super().prepare_inputs(input_batch, req_states)
        step = loop_execution.get()
        if step is not None and step.release_uva_inputs is not None:
            step.release_uva_inputs()
            step.release_uva_inputs = None
        return inputs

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
        if (
            step is not None
            and not for_capture
            and not self._packed_cache_checked
            and not step.compact_core
        ):
            self._bind_packed_cache(attn_groups, kv_cache_config)
        if step is None or not step.compact_core:
            return prepare_cached_attn_metadata(
                step,
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                for_capture=for_capture,
                ubatch_idx=ubatch_idx,
                model_specific_attn_metadata=model_specific_attn_metadata,
                build=lambda mode: super(SenseNovaModelState, self).prepare_attn(
                    input_batch,
                    mode,
                    block_tables,
                    slot_mappings,
                    attn_groups,
                    kv_cache_config,
                    for_capture=for_capture,
                    ubatch_idx=ubatch_idx,
                    model_specific_attn_metadata=model_specific_attn_metadata,
                ),
            )
        if step.prepared_batch is not None:
            step.prepared_batch.attn_metadata = None
            step.prepared_batch.graph_cache = None
        if step.packed_core:
            cache = self._packed_cache
            assert cache is not None
            tables, slots = cache.route(
                step.ordered_spans, input_batch, block_tables, slot_mappings
            )
            step.packed_core_metadata = (cache.layers,)
            return super().prepare_attn(
                input_batch, CUDAGraphMode.NONE, tables, slots, cache.groups, kv_cache_config
            )
        return self._prepare_mixed_core(
            step, input_batch, block_tables, slot_mappings, attn_groups, kv_cache_config
        )

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        self._core_attn_groups = None
        self._packed_cache = None
        self._packed_cache_checked = not self.model.packed_core

    def _prepare_mixed_core(
        self,
        step,
        input_batch,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
    ):
        if self._core_attn_groups is None:
            self._core_attn_groups = []
            for layer_names in self.model.core_cache_names:
                groups = []
                for original, cache in zip(
                    attn_groups, kv_cache_config.kv_cache_groups, strict=True
                ):
                    selected = []
                    for group in original:
                        names = [name for name in group.layer_names if name in layer_names]
                        if names:
                            copied = replace(group, layer_names=names)
                            copied.create_metadata_builders(
                                self.vllm_config,
                                self.device,
                                group.kernel_block_size,
                                kv_cache_group=cache,
                            )
                            selected.append(copied)
                    groups.append(selected)
                self._core_attn_groups.append(groups)

        metadata = {}
        for depth, requests, tokens, spans in core_batch_slices(step.ordered_spans):
            batch = _slice_input_batch(
                input_batch,
                UBatchSlice(requests, tokens),
                input_batch.query_start_loc.new_empty(len(spans) + 1),
                input_batch.seq_lens.new_empty(len(spans)),
            )
            batch.max_query_len = max(span.token_count for span in spans)
            metadata.update(
                super().prepare_attn(
                    batch,
                    CUDAGraphMode.NONE,
                    tuple(table[requests] for table in block_tables),
                    slot_mappings[:, tokens],
                    self._core_attn_groups[depth],
                    kv_cache_config,
                )
            )
        return metadata
