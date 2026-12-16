"""MRv2 state and per-depth hybrid attention metadata for SenseNova."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from vllm_rlt.models.sensenova.graph import SenseNovaGraphCapture
from vllm_rlt.worker.loop_execution import loop_execution, prepare_cached_attn_metadata

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
    from vllm.v1.worker.gpu.states import RequestState
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_rlt.models.sensenova.model import LoopSenseNovaForConditionalGeneration
    from vllm_rlt.worker.model_runner import LoopModelRunner


class SenseNovaModelState(MambaHybridModelState):
    model: LoopSenseNovaForConditionalGeneration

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
