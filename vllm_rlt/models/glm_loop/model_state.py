"""MRv2 model state for GLM-5.4 loop-stage execution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.models.glm_loop.graph import GlmLoopGraphCapture
from vllm_rlt.worker.cuda_graph import LoopGraphCapture
from vllm_rlt.worker.loop_execution import loop_execution, prepare_cached_attn_metadata

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
    from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
    from vllm.v1.worker.gpu.states import RequestState
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_rlt.worker.model_runner import LoopModelRunner


class LoopGlmModelState(DefaultModelState):
    """Prepare GLM-5.4 MRv2 inputs, stage CUDA Graphs, and cached attention metadata."""

    supports_tp_ep_graph_padding: bool = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        if not self.supports_mm_inputs:
            # When multimodal inputs are disabled (e.g. --limit-mm-per-prompt
            # '{"image":0,"video":0}'), all 3 MRoPE axes equal the 1D token
            # position; 1D positions hit GlmLoopAttention's direct RoPE path and
            # match LoopCudaGraphManager._warm_shape's 1D positions view.
            self.rope_state = None
            self.positions_depend_on_encoder = False

    def supports_tp_graph_padding(self, runner: LoopModelRunner) -> bool:
        from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseBackend
        from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend

        if self.supports_mm_inputs:
            return False
        parallel = runner.parallel_config
        if parallel.data_parallel_size != 1 or parallel.world_size != parallel.tensor_parallel_size:
            return False
        backends = {g.backend for groups in runner.attn_groups for g in groups}
        return bool(backends) and backends <= {
            FlashMLASparseBackend,
            DeepseekV32IndexerBackend,
        }

    def supports_dp_graph_padding(self, runner: LoopModelRunner) -> bool:
        from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseBackend
        from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend

        if self.supports_mm_inputs:
            return False
        parallel = runner.parallel_config
        if (
            parallel.data_parallel_size <= 1
            or parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
        ):
            return False
        backends = {g.backend for groups in runner.attn_groups for g in groups}
        return bool(backends) and backends <= {
            FlashMLASparseBackend,
            DeepseekV32IndexerBackend,
        }

    def create_loop_graph_capture(
        self, runner: LoopModelRunner, *, has_prefill_shapes: bool
    ) -> LoopGraphCapture:
        del has_prefill_shapes
        return GlmLoopGraphCapture(runner, disabled=self.supports_mm_inputs)

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        step = loop_execution.get()
        if step is not None and step.op is not LoopOp.PRELUDE:
            # Non-PRELUDE stages consume saved hidden states, not token embeddings.
            return self.dummy_inputs_embeds(input_batch.num_tokens_after_padding)
        return super().prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        step = loop_execution.get()
        if step is not None:
            if (
                self.vllm_config.parallel_config.data_parallel_size > 1
                and step.cudagraph_mode_override is CUDAGraphMode.FULL
            ):
                step.dp_full_extra_inputs = model_inputs
            if step.release_uva_inputs is not None:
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
        if step is not None and step.is_dp_dummy:
            step.cudagraph_mode_override = cudagraph_mode
            step.is_uniform_decode = cudagraph_mode is CUDAGraphMode.FULL
            if cudagraph_mode is not CUDAGraphMode.NONE:
                step.num_tokens_after_padding = input_batch.num_tokens_after_padding
        metadata = prepare_cached_attn_metadata(
            step,
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
            build=lambda mode: super(LoopGlmModelState, self).prepare_attn(
                input_batch,
                mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                for_capture,
                ubatch_idx,
                model_specific_attn_metadata,
            ),
        )
        if (
            step is not None
            and self.vllm_config.parallel_config.data_parallel_size > 1
            and (
                step.cudagraph_mode_override is CUDAGraphMode.FULL
                or cudagraph_mode is CUDAGraphMode.FULL
            )
        ):
            step.dp_full_attn = (input_batch, metadata, slot_mappings)
        return metadata
