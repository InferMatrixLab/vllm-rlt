"""MRv2 model state for GLM-5.4 loop-stage execution."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.models.glm_loop.graph import GlmLoopGraphCapture
from vllm_rlt.worker.cuda_graph import LoopGraphCapture
from vllm_rlt.worker.loop_execution import (
    CachedAttnMetadataMixin,
    EarlyUvaReleaseMixin,
    loop_execution,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
    from vllm.v1.worker.gpu.states import RequestState

    from vllm_rlt.worker.model_runner import LoopModelRunner


class LoopGlmModelState(EarlyUvaReleaseMixin, CachedAttnMetadataMixin, DefaultModelState):
    """Prepare GLM-5.4 MRv2 inputs, stage CUDA Graphs, and cached attention metadata."""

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

    def supports_graph_padding(self, runner: LoopModelRunner) -> bool:
        from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseBackend
        from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend

        if self.supports_mm_inputs:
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
            if scheduled_encoder_inputs:
                raise RuntimeError(
                    f"GLM-5.4 {step.op.value} stage must not receive scheduled_encoder_inputs"
                )
            # Non-PRELUDE stages consume saved hidden states, not token embeddings.
            return self.dummy_inputs_embeds(input_batch.num_tokens_after_padding)
        return super().prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)
