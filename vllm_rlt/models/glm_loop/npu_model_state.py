"""MRv2 metadata and embedding callbacks for staged Ascend GLM execution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from vllm_ascend.worker.v2.model_states.default import AscendModelState

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.worker.loop_execution import loop_execution
from vllm_rlt.worker.npu_graph import AscendStagePlan, LoopAscendModelStateMixin

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.states import RequestState
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch


class LoopGlmAscendModelState(LoopAscendModelStateMixin, AscendModelState):
    """Leave MRoPE and both attention banks under the native runner's ownership."""

    def supports_graph_padding(self, runner: Any) -> bool:
        # SFA consumes persistent device tensors. Unlike Ouro's FIA backend,
        # it has no per-launch host length task to rebind.
        from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
        from vllm_ascend.attention.sfa_v1 import AscendSFABackend

        backends = {g.backend for groups in runner.attn_groups for g in groups}
        return (
            not runner.model_config.enable_sleep_mode
            and runner.pcp_manager is None
            and runner.dcp_size == 1
            and runner.ubatch_runner is None
            and bool(backends)
            and all(issubclass(b, (AscendSFABackend, AscendSFAIndexerBackend)) for b in backends)
        )

    def create_loop_graph_capture(
        self, runner: Any, *, has_prefill_shapes: bool
    ) -> AscendStagePlan:
        if has_prefill_shapes or not self.supports_graph_padding(runner):
            raise ValueError(
                "GLM Ascend stage graphs require decode-only SFA attention with sleep mode disabled"
            )
        outer = runner.get_model()
        return getattr(outer, "language_model", outer).model.decode_graph_plan()

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: AscendInputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        step = loop_execution.get()
        if step is not None and step.op is not LoopOp.PRELUDE:
            return self.dummy_inputs_embeds(input_batch.num_tokens_after_padding)
        return super().prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)
