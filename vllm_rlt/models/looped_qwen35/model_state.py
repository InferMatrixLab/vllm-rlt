"""MRv2 model state and CUDA Graph capture hooks for Looped Qwen3.8-27B (v3.1)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from vllm_rlt.worker.cuda_graph import LoopGraphCapture
from vllm_rlt.worker.loop_execution import CachedAttnMetadataMixin, EarlyUvaReleaseMixin

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

    from vllm_rlt.worker.model_runner import LoopModelRunner


class LoopQwen3_5ModelState(EarlyUvaReleaseMixin, CachedAttnMetadataMixin, MambaHybridModelState):
    """Mamba-hybrid model state with FULL decode graph hooks, UVA release, and metadata reuse."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        # LoopQwen3_5ForCausalLM is text-only; 1D positions hit MRotaryEmbedding's
        # fast text RoPE path and match LoopCudaGraphManager's persistent buffer view.
        self.rope_state = None
        self.positions_depend_on_encoder = False

    def create_loop_graph_capture(
        self, runner: LoopModelRunner, *, has_prefill_shapes: bool
    ) -> LoopGraphCapture:
        return LoopGraphCapture()
