"""MRv2 model state and CUDA Graph capture hooks for Looped Qwen3.8-27B (v3.1)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from vllm_rlt.worker.cuda_graph import (
    GraphMetadata,
    LoopGraphCapture,
    _FullGraphMetadata,
)
from vllm_rlt.worker.loop_execution import loop_execution

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
    from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
    from vllm.v1.worker.gpu.states import RequestState
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_rlt.worker.model_runner import LoopModelRunner


class _Qwen35GraphCapture(LoopGraphCapture):
    """LoopGraphCapture provider for Looped Qwen3.8-27B hybrid decode CUDA Graphs."""

    def piecewise_metadata(
        self,
        metadata: dict[str, Any],
        max_reqs: int,
        persistent_storage: set[int],
    ) -> GraphMetadata:
        return _FullGraphMetadata(metadata, persistent_storage)


class LoopQwen3_5ModelState(MambaHybridModelState):
    """Mamba-hybrid model state with RLT graph capture, early UVA release, and metadata reuse."""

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
        return _Qwen35GraphCapture()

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
        prepared = step.prepared_batch if step is not None else None
        if step is not None and step.cudagraph_mode_override is not None:
            cudagraph_mode = step.cudagraph_mode_override
        eligible = (
            prepared is not None
            and prepared.input_batch is input_batch
            and prepared.descriptor.cg_mode is cudagraph_mode
            and prepared.attn_inputs is not None
            and prepared.attn_inputs[0] is block_tables
            and prepared.attn_inputs[1] is slot_mappings
            and not for_capture
            and not ubatch_idx
            and model_specific_attn_metadata is None
        )
        if eligible and prepared.attn_metadata is not None:  # type: ignore[union-attr]
            return prepared.attn_metadata  # type: ignore[union-attr]
        if prepared is not None:
            prepared.attn_metadata = None
            prepared.graph_cache = None

        metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture,
            ubatch_idx,
            model_specific_attn_metadata,
        )
        if eligible:
            prepared.attn_metadata = metadata  # type: ignore[union-attr]
        return metadata
