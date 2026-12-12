"""ARLoop MRv2 model state, packed loop state, and FULL-decode CUDA Graph capture."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from vllm_rlt.worker.cuda_graph import LoopGraphCapture
from vllm_rlt.worker.loop_execution import LoopStateStore, loop_execution

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_rlt.core.loop_types import LoopSpan
    from vllm_rlt.worker.model_runner import LoopModelRunner


@dataclass(slots=True)
class _ARLoopState:
    slots: torch.Tensor  # [token_count, W, D]
    ve: torch.Tensor  # [token_count, kv_dim]


@dataclass(slots=True)
class _ARLoopBatchState:
    """Packed batch state kept across depths while a PreparedBatch stays live."""

    slots: torch.Tensor  # [padded_tokens, W, D]
    ve: torch.Tensor  # [padded_tokens, kv_dim]
    spans: tuple[LoopSpan, ...]
    states_by_request: LoopStateStore

    def unpack(self) -> None:
        offset = 0
        for span in self.spans:
            end = offset + span.token_count
            self.states_by_request.setdefault(span.request_id, {})[span.token_start] = _ARLoopState(
                self.slots[offset:end].clone(),
                self.ve[offset:end].clone(),
            )
            offset = end


class _ARLoopGraphCapture(LoopGraphCapture):
    """Supply FULL-decode loop graph capture capabilities for ARLoop."""

    supports_piecewise = False


class LoopARLoopModelState(DefaultModelState):
    """Enable FULL-decode loop CUDA Graphs and PreparedBatch metadata reuse."""

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        clear_scratch = getattr(self.model, "clear_scratch_buffers", None)
        if callable(clear_scratch):
            clear_scratch()

    def create_loop_graph_capture(
        self, runner: LoopModelRunner, *, has_prefill_shapes: bool
    ) -> LoopGraphCapture:
        return _ARLoopGraphCapture()

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        step = loop_execution.get()
        if step is not None and step.cudagraph_mode_override is not None:
            # The outer MRv2 forward still uses its original eager descriptor.
            cudagraph_mode = step.cudagraph_mode_override
        prepared = step.prepared_batch if step is not None else None
        if prepared is None:
            return super().prepare_attn(input_batch, cudagraph_mode, *args, **kwargs)
        if prepared.attn_metadata is None:
            prepared.attn_metadata = super().prepare_attn(
                input_batch, cudagraph_mode, *args, **kwargs
            )
        return prepared.attn_metadata
