"""ARLoop MRv2 model state, packed loop state, and FULL-decode CUDA Graph capture."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from vllm_rlt.worker.cuda_graph import LoopGraphCapture
from vllm_rlt.worker.loop_execution import CachedAttnMetadataMixin, LoopStateStore

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.block_table import BlockTables

    from vllm_rlt.core.loop_types import LoopSpan
    from vllm_rlt.worker.model_runner import LoopModelRunner


@dataclass(slots=True)
class _ARLoopState:
    slots: torch.Tensor  # [token_count, W, D]
    ve: torch.Tensor  # [token_count, kv_dim]


def store_arloop_states(
    states_by_request: LoopStateStore,
    spans: tuple[LoopSpan, ...],
    slots: torch.Tensor,
    ve: torch.Tensor,
    *,
    clone: bool,
    terminal_depth: int | None = None,
) -> None:
    """Store nonterminal rows, cloning reusable graph or multi-span views."""
    single_exact = not clone and len(spans) == 1 and slots.shape[0] == spans[0].token_count
    offset = 0
    for span in spans:
        end = offset + span.token_count
        if span.depth == terminal_depth:
            offset = end
            continue
        part_slots = slots if single_exact else slots[offset:end].clone()
        part_ve = ve if single_exact else ve[offset:end].clone()
        states_by_request.setdefault(span.request_id, {})[span.token_start] = _ARLoopState(
            part_slots, part_ve
        )
        offset = end


@dataclass(slots=True)
class _ARLoopBatchState:
    """Packed batch state kept across depths while a PreparedBatch stays live."""

    slots: torch.Tensor  # [padded_tokens, W, D]
    ve: torch.Tensor  # [padded_tokens, kv_dim]
    spans: tuple[LoopSpan, ...]
    states_by_request: LoopStateStore
    from_graph: bool = True

    def unpack(self) -> None:
        store_arloop_states(
            self.states_by_request,
            self.spans,
            self.slots,
            self.ve,
            clone=self.from_graph,
        )


class _ARLoopGraphCapture(LoopGraphCapture):
    """Supply FULL-decode loop graph capture capabilities for ARLoop.

    ARLoop does not decorate its recurrent model with ``@support_torch_compile``,
    so vLLM's FX graph splitting around ``unified_attention_with_output`` is not
    available for ``PIECEWISE`` breakable graphs; fixed-shape decode steps use
    ``FULL`` capture via ``CUDAGraphWrapper`` instead.
    """

    supports_piecewise = False


class LoopARLoopModelState(CachedAttnMetadataMixin, DefaultModelState):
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
