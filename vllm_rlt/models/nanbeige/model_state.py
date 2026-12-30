"""Nanbeige loop state and default model-state CUDA Graph capture."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from vllm_rlt.worker.cuda_graph import LoopGraphCapture
from vllm_rlt.worker.loop_execution import CachedAttnMetadataMixin, LoopStateStore

if TYPE_CHECKING:
    from vllm_rlt.core.loop_types import LoopSpan
    from vllm_rlt.worker.model_runner import LoopModelRunner


@dataclass(slots=True)
class _NanbeigeState:
    hidden_states: torch.Tensor


def store_nanbeige_states(
    states_by_request: LoopStateStore,
    spans: tuple[LoopSpan, ...],
    hidden_states: torch.Tensor,
    *,
    clone: bool,
) -> None:
    """Store nonterminal rows for the next Core pass of each span."""
    single_exact = not clone and len(spans) == 1 and hidden_states.shape[0] == spans[0].token_count
    offset = 0
    for span in spans:
        end = offset + span.token_count
        if not span.last_core:
            part = hidden_states if single_exact else hidden_states[offset:end].clone()
            states_by_request.setdefault(span.request_id, {})[span.token_start] = _NanbeigeState(
                part
            )
        offset = end


class LoopNanbeigeModelState(CachedAttnMetadataMixin, DefaultModelState):
    """Reuse loop attention metadata and expose the default loop graph capture."""

    def create_loop_graph_capture(
        self, runner: LoopModelRunner, *, has_prefill_shapes: bool
    ) -> LoopGraphCapture:
        return LoopGraphCapture()
