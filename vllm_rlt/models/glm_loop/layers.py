"""Stage-boundary helpers shared by GLM-5.4 execution in vLLM-RLT."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch
import torch.nn as nn


def reset_glm_loop_normed_state() -> None:
    """Clear upstream GLM-5.4's module-global `_normed[0]` handoff across stage boundaries."""
    from vllm.models.glm_loop.nvidia import model as glm_nvidia_model

    glm_nvidia_model._normed[0] = None


def materialize_residual_stream(
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    mlp_reduced: bool,
) -> torch.Tensor:
    """Materialize the full TP-reduced residual stream `x = all_reduce(h) + r` at a boundary.

    Matches upstream `GlmLoopModel._leave_region` so non-reduced MoE/MLP partial
    outputs are reduced exactly once and already-reduced outputs are never
    double-reduced.
    """
    if residual is None:
        return hidden_states
    if not mlp_reduced:
        from vllm.distributed import tensor_model_parallel_all_reduce

        hidden_states = tensor_model_parallel_all_reduce(hidden_states)
    return hidden_states + residual


def commit_cycle_stream(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Blend a completed loop cycle into the residual stream: `x + beta * (z - x)`."""
    return cycle_input + beta * (cycle_output - cycle_input)


def run_stage_slots(
    layers: Sequence[nn.Module],
    start_slot: int,
    end_slot: int,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    attn_in: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
    """Execute effective slots `[start_slot, end_slot)` with upstream residual conventions."""
    residual: torch.Tensor | None = None
    mlp_reduced = False
    for slot in range(start_slot, end_slot):
        layer = layers[slot]
        hidden_states, residual = layer(positions, hidden_states, residual, attn_in)
        mlp_reduced = bool(getattr(layer, "mlp_output_reduced", False))
        attn_in = None
    return hidden_states, residual, mlp_reduced


def apply_final_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    mlp_reduced: bool,
    norm: nn.Module,
) -> torch.Tensor:
    """Apply the final RMSNorm matching upstream `GlmLoopModel.forward`."""
    if residual is None:
        return cast(torch.Tensor, norm(hidden_states))
    if mlp_reduced:
        out = cast(Any, norm)(hidden_states, residual)
        return cast(torch.Tensor, out[0] if isinstance(out, tuple) else out)
    from vllm.models.glm_loop.nvidia.specialized_decode.boundary import final_norm

    return cast(torch.Tensor, final_norm(hidden_states, residual, norm))
