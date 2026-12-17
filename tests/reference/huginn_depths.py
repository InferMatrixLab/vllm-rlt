# SPDX-License-Identifier: Apache-2.0
"""Independent dense Huginn oracle for depth-specific adapter tests.

This module intentionally imports no Huginn model implementation.  It consumes
the canonical Raven checkpoint tensor names and returns states/logits at the
requested recurrent depths.  The interface is suitable for comparing a vLLM
adapter without making the adapter the source of truth.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
from torch.nn import functional as F


def _linear(value: torch.Tensor, weights: Mapping[str, torch.Tensor], name: str) -> torch.Tensor:
    return F.linear(value, weights[f"{name}.weight"])


def _norm(
    value: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    name: str,
    eps: float,
) -> torch.Tensor:
    value32 = value.float()
    value32 = value32 * torch.rsqrt(value32.square().mean(-1, keepdim=True) + eps)
    return value32.to(value.dtype) * weights[f"{name}.weight"]


def adjacent_rope(
    value: torch.Tensor,
    positions: torch.Tensor,
    *,
    rope_base: float,
) -> torch.Tensor:
    """Apply Huginn/GPT-J adjacent-pair RoPE to ``[N, H, D]`` values."""
    if value.ndim != 3 or value.shape[-1] % 2:
        raise ValueError("value must have shape [N, heads, even_head_dim]")
    positions = positions.to(device=value.device)
    head_dim = value.shape[-1]
    # Exactly Raven precompute_freqs_cis: FP32, computed on CPU, then moved. The
    # equivalent ``rope_base ** (-i / d)`` differs by one ulp in several entries.
    exponent = torch.arange(0, head_dim, 2, dtype=torch.float32, device="cpu") / head_dim
    inverse = (1.0 / (rope_base**exponent)).to(value.device)
    angles = positions.to(torch.float32)[:, None] * inverse[None, :]
    pairs = value.float().reshape(value.shape[0], value.shape[1], -1, 2)
    real = pairs[..., 0] * angles.cos()[:, None, :] - pairs[..., 1] * angles.sin()[:, None, :]
    imag = pairs[..., 1] * angles.cos()[:, None, :] + pairs[..., 0] * angles.sin()[:, None, :]
    return torch.stack((real, imag), dim=-1).flatten(-2).to(value.dtype)


def _block(
    hidden: torch.Tensor,
    positions: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    name: str,
    *,
    n_heads: int,
    head_dim: int,
    norm_eps: float,
    rope_base: float,
) -> torch.Tensor:
    length = hidden.shape[0]
    normalized = _norm(hidden, weights, f"{name}.norm_1", norm_eps)
    q, k, v = _linear(normalized, weights, f"{name}.attn.Wqkv").chunk(3, dim=-1)
    q = q.reshape(length, n_heads, head_dim)
    k = k.reshape(length, n_heads, head_dim)
    v = v.reshape(length, n_heads, head_dim)
    qk_bias = weights[f"{name}.attn.qk_bias"]
    q, k = (
        adjacent_rope(q + qk_bias[0], positions, rope_base=rope_base),
        adjacent_rope(k + qk_bias[1], positions, rope_base=rope_base),
    )
    scores = torch.einsum("nhd,mhd->hnm", q, k) / math.sqrt(head_dim)
    future = torch.ones(length, length, device=hidden.device, dtype=torch.bool).triu(1)
    scores = scores.masked_fill(future, -torch.inf)
    probabilities = scores.float().softmax(-1).to(v.dtype)
    attended = torch.einsum("hnm,mhd->nhd", probabilities, v)
    attention = _linear(attended.reshape(length, -1), weights, f"{name}.attn.proj")
    hidden = _norm(attention + hidden, weights, f"{name}.norm_2", norm_eps)
    gate, up = _linear(
        _norm(hidden, weights, f"{name}.norm_3", norm_eps), weights, f"{name}.mlp.fc"
    ).chunk(2, dim=-1)
    update = _linear(F.silu(gate) * up, weights, f"{name}.mlp.proj")
    return _norm(update + hidden, weights, f"{name}.norm_4", norm_eps)


@torch.inference_mode()
def dense_huginn_depths(
    tokens: torch.Tensor,
    initial_state: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    *,
    n_embd: int,
    n_heads: int,
    n_layers_in_prelude: int,
    n_layers_in_recurrent_block: int,
    n_layers_in_coda: int,
    intermediate_size: int,
    mean_recurrence: int = 32,
    norm_eps: float = 1e-6,
    rope_base: float = 50_000.0,
    depths: Sequence[int] = (1, 4, 32),
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Return ``depth -> (recurrent_state, final_logits)`` for selected depths.

    ``initial_state`` is deliberately separate from the embedding-derived
    injection.  Depth values are one-based pass counts, so ``1`` means one
    complete shared-core pass and ``32`` means the full B1 path.
    """
    del intermediate_size  # Encoded by the checkpoint tensor shapes.
    if tokens.ndim != 1 or initial_state.shape != (tokens.numel(), n_embd):
        raise ValueError("tokens must be [N] and initial_state must be [N, n_embd]")
    requested = tuple(dict.fromkeys(int(depth) for depth in depths))
    if not requested or min(requested) < 1 or max(requested) > mean_recurrence:
        raise ValueError("requested depths must be between 1 and mean_recurrence")
    head_dim = n_embd // n_heads
    if n_embd % n_heads or head_dim % 2:
        raise ValueError("n_embd must produce an even head dimension")

    # Do not alias the independent latent to the injection or to a mutable
    # caller buffer.  This is a correctness invariant, not an optimization.
    state = initial_state.clone()
    injection = weights["transformer.wte.weight"].index_select(0, tokens) * math.sqrt(n_embd)
    for index in range(n_layers_in_prelude):
        injection = _block(
            injection,
            torch.arange(tokens.numel(), device=tokens.device),
            weights,
            f"transformer.prelude.{index}",
            n_heads=n_heads,
            head_dim=head_dim,
            norm_eps=norm_eps,
            rope_base=rope_base,
        )

    outputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    positions = torch.arange(tokens.numel(), device=tokens.device)
    for pass_number in range(1, mean_recurrence + 1):
        state = _linear(torch.cat((state, injection), dim=-1), weights, "transformer.adapter")
        for index in range(n_layers_in_recurrent_block):
            state = _block(
                state,
                positions,
                weights,
                f"transformer.core_block.{index}",
                n_heads=n_heads,
                head_dim=head_dim,
                norm_eps=norm_eps,
                rope_base=rope_base,
            )
        if pass_number in requested:
            coda_state = _norm(state, weights, "transformer.ln_f", norm_eps)
            for index in range(n_layers_in_coda):
                coda_state = _block(
                    coda_state,
                    positions,
                    weights,
                    f"transformer.coda.{index}",
                    n_heads=n_heads,
                    head_dim=head_dim,
                    norm_eps=norm_eps,
                    rope_base=rope_base,
                )
            logits = _linear(
                _norm(coda_state, weights, "transformer.ln_f", norm_eps),
                weights,
                "lm_head",
            )
            outputs[pass_number] = (state.clone(), logits)
    return outputs


__all__ = ["adjacent_rope", "dense_huginn_depths"]
