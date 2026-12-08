"""Dense functional ARLoop oracle, independent of paged KV and vLLM layers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch.nn import functional as F


@torch.inference_mode()
def dense_arloop_reference(
    config: Any,
    weights: Mapping[str, torch.Tensor],
    tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Follow HF modeling_arloop.py directly using raw HF weight tensors.

    Returns:
        ``(final_hidden, logits)`` where ``final_hidden`` is post-``ln_f`` and
        ``logits`` is projected with tied ``transformer.wte.weight`` (+ optional
        ``logit_softcap``).
    """
    length = len(tokens)
    positions = torch.arange(length, device=tokens.device, dtype=torch.float32)
    inv_freq = 1.0 / (
        config.rope_theta
        ** (
            torch.arange(0, config.head_dim, 2, device=tokens.device, dtype=torch.float32)
            / config.head_dim
        )
    )
    angles = (positions.unsqueeze(-1) / config.rope_condense_ratio) * inv_freq
    cos, sin = angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)
    future = torch.ones(length, length, device=tokens.device, dtype=torch.bool).triu(1)

    def rms_norm(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        value32 = value.float()
        normed = value32 * torch.rsqrt(
            value32.square().mean(dim=-1, keepdim=True) + config.rms_norm_eps
        )
        return normed.to(value.dtype) * weight

    def rotate(value: torch.Tensor) -> torch.Tensor:
        pairs = value.float().unflatten(-1, (-1, 2))
        real = pairs[..., 0] * cos - pairs[..., 1] * sin
        imag = pairs[..., 1] * cos + pairs[..., 0] * sin
        return torch.stack((real, imag), dim=-1).flatten(-2).to(value.dtype)

    def route(
        query: torch.Tensor,
        norm_weight: torch.Tensor,
        blocks: list[torch.Tensor],
        partial: torch.Tensor,
        output_norm_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        values = blocks + [partial]
        if len(values) > config.sw_blocks + 1:
            values = [values[0], *values[-config.sw_blocks :]]
        stacked = torch.stack(values, dim=-2).float()
        scores = (stacked * (query.float() * norm_weight.float())).sum(dim=-1)
        scores = scores * torch.rsqrt(stacked.square().mean(dim=-1) + config.rms_norm_eps)
        alpha = scores.softmax(dim=-1)
        mixed = torch.zeros_like(partial, dtype=torch.float32)
        for i, value in enumerate(values):
            mixed = mixed + alpha[..., i, None] * value.float()
        if output_norm_weight is not None:
            mixed = mixed * torch.rsqrt(
                mixed.square().mean(dim=-1, keepdim=True) + config.rms_norm_eps
            )
            mixed = mixed * output_norm_weight.float()
        return mixed.to(partial.dtype)

    embedded = weights["transformer.wte.weight"][tokens]
    if config.embedding_scale != 1.0:
        embedded = embedded * config.embedding_scale
    ve = weights["shared_value_embedding.weight"][tokens]
    blocks = [embedded]
    partial: torch.Tensor | None = embedded
    layers_per_block = config.attnres_block_size // 2
    n_rep = config.num_attention_heads // config.num_key_value_heads

    for loop_idx in range(config.loop_count):
        for layer_idx in range(config.physical_layers):
            effective = loop_idx * config.physical_layers + layer_idx
            prefix = f"transformer.h.{layer_idx}"
            assert partial is not None
            h = route(
                weights["attnres_queries"][2 * effective],
                weights[f"attnres_norms.{2 * effective}.weight"],
                blocks,
                partial,
                weights[f"{prefix}.attn_norm.weight"],
            )
            if effective > 0 and effective % layers_per_block == 0:
                blocks.append(partial)
                partial = None

            q = F.linear(h, weights[f"{prefix}.attn.c_q.weight"]).view(
                length, config.num_attention_heads, config.head_dim
            )
            k = F.linear(h, weights[f"{prefix}.attn.c_k.weight"]).view(
                length, config.num_key_value_heads, config.head_dim
            )
            v = F.linear(h, weights[f"{prefix}.attn.c_v.weight"]).view_as(k)
            ve_key = f"{prefix}.attn.ve_gate.weight"
            if ve_key in weights:
                gate = 2.0 * torch.sigmoid(F.linear(h[..., :32], weights[ve_key]))
                v = v + gate.unsqueeze(-1) * ve.view_as(v).to(v.dtype)
            q, k = rotate(q), rotate(k)
            if config.qk_norm:
                q = F.rms_norm(q, (config.head_dim,))
                k = F.rms_norm(k, (config.head_dim,))
            if n_rep > 1:
                k_rep = k.repeat_interleave(n_rep, dim=1)
                v_rep = v.repeat_interleave(n_rep, dim=1)
            else:
                k_rep, v_rep = k, v
            scores = torch.einsum("thd,shd->hts", q.float(), k_rep.float()) / math.sqrt(
                config.head_dim
            )
            scores.masked_fill_(future, -torch.inf)
            probs = scores.softmax(dim=-1).to(v.dtype)
            attended = torch.einsum("hts,shd->thd", probs, v_rep).reshape(
                length, config.hidden_size
            )
            attn_out = F.linear(attended, weights[f"{prefix}.attn.c_proj.weight"])
            partial = attn_out if partial is None else partial + attn_out

            h = route(
                weights["attnres_queries"][2 * effective + 1],
                weights[f"attnres_norms.{2 * effective + 1}.weight"],
                blocks,
                partial,
                weights[f"{prefix}.mlp_norm.weight"],
            )
            gate, up = F.linear(h, weights[f"{prefix}.mlp.fc.weight"]).chunk(2, dim=-1)
            mlp_out = F.linear(F.silu(gate) * up, weights[f"{prefix}.mlp.proj.weight"])
            partial = partial + mlp_out

    assert partial is not None
    routed = route(
        weights["final_attnres_query"],
        weights["final_attnres_norm.weight"],
        blocks,
        partial,
    )
    final_hidden = rms_norm(routed, weights["transformer.ln_f.weight"])
    logits = F.linear(final_hidden, weights["transformer.wte.weight"]).float()
    if config.logit_softcap is not None:
        logits = config.logit_softcap * torch.tanh(logits / config.logit_softcap)
    return final_hidden, logits
