"""Attention Residuals (AttnRes) routing dispatcher for ARLoop.

Delegates CUDA execution to vLLM's ``kimi_k3`` ``attn_res`` fused op using
zero-copy views of ARLoop's ``[N, W, D]`` slot buffer (``prefix=slots[:, -1]``,
``blocks=slots[:, :-1]``), and falls back to an exact FP32 PyTorch reference
on CPU or non-CUDA devices.
"""

from __future__ import annotations

import torch


def attnres_route_torch(
    slots: torch.Tensor,
    queries: torch.Tensor,
    norm_weights: torch.Tensor | None,
    num_blocks: int,
    eps: float,
    *,
    output_norm_weight: torch.Tensor | None = None,
    inactive_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 Attention Residual routing with optional fused output RMSNorm.

    Args:
        slots: ``[N, W, D]`` residual slots ``[b0, recent..., partial]``.
        queries: ``[N, D]`` per-row queries or ``[D]`` shared query.
        norm_weights: ``[N, D]`` per-row RMSNorm weights or ``[D]`` shared weight.
            Pass None if the queries already include that product in FP32.
        num_blocks: Number of active closed blocks in ``slots[:, :num_blocks]``
            (in addition to ``prefix = slots[:, -1]``).
        eps: RMSNorm epsilon applied to both input keys and fused output norm.
        output_norm_weight: Optional ``[D]`` pre-sublayer RMSNorm weight fused in FP32.
        inactive_mask: Optional ``[N, W]`` inactive-slot mask (including the partial) for
            packed rows with different closed-block counts. Pass all W-1 blocks.
    """
    if slots.ndim != 3:
        raise ValueError(f"slots must have shape [N, W, D], got {tuple(slots.shape)}")
    num_tokens, num_slots, width = slots.shape
    if not (0 <= num_blocks < num_slots):
        raise ValueError(f"num_blocks must satisfy 0 <= num_blocks < {num_slots}, got {num_blocks}")
    if inactive_mask is not None and (
        num_blocks != num_slots - 1 or inactive_mask.shape != slots.shape[:2]
    ):
        raise ValueError("Packed attention residuals require a mask covering all slots")
    if num_tokens == 0:
        return slots.new_empty((0, width))

    with torch.autocast(device_type=slots.device.type, enabled=False):
        if num_blocks == 0:
            y = slots[:, -1].float()
        else:
            if inactive_mask is None:
                # Select only the active closed blocks and the partial.
                active = torch.cat((slots[:, :num_blocks].float(), slots[:, -1:].float()), dim=1)
            else:
                # Mask the values too: a zero softmax weight cannot suppress NaNs.
                active = slots.masked_fill(inactive_mask.unsqueeze(-1), 0).float()
            qw = queries.float()
            if norm_weights is not None:
                qw = qw * norm_weights.float()
            if qw.ndim == 1:
                qw = qw.unsqueeze(0)
            scores = (active * qw.unsqueeze(1)).sum(dim=-1)
            scores = scores * torch.rsqrt(active.square().mean(dim=-1) + eps)
            if inactive_mask is not None:
                scores.masked_fill_(inactive_mask, -torch.inf)
            weights = scores.softmax(dim=-1)
            y = (weights.unsqueeze(-1) * active).sum(dim=1)
        if output_norm_weight is not None:
            y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
            y = y * output_norm_weight.float()
    return y.to(slots.dtype)


def attnres_route(
    slots: torch.Tensor,
    queries: torch.Tensor,
    norm_weights: torch.Tensor,
    num_blocks: int,
    eps: float,
    *,
    output_norm_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch AttnRes routing to vLLM's ``kimi_k3`` op on CUDA or PyTorch on CPU."""
    if slots.ndim != 3:
        raise ValueError(f"slots must have shape [N, W, D], got {tuple(slots.shape)}")
    num_tokens, num_slots, width = slots.shape
    if not (0 <= num_blocks < num_slots):
        raise ValueError(f"num_blocks must satisfy 0 <= num_blocks < {num_slots}, got {num_blocks}")
    if num_tokens == 0:
        return slots.new_empty((0, width))

    if slots.is_cuda and queries.ndim == 1 and norm_weights.ndim == 1:
        from vllm.models.kimi_k3.nvidia.ops.attn_res import attn_res

        return attn_res(
            prefix=slots[:, -1],
            delta=None,
            blocks=slots[:, :-1],
            norm_weight=norm_weights,
            qk_weight=queries,
            output_norm_weight=output_norm_weight,
            num_blocks=num_blocks,
            block_write_idx=-1,
            eps=eps,
            output_norm_eps=eps,
        )

    return attnres_route_torch(
        slots,
        queries,
        norm_weights,
        num_blocks,
        eps,
        output_norm_weight=output_norm_weight,
    )
