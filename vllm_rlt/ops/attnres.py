"""Native inference-only Attention Residuals (AttnRes) routing operators.

Implements ARLoop's FP32-accumulated softmax depth routing with optional fused
output RMSNorm:
- Pure-PyTorch FP32 reference (CPU and fallback for any device/width).
- Fused Triton forward kernel on CUDA/ROCm reading contiguous ``[N, W, D]``
  slots once into SRAM/registers with optional per-row depth indexing.
"""

from __future__ import annotations

from typing import Any

import torch

_TRITON_MAX_DIM = 4096
_TRITON_KERNEL: Any = None
_TRITON_NEXT_POW2: Any = None


def attnres_route_torch(
    slots: torch.Tensor,
    queries: torch.Tensor,
    norm_weights: torch.Tensor,
    slot_mask: torch.Tensor,
    eps: float,
    *,
    output_norm_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 Attention Residual routing with optional fused output RMSNorm.

    Args:
        slots: ``[N, W, D]`` residual slots (e.g. ``[b0, recent..., partial]``).
        queries: ``[N, D]`` per-row queries or ``[D]`` shared query.
        norm_weights: ``[N, D]`` per-row RMSNorm weights or ``[D]`` shared weight.
        slot_mask: ``[N, W]`` or ``[W]`` boolean mask of active slots.
        eps: RMSNorm epsilon applied to both input keys and fused output norm.
        output_norm_weight: Optional ``[D]`` pre-sublayer RMSNorm weight fused in FP32.
    """
    if slots.ndim != 3:
        raise ValueError(f"slots must have shape [N, W, D], got {tuple(slots.shape)}")
    num_tokens, _, width = slots.shape
    if num_tokens == 0:
        return slots.new_empty((0, width))

    with torch.autocast(device_type=slots.device.type, enabled=False):
        mask = slot_mask.bool()
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        stacked = torch.where(mask.unsqueeze(-1), slots.float(), 0.0)
        qw = queries.float() * norm_weights.float()
        if qw.ndim == 1:
            qw = qw.unsqueeze(0)
        scores = (stacked * qw.unsqueeze(1)).sum(dim=-1)
        scores = scores * torch.rsqrt(stacked.square().mean(dim=-1) + eps)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = scores.softmax(dim=-1)
        y = (weights.unsqueeze(-1) * stacked).sum(dim=1)
        if output_norm_weight is not None:
            y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
            y = y * output_norm_weight.float()
    return y.to(slots.dtype)


def _get_triton_kernel() -> tuple[Any, Any]:
    global _TRITON_KERNEL, _TRITON_NEXT_POW2
    if _TRITON_KERNEL is not None:
        return _TRITON_KERNEL, _TRITON_NEXT_POW2

    import triton  # type: ignore[import-untyped]
    import triton.language as tl  # type: ignore[import-untyped]

    @triton.jit
    def _attnres_fwd_kernel(
        SLOTS,
        Q_TABLE,
        W_TABLE,
        MASK_TABLE,
        SUBLAYER_IDX,
        EFFECTIVE_IDX,
        OW,
        OUT,
        stride_sn,
        stride_sw,
        stride_q,
        stride_w,
        stride_m,
        stride_out,
        D: tl.constexpr,
        W: tl.constexpr,
        BD: tl.constexpr,
        EPS: tl.constexpr,
        INDEXED: tl.constexpr,
        HAS_ONORM: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        o_d = tl.arange(0, BD)
        m_d = o_d < D

        if INDEXED:
            s_idx = tl.load(SUBLAYER_IDX + row).to(tl.int64)
            e_idx = tl.load(EFFECTIVE_IDX + row).to(tl.int64)
        else:
            s_idx = 0
            e_idx = 0

        b_q = tl.load(Q_TABLE + s_idx * stride_q + o_d, mask=m_d, other=0.0).to(tl.float32)
        b_w = tl.load(W_TABLE + s_idx * stride_w + o_d, mask=m_d, other=0.0).to(tl.float32)
        b_qw = b_q * b_w

        b_m = tl.full([], float("-inf"), dtype=tl.float32)
        b_acc = tl.zeros([], dtype=tl.float32)
        b_o = tl.zeros([BD], dtype=tl.float32)

        row_base = SLOTS + row * stride_sn
        mask_base = MASK_TABLE + e_idx * stride_m
        for w in tl.static_range(W):
            valid = tl.load(mask_base + w) != 0
            b_v = tl.load(
                row_base + w * stride_sw + o_d,
                mask=m_d & valid,
                other=0.0,
            ).to(tl.float32)
            b_rstd = tl.rsqrt(tl.sum(b_v * b_v, axis=0) / D + EPS)
            b_logit = tl.sum(b_v * b_qw, axis=0) * b_rstd
            b_s = tl.where(valid, b_logit, float("-inf"))
            b_mp = b_m
            b_m = tl.maximum(b_mp, b_s)
            b_r = tl.where(b_mp == b_m, 1.0, tl.exp(b_mp - b_m))
            b_p = tl.where(valid, tl.exp(b_s - b_m), 0.0)
            b_acc = b_acc * b_r + b_p
            b_o = b_o * b_r + b_p * b_v

        b_o = b_o / b_acc
        if HAS_ONORM:
            b_o_rstd = tl.rsqrt(tl.sum(tl.where(m_d, b_o * b_o, 0.0), axis=0) / D + EPS)
            b_ow = tl.load(OW + o_d, mask=m_d, other=0.0).to(tl.float32)
            b_o = b_o * b_o_rstd * b_ow

        tl.store(OUT + row * stride_out + o_d, b_o.to(OUT.dtype.element_ty), mask=m_d)

    _TRITON_KERNEL = _attnres_fwd_kernel
    _TRITON_NEXT_POW2 = triton.next_power_of_2
    return _TRITON_KERNEL, _TRITON_NEXT_POW2


def attnres_route_triton(
    slots: torch.Tensor,
    query_table: torch.Tensor,
    norm_table: torch.Tensor,
    mask_table: torch.Tensor,
    eps: float,
    *,
    sublayer_idx: torch.Tensor | None = None,
    effective_idx: torch.Tensor | None = None,
    output_norm_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused CUDA/ROCm Triton Attention Residual routing.

    Supports both shared 1-D query/norm/mask (``sublayer_idx`` and ``effective_idx``
    both ``None``, used by uniform-depth loop steps) and per-row indexed tables
    (both provided, e.g. mixed-depth packed batches).
    """
    if slots.ndim != 3:
        raise ValueError(f"slots must have shape [N, W, D], got {tuple(slots.shape)}")
    if not slots.is_cuda:
        raise ValueError("attnres_route_triton requires CUDA tensors")
    num_tokens, num_slots, width = slots.shape
    if num_tokens == 0:
        return slots.new_empty((0, width))

    indexed = sublayer_idx is not None or effective_idx is not None
    if indexed and (sublayer_idx is None or effective_idx is None):
        raise ValueError("sublayer_idx and effective_idx must both be set or both be None")

    kernel, next_power_of_2 = _get_triton_kernel()
    slots = slots.contiguous()
    q_table = query_table.contiguous()
    w_table = norm_table.contiguous()
    m_table = mask_table if mask_table.dtype == torch.uint8 else mask_table.to(dtype=torch.uint8)
    m_table = m_table.contiguous()
    out = torch.empty((num_tokens, width), device=slots.device, dtype=slots.dtype)
    has_onorm = output_norm_weight is not None
    ow = output_norm_weight.contiguous() if output_norm_weight is not None else out

    if indexed:
        assert sublayer_idx is not None and effective_idx is not None
        s_idx = sublayer_idx.contiguous()
        e_idx = effective_idx.contiguous()
        stride_q = q_table.stride(0)
        stride_w = w_table.stride(0)
        stride_m = m_table.stride(0)
    else:
        s_idx = e_idx = out
        stride_q = stride_w = stride_m = 0

    bd = max(16, next_power_of_2(width))
    num_warps = 4 if bd <= 512 else 8
    kernel[(num_tokens,)](
        slots,
        q_table,
        w_table,
        m_table,
        s_idx,
        e_idx,
        ow,
        out,
        slots.stride(0),
        slots.stride(1),
        stride_q,
        stride_w,
        stride_m,
        out.stride(0),
        D=width,
        W=num_slots,
        BD=bd,
        EPS=eps,
        INDEXED=indexed,
        HAS_ONORM=has_onorm,
        num_warps=num_warps,
    )
    return out


def attnres_route(
    slots: torch.Tensor,
    query_table: torch.Tensor,
    norm_table: torch.Tensor,
    mask_table: torch.Tensor,
    eps: float,
    *,
    sublayer_idx: torch.Tensor | None = None,
    effective_idx: torch.Tensor | None = None,
    output_norm_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch AttnRes routing to fused Triton on CUDA/ROCm or FP32 PyTorch on CPU."""
    width = slots.shape[-1]
    if slots.is_cuda and width <= _TRITON_MAX_DIM:
        try:
            return attnres_route_triton(
                slots,
                query_table,
                norm_table,
                mask_table,
                eps,
                sublayer_idx=sublayer_idx,
                effective_idx=effective_idx,
                output_norm_weight=output_norm_weight,
            )
        except ImportError:
            pass

    if sublayer_idx is not None:
        if effective_idx is None:
            raise ValueError("sublayer_idx and effective_idx must both be set or both be None")
        queries = query_table.index_select(0, sublayer_idx)
        norm_weights = norm_table.index_select(0, sublayer_idx)
        slot_mask = mask_table.index_select(0, effective_idx)
    else:
        if effective_idx is not None:
            raise ValueError("sublayer_idx and effective_idx must both be set or both be None")
        queries = query_table
        norm_weights = norm_table
        slot_mask = mask_table

    return attnres_route_torch(
        slots,
        queries,
        norm_weights,
        slot_mask,
        eps,
        output_norm_weight=output_norm_weight,
    )
