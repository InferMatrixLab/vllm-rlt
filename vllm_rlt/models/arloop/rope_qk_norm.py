"""Fused adjacent-pair RoPE + optional post-RoPE parameterless QK RMSNorm.

Replaces the ~20 PyTorch elementwise/cast/stack/norm kernel launches per layer
in ARLoop attention with a single in-place Triton kernel on CUDA/ROCm, while
preserving exact FP32 rotation and PyTorch dtype-default RMSNorm epsilon semantics.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

_TRITON_MAX_HALF_DIM = 1024
_TRITON_KERNEL: Any = None
_TRITON_NEXT_POW2: Any = None


def rope_qk_norm_torch(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    qk_norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference matching HF modeling_arloop.py."""
    cos_b = cos.unsqueeze(1)
    sin_b = sin.unsqueeze(1)

    def _rotate(tensor: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=tensor.device.type, enabled=False):
            pairs = tensor.float().unflatten(-1, (-1, 2))
            real = pairs[..., 0] * cos_b - pairs[..., 1] * sin_b
            imag = pairs[..., 1] * cos_b + pairs[..., 0] * sin_b
            rotated = torch.stack((real, imag), dim=-1).flatten(-2)
        return rotated.to(tensor.dtype)

    q_out = _rotate(query)
    k_out = _rotate(key)
    if qk_norm:
        q_out = F.rms_norm(q_out, (q_out.shape[-1],))
        k_out = F.rms_norm(k_out, (k_out.shape[-1],))
    return q_out, k_out


def _get_triton_kernel() -> tuple[Any, Any]:
    global _TRITON_KERNEL, _TRITON_NEXT_POW2
    if _TRITON_KERNEL is not None:
        return _TRITON_KERNEL, _TRITON_NEXT_POW2

    import triton  # type: ignore[import-untyped]
    import triton.language as tl  # type: ignore[import-untyped]

    @triton.jit
    def _rope_qk_norm_inplace_kernel(
        Q_PTR,
        K_PTR,
        COS_PTR,
        SIN_PTR,
        stride_qt,
        stride_qh,
        stride_kt,
        stride_kh,
        stride_ct,
        stride_st,
        NUM_Q_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BH: tl.constexpr,
        EPS: tl.constexpr,
        QK_NORM: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        o_h = tl.arange(0, BH)
        m_h = o_h < HALF_DIM

        c = tl.load(COS_PTR + tok * stride_ct + o_h, mask=m_h, other=1.0).to(tl.float32)
        s = tl.load(SIN_PTR + tok * stride_st + o_h, mask=m_h, other=0.0).to(tl.float32)

        is_q = head < NUM_Q_HEADS
        h_idx = tl.where(is_q, head, head - NUM_Q_HEADS).to(tl.int64)
        base = tl.where(
            is_q,
            Q_PTR + tok * stride_qt + h_idx * stride_qh,
            K_PTR + tok * stride_kt + h_idx * stride_kh,
        )
        out_dtype = Q_PTR.dtype.element_ty

        idx0 = 2 * o_h
        idx1 = idx0 + 1
        x0 = tl.load(base + idx0, mask=m_h, other=0.0).to(tl.float32)
        x1 = tl.load(base + idx1, mask=m_h, other=0.0).to(tl.float32)

        r0 = x0 * c - x1 * s
        r1 = x1 * c + x0 * s

        if QK_NORM:
            # Match HF modeling_arloop.py: round rotated values to activation dtype before RMSNorm.
            r0 = r0.to(out_dtype).to(tl.float32)
            r1 = r1.to(out_dtype).to(tl.float32)
            sq = tl.where(m_h, r0 * r0 + r1 * r1, 0.0)
            inv_rms = tl.rsqrt(tl.sum(sq, axis=0) / HEAD_DIM + EPS)
            r0 = r0 * inv_rms
            r1 = r1 * inv_rms

        tl.store(base + idx0, r0.to(out_dtype), mask=m_h)
        tl.store(base + idx1, r1.to(out_dtype), mask=m_h)

    _TRITON_KERNEL = _rope_qk_norm_inplace_kernel
    _TRITON_NEXT_POW2 = triton.next_power_of_2
    return _TRITON_KERNEL, _TRITON_NEXT_POW2


def rope_qk_norm_triton_(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    qk_norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place fused CUDA/ROCm Triton adjacent-pair RoPE + optional QK RMSNorm.

    Args:
        query: ``[N, H_q, D]`` with last dim contiguous (``stride(-1) == 1``).
        key: ``[N, H_kv, D]`` with last dim contiguous (``stride(-1) == 1``).
        cos: ``[N, D // 2]`` FP32 cosines (contiguous along last dim).
        sin: ``[N, D // 2]`` FP32 sines (contiguous along last dim).
        qk_norm: Whether to apply post-RoPE parameterless RMSNorm.
    """
    if not (query.is_cuda and key.is_cuda):
        raise ValueError("rope_qk_norm_triton_ requires CUDA tensors")
    if query.ndim != 3 or key.ndim != 3:
        raise ValueError("query and key must have shape [N, H, D]")
    if query.dtype != key.dtype:
        raise ValueError("query and key must share the same dtype")
    num_tokens, num_q_heads, head_dim = query.shape
    num_kv_heads = key.shape[1]
    if num_tokens == 0:
        return query, key
    if query.stride(-1) != 1 or key.stride(-1) != 1:
        raise ValueError("query and key must be contiguous along head_dim")

    cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
    sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()
    half_dim = head_dim // 2
    kernel, next_power_of_2 = _get_triton_kernel()
    bh = max(16, next_power_of_2(half_dim))
    eps_dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    eps = float(torch.finfo(eps_dtype).eps)

    kernel[(num_tokens, num_q_heads + num_kv_heads)](
        query,
        key,
        cos_c,
        sin_c,
        query.stride(0),
        query.stride(1),
        key.stride(0),
        key.stride(1),
        cos_c.stride(0),
        sin_c.stride(0),
        NUM_Q_HEADS=num_q_heads,
        HEAD_DIM=head_dim,
        HALF_DIM=half_dim,
        BH=bh,
        EPS=eps,
        QK_NORM=qk_norm,
        num_warps=2 if bh <= 64 else 4,
    )
    return query, key


def rope_qk_norm(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    qk_norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch adjacent-pair RoPE + optional QK RMSNorm to Triton on CUDA or PyTorch on CPU."""
    half_dim = query.shape[-1] // 2
    if (
        query.is_cuda
        and key.is_cuda
        and query.dtype == key.dtype
        and query.stride(-1) == 1
        and key.stride(-1) == 1
        and half_dim <= _TRITON_MAX_HALF_DIM
    ):
        try:
            return rope_qk_norm_triton_(query, key, cos, sin, qk_norm=qk_norm)
        except ImportError:
            pass
    return rope_qk_norm_torch(query, key, cos, sin, qk_norm=qk_norm)
