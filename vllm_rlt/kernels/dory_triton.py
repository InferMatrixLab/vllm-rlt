"""Triton kernels for Dory's normalized activation and residual mixing."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def silu_mul_and_justnorm_kernel(
    Gate,
    Up,
    Out,
    HIDDEN: tl.constexpr,
    GATE_ROW_STRIDE: tl.constexpr,
    GATE_COL_STRIDE: tl.constexpr,
    UP_ROW_STRIDE: tl.constexpr,
    UP_COL_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < HIDDEN

    gate = tl.load(
        Gate + row * GATE_ROW_STRIDE + col * GATE_COL_STRIDE,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    up = tl.load(
        Up + row * UP_ROW_STRIDE + col * UP_COL_STRIDE,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    product = (gate / (1.0 + tl.exp(-gate)) * up).to(Gate.dtype.element_ty)
    product_fp32 = product.to(tl.float32)
    norm_squared = tl.sum(tl.where(mask, product_fp32 * product_fp32, 0.0), axis=0)
    normalized = (product_fp32 * tl.rsqrt(norm_squared + 1.0e-6)).to(Gate.dtype.element_ty)
    tl.store(Out + row * HIDDEN + col, normalized, mask)


def _validate_triton_inputs(
    gate: torch.Tensor,
    up: torch.Tensor,
) -> None:
    if gate.shape != up.shape:
        raise ValueError("gate and up must have the same shape")
    if gate.ndim == 0:
        raise ValueError("gate and up must have at least one dimension")
    if gate.device != up.device:
        raise ValueError("gate and up must be on the same device")
    if gate.dtype != up.dtype:
        raise TypeError("gate and up must have the same dtype")
    if gate.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError("the Triton prototype supports float32, float16 and bfloat16")
    if gate.device.type != "cuda":
        raise ValueError("the Triton prototype expects CUDA inputs")
    if gate.stride(-1) <= 0 or up.stride(-1) <= 0:
        raise ValueError("gate and up must have positive inner strides")
    for tensor in (gate, up):
        for dim in range(tensor.ndim - 2, 0, -1):
            if tensor.stride(dim - 1) != tensor.stride(dim) * tensor.shape[dim]:
                raise ValueError("gate and up rows must be collapsible")
    if torch.is_grad_enabled() and (gate.requires_grad or up.requires_grad):
        raise ValueError("the Triton prototype is inference-only")


def _row_strides(gate: torch.Tensor, up: torch.Tensor, hidden: int) -> tuple[int, int]:
    if gate.ndim == 1:
        return hidden * gate.stride(-1), hidden * up.stride(-1)
    return gate.stride(-2), up.stride(-2)


def silu_mul_and_justnorm_triton(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    num_warps: int = 8,
) -> torch.Tensor:
    """Fuse Dory's rounded SiLU product and row-wise justnorm in Triton.

    A program processes one full row, retaining the product values through the
    row reduction and writing only the normalized output. Gate and up may use
    independent positive row and column strides, as with split views of a joint
    projection.
    """
    _validate_triton_inputs(gate, up)

    output = torch.empty(gate.shape, device=gate.device, dtype=gate.dtype)
    hidden = gate.shape[-1]
    if gate.numel() == 0:
        return output
    rows = gate.numel() // hidden
    gate_row_stride, up_row_stride = _row_strides(gate, up, hidden)
    silu_mul_and_justnorm_kernel[(rows,)](
        gate,
        up,
        output,
        hidden,
        gate_row_stride,
        gate.stride(-1),
        up_row_stride,
        up.stride(-1),
        triton.next_power_of_2(hidden),
        num_warps=num_warps,
    )
    return output


@triton.jit
def slerp_alpha_kernel(
    residual,
    update,
    alpha,
    out,
    RESIDUAL_ROW_STRIDE: tl.constexpr,
    RESIDUAL_COL_STRIDE: tl.constexpr,
    UPDATE_ROW_STRIDE: tl.constexpr,
    UPDATE_COL_STRIDE: tl.constexpr,
    ALPHA_STRIDE: tl.constexpr,
    OUT_ROW_STRIDE: tl.constexpr,
    OUT_COL_STRIDE: tl.constexpr,
    ALPHA_SCALE: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fuse the three justnorm calls in Dory's slerp_alpha expression."""
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < HIDDEN

    residual_ptrs = residual + row * RESIDUAL_ROW_STRIDE + col * RESIDUAL_COL_STRIDE
    update_ptrs = update + row * UPDATE_ROW_STRIDE + col * UPDATE_COL_STRIDE
    out_ptrs = out + row * OUT_ROW_STRIDE + col * OUT_COL_STRIDE

    residual_value = tl.load(residual_ptrs, mask=mask, other=0.0).to(tl.float32)
    update_value = tl.load(update_ptrs, mask=mask, other=0.0).to(tl.float32)
    alpha_value = tl.load(alpha + col * ALPHA_STRIDE, mask=mask, other=0.0).to(tl.float32)

    residual_norm = residual_value * tl.rsqrt(
        tl.sum(residual_value * residual_value, axis=0) + 1.0e-6
    )
    update_norm = update_value * tl.rsqrt(tl.sum(update_value * update_value, axis=0) + 1.0e-6)

    # justnorm casts each normalized input back to the input dtype. The eager
    # slerp_norm implementation converts it to FP32 again before interpolation.
    residual_norm = residual_norm.to(residual.dtype.element_ty).to(tl.float32)
    update_norm = update_norm.to(update.dtype.element_ty).to(tl.float32)
    weight = (alpha_value * ALPHA_SCALE).abs()
    mixed = residual_norm + weight * (update_norm - residual_norm)
    output_norm = mixed * tl.rsqrt(tl.sum(mixed * mixed, axis=0) + 1.0e-6)
    tl.store(out_ptrs, output_norm.to(out.dtype.element_ty), mask=mask)


def _validate_slerp_alpha_inputs(
    residual: torch.Tensor,
    update: torch.Tensor,
    alpha: torch.Tensor,
) -> None:
    if residual.shape != update.shape:
        raise ValueError("residual and update must have the same shape")
    if residual.ndim == 0:
        raise ValueError("residual and update must have at least one dimension")
    if alpha.ndim != 1 or alpha.shape[0] != residual.shape[-1]:
        raise ValueError("alpha must be a one-dimensional tensor matching the hidden size")
    if residual.device != update.device or residual.device != alpha.device:
        raise ValueError("residual, update and alpha must be on the same device")
    if residual.dtype != update.dtype:
        raise TypeError("residual and update must have the same dtype")
    supported = (torch.float32, torch.float16, torch.bfloat16)
    if residual.dtype not in supported or alpha.dtype not in supported:
        raise TypeError("the Triton kernel supports float32, float16 and bfloat16")
    if residual.device.type != "cuda":
        raise ValueError("the Triton kernel expects CUDA inputs")
    if residual.stride(-1) <= 0 or update.stride(-1) <= 0 or alpha.stride(0) <= 0:
        raise ValueError("residual, update and alpha must have positive inner strides")
    for tensor in (residual, update):
        for dim in range(tensor.ndim - 2, 0, -1):
            if tensor.stride(dim - 1) != tensor.stride(dim) * tensor.shape[dim]:
                raise ValueError("residual and update rows must be collapsible")
    if torch.is_grad_enabled() and (
        residual.requires_grad or update.requires_grad or alpha.requires_grad
    ):
        raise ValueError("the Triton kernel is inference-only")


def _slerp_row_stride(tensor: torch.Tensor, hidden: int) -> int:
    if tensor.ndim == 1:
        return hidden * tensor.stride(-1)
    return tensor.stride(-2)


def slerp_alpha_triton(
    residual: torch.Tensor,
    update: torch.Tensor,
    alpha: torch.Tensor,
    alpha_scale: float,
    *,
    num_warps: int | None = None,
) -> torch.Tensor:
    """Fuse Dory's ``slerp_alpha`` expression for inference-time CUDA inputs."""
    _validate_slerp_alpha_inputs(residual, update, alpha)

    output = torch.empty_like(residual)
    hidden = residual.shape[-1]
    if residual.numel() == 0:
        return output
    rows = residual.numel() // hidden
    if num_warps is None:
        # On A100 with Dory's 2560-wide rows, use 2 warps for the measured
        # 512–1024 row range; 4 warps won for smaller batches and other widths.
        num_warps = 2 if hidden == 2560 and 512 <= rows <= 1024 else 4
    slerp_alpha_kernel[(rows,)](
        residual,
        update,
        alpha,
        output,
        _slerp_row_stride(residual, hidden),
        residual.stride(-1),
        _slerp_row_stride(update, hidden),
        update.stride(-1),
        alpha.stride(0),
        _slerp_row_stride(output, hidden),
        output.stride(-1),
        float(alpha_scale),
        hidden,
        triton.next_power_of_2(hidden),
        num_warps=num_warps,
    )
    return output
