"""Triton kernel for Dory's SiLU product and row-wise justnorm."""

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
    UP_ROW_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < HIDDEN

    gate = tl.load(Gate + row * GATE_ROW_STRIDE + col, mask, 0).to(tl.float32)
    up = tl.load(Up + row * UP_ROW_STRIDE + col, mask, 0).to(tl.float32)
    product = (gate / (1.0 + tl.exp(-gate)) * up).to(Gate.dtype.element_ty)
    product_fp32 = product.to(tl.float32)
    norm_squared = tl.sum(tl.where(mask, product_fp32 * product_fp32, 0.0), axis=0)
    normalized = (product_fp32 * tl.rsqrt(norm_squared + 1.0e-6)).to(Gate.dtype.element_ty)
    tl.store(Out + row * HIDDEN + col, normalized, mask)


@triton.jit
def silu_mul_and_justnorm_strided_kernel(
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
    *,
    require_unit_inner_stride: bool,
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
    if require_unit_inner_stride and (gate.stride(-1) != 1 or up.stride(-1) != 1):
        raise ValueError("gate and up must have unit inner stride")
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
    row reduction and writing only the normalized output. The inputs may use a
    row stride, as with ``chunk`` views of a packed projection, but need a unit
    stride in their final dimension.
    """
    _validate_triton_inputs(gate, up, require_unit_inner_stride=True)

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
        up_row_stride,
        triton.next_power_of_2(hidden),
        num_warps=num_warps,
    )
    return output


def silu_mul_and_justnorm_strided_triton(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    num_warps: int = 8,
) -> torch.Tensor:
    """Fuse Dory's SiLU product and justnorm for arbitrary positive strides.

    This variant accepts non-unit strides in the last dimension, so projection
    views can be consumed without first materializing contiguous copies. The
    leading dimensions must still collapse into one launch dimension.
    """
    _validate_triton_inputs(gate, up, require_unit_inner_stride=False)

    output = torch.empty(gate.shape, device=gate.device, dtype=gate.dtype)
    hidden = gate.shape[-1]
    if gate.numel() == 0:
        return output
    rows = gate.numel() // hidden
    gate_row_stride, up_row_stride = _row_strides(gate, up, hidden)
    silu_mul_and_justnorm_strided_kernel[(rows,)](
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
