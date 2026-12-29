# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SenseNova mHC kernels adapted from vllm-project/vllm#64832 (202d66c68932)."""

import torch
from torch import Tensor
from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _mhc_rmsnorm_kernel(
    x,
    out,
    stride_t: tl.constexpr,
    stride_s: tl.constexpr,
    stride_h: tl.constexpr,
    hidden: tl.constexpr,
    streams: tl.constexpr,
    block: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, block)
    values = tl.load(
        x + token * stride_t + offsets // hidden * stride_s + offsets % hidden * stride_h,
        offsets < hidden * streams,
        0,
    ).to(tl.float32)
    inv = tl.rsqrt(tl.sum(values * values, 0) / (hidden * streams) + 1e-6)
    tl.store(
        out + token * hidden * streams + offsets,
        values * inv,
        offsets < hidden * streams,
    )


def mhc_rmsnorm_triton(x: Tensor) -> Tensor:
    """Normalize residual streams into a contiguous FP32 routing input."""
    tokens, streams, hidden = x.shape
    out = torch.empty((tokens, streams * hidden), device=x.device, dtype=torch.float32)
    if tokens:
        block = triton.next_power_of_2(streams * hidden)
        _mhc_rmsnorm_kernel[(tokens,)](
            x,
            out,
            *x.stride(),
            hidden,
            streams,
            block,
            num_warps=4 if block <= 4096 else 8,
            enable_fp_fusion=False,
        )
    return out


@triton.jit
def _mhc_project_partial_kernel(
    x,
    weight,
    partial,
    width: tl.constexpr,
    outputs: tl.constexpr,
    splits: tl.constexpr,
    block: tl.constexpr,
    group: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * group
    split = tl.program_id(1)
    token = row // outputs
    offsets = split * block + tl.arange(0, block)
    a = tl.load(x + token * width + offsets, offsets < width, 0)
    for i in tl.static_range(group):
        output = row % outputs + i
        b = tl.load(weight + output * width + offsets, offsets < width, 0)
        value = tl.sum(a * b, 0)
        tl.store(partial + (row + i) * splits + split, value)


@triton.jit
def _mhc_project_reduce_kernel(
    partial,
    bias,
    out,
    outputs: tl.constexpr,
    splits: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, block)
    values = tl.load(partial + row * splits + offsets, offsets < splits, 0)
    value = tl.sum(values, 0) + tl.load(bias + row % outputs)
    tl.store(out + row, value)


def _mhc_project_partials(x: Tensor, weight: Tensor, batch_invariant: bool) -> Tensor:
    tokens, width = x.shape
    outputs = weight.shape[0]
    # Keep the FP32 reduction tree independent of the number of token rows.
    block = 1024 if batch_invariant or tokens < 32 else 2048
    splits = triton.cdiv(width, block)
    # Reuse each input tile across four output channels in wider batches.
    # Each channel keeps its own reduction and the same split boundaries.
    group = 4 if tokens >= 64 and outputs % 4 == 0 else 1
    partial = torch.empty((tokens * outputs, splits), device=x.device, dtype=x.dtype)
    if tokens:
        _mhc_project_partial_kernel[(tokens * (outputs // group), splits)](
            x,
            weight,
            partial,
            width,
            outputs,
            splits,
            block,
            group,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return partial


def mhc_project_triton(
    x: Tensor, weight: Tensor, bias: Tensor, *, batch_invariant: bool = False
) -> Tensor:
    """Split-K FP32 projection for mHC routing."""
    tokens = x.shape[0]
    outputs = weight.shape[0]
    partial = _mhc_project_partials(x, weight, batch_invariant)
    splits = partial.shape[1]
    out = x.new_empty((tokens, outputs))
    if tokens:
        _mhc_project_reduce_kernel[(tokens * outputs,)](
            partial,
            bias,
            out,
            outputs,
            splits,
            triton.next_power_of_2(splits),
            num_warps=1,
            enable_fp_fusion=False,
        )
    return out


@triton.jit
def _mhc_merge_kernel(
    residual,
    branch,
    post,
    mix,
    out,
    residual_stride_t: tl.constexpr,
    residual_stride_s: tl.constexpr,
    residual_stride_h: tl.constexpr,
    branch_stride_t: tl.constexpr,
    branch_stride_h: tl.constexpr,
    post_stride_t: tl.constexpr,
    post_stride_s: tl.constexpr,
    mix_stride_t: tl.constexpr,
    mix_stride_row: tl.constexpr,
    mix_stride_col: tl.constexpr,
    hidden: tl.constexpr,
    streams: tl.constexpr,
    block: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    offsets = tl.program_id(1) * block + tl.arange(0, block)
    x = tl.load(
        branch + token * branch_stride_t + offsets * branch_stride_h,
        offsets < hidden,
        0,
    ).to(tl.float32)
    for row in tl.static_range(streams):
        mixed = tl.full((block,), 0, tl.float32)
        for col in tl.static_range(streams):
            coefficient = tl.load(
                mix + token * mix_stride_t + row * mix_stride_row + col * mix_stride_col
            )
            coefficient = coefficient.to(tl.bfloat16).to(tl.float32)
            r = tl.load(
                residual
                + token * residual_stride_t
                + col * residual_stride_s
                + offsets * residual_stride_h,
                offsets < hidden,
                0,
            ).to(tl.float32)
            mixed = tl.fma(coefficient, r, mixed)
        p = (
            tl.load(post + token * post_stride_t + row * post_stride_s)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        update = (p * x).to(tl.bfloat16).to(tl.float32)
        value = mixed.to(tl.bfloat16).to(tl.float32) + update
        tl.store(out + (token * streams + row) * hidden + offsets, value, offsets < hidden)


def mhc_merge_triton(residual: Tensor, branch: Tensor, post: Tensor, mix: Tensor) -> Tensor:
    """Merge output-to-input mixing matrices with BF16 intermediate rounding."""
    tokens, streams, hidden = residual.shape
    if streams != 2:
        # Preserve cuBLAS accumulation order for wider residual streams.
        return mix.to(residual.dtype) @ residual + (
            post.to(branch.dtype).unsqueeze(-1) * branch.unsqueeze(-2)
        )
    out = torch.empty(residual.shape, device=residual.device, dtype=residual.dtype)
    mix_strides = (0, *mix.stride()) if mix.ndim == 2 else mix.stride()
    if tokens:
        _mhc_merge_kernel[(tokens, triton.cdiv(hidden, 512))](
            residual,
            branch,
            post,
            mix,
            out,
            *residual.stride(),
            *branch.stride(),
            *post.stride(),
            *mix_strides,
            hidden,
            streams,
            512,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


@triton.jit
def _log_sinkhorn(mix, iterations: tl.constexpr):
    for _ in range(iterations):
        maximum = tl.max(mix, 1)
        normalizer = maximum + tldevice.log(tl.sum(tldevice.exp(mix - maximum[:, None]), 1))
        mix = mix - normalizer[:, None]
        maximum = tl.max(mix, 0)
        normalizer = maximum + tldevice.log(tl.sum(tldevice.exp(mix - maximum[None, :]), 0))
        mix = mix - normalizer[None, :]
    return tldevice.exp(mix)


@triton.jit
def _normalize_pair(a, b):
    maximum = tl.maximum(a, b)
    norm = maximum + tldevice.log(tldevice.exp(a - maximum) + tldevice.exp(b - maximum))
    return a - norm, b - norm


@triton.jit
def _sinkhorn_pair(a, b, c, d, iterations: tl.constexpr):
    for _ in range(iterations):
        a, b = _normalize_pair(a, b)
        c, d = _normalize_pair(c, d)
        a, c = _normalize_pair(a, c)
        b, d = _normalize_pair(b, d)
    return tldevice.exp(a), tldevice.exp(b), tldevice.exp(c), tldevice.exp(d)


@triton.jit
def _reduce_eight_partials(partial, bias, channel):
    # Match the separate FP32 reduction's shuffle distances 4, 2, then 1.
    base = partial + channel * 8
    first = tl.load(base) + tl.load(base + 4)
    second = tl.load(base + 2) + tl.load(base + 6)
    third = tl.load(base + 1) + tl.load(base + 5)
    fourth = tl.load(base + 3) + tl.load(base + 7)
    return ((first + second) + (third + fourth)) + tl.load(bias + channel)


@triton.jit
def _mhc_project_gates_kernel(partial, bias, pre, post, mix, iterations: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    partial = partial + token * 64
    row = tl.arange(0, 2)
    gate = 1.0 / (1.0 + tldevice.exp(-_reduce_eight_partials(partial, bias, row)))
    tl.store(pre + token * 2 + row, gate.to(tl.bfloat16))
    gate = 1.0 / (1.0 + tldevice.exp(-_reduce_eight_partials(partial, bias, row + 2)))
    tl.store(post + token * 2 + row, 2.0 * gate)
    a, b, c, d = _sinkhorn_pair(
        _reduce_eight_partials(partial, bias, 4),
        _reduce_eight_partials(partial, bias, 5),
        _reduce_eight_partials(partial, bias, 6),
        _reduce_eight_partials(partial, bias, 7),
        iterations,
    )
    tl.store(mix + token * 4, a)
    tl.store(mix + token * 4 + 1, b)
    tl.store(mix + token * 4 + 2, c)
    tl.store(mix + token * 4 + 3, d)


def mhc_project_gates_triton(
    x: Tensor, weight: Tensor, bias: Tensor, iterations: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Finish the two-stream invariant projection and gates in one kernel."""
    tokens, width = x.shape
    assert width == 8192 and weight.shape == (8, width)
    partial = _mhc_project_partials(x, weight, batch_invariant=True)
    pre = x.new_empty((tokens, 2))
    post = torch.empty_like(pre)
    mix = x.new_empty((tokens, 2, 2))
    if tokens:
        _mhc_project_gates_kernel[(tokens,)](
            partial, bias, pre, post, mix, iterations, num_warps=1, enable_fp_fusion=False
        )
    return pre, post, mix


@triton.jit
def _mhc_gates_kernel(
    logits,
    pre,
    post,
    output,
    stride_t: tl.constexpr,
    streams: tl.constexpr,
    iterations: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    row = tl.arange(0, streams)
    col = tl.arange(0, streams)
    offsets = row[:, None] * streams + col[None, :]
    base = logits + token * stride_t
    if pre is not None:
        # Preserve the BF16 pre-gate rounding before vLLM's FP32 collapse.
        gate = 1.0 / (1.0 + tldevice.exp(-tl.load(base + row)))
        tl.store(pre + token * streams + row, gate.to(tl.bfloat16))
        gate = 1.0 / (1.0 + tldevice.exp(-tl.load(base + streams + row)))
        tl.store(post + token * streams + row, 2.0 * gate)
        base += 2 * streams
    if streams == 2:
        # Keep the four entries in registers. Row and column reductions
        # then use the same two operands without cross-lane shuffles.
        a, b, c, d = _sinkhorn_pair(
            tl.load(base), tl.load(base + 1), tl.load(base + 2), tl.load(base + 3), iterations
        )
        tl.store(output + token * 4, a)
        tl.store(output + token * 4 + 1, b)
        tl.store(output + token * 4 + 2, c)
        tl.store(output + token * 4 + 3, d)
    else:
        mix = tl.load(base + offsets)
        tl.store(output + token * streams * streams + offsets, _log_sinkhorn(mix, iterations))


def mhc_gates_triton(
    logits: Tensor, streams: int, iterations: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute FP32 sigmoid gates and log-space mixing in one launch."""
    tokens = logits.shape[0]
    assert logits.shape == (tokens, 2 * streams + streams**2)
    assert logits.dtype == torch.float32 and logits.stride(-1) == 1
    pre = logits.new_empty((tokens, streams))
    post = torch.empty_like(pre)
    mix = logits.new_empty((tokens, streams, streams))
    if tokens:
        _mhc_gates_kernel[(tokens,)](
            logits,
            pre,
            post,
            mix,
            logits.stride(0),
            streams,
            iterations,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return pre, post, mix


def mhc_log_sinkhorn_triton(logits: Tensor, iterations: int) -> Tensor:
    """Normalize FP32 mHC logits by alternating log-space row/column sums."""
    assert logits.ndim == 3 and logits.dtype == torch.float32
    tokens, streams, columns = logits.shape
    assert streams in (2, 4) and columns == streams
    assert logits.stride(-1) == 1 and logits.stride(-2) == streams
    assert iterations > 0
    output = torch.empty(logits.shape, device=logits.device, dtype=logits.dtype)
    if tokens:
        _mhc_gates_kernel[(tokens,)](
            logits,
            None,
            None,
            output,
            logits.stride(0),
            streams,
            iterations,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return output
