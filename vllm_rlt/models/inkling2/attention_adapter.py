"""Boundary to the pinned Inkling relative-attention launch and output layout."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from inspect import signature
from typing import Any

import torch
from vllm.models.inkling2.nvidia.ops.attention import _VERIFY_BLOCK_M
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

# The native decode planner switches to relative attention above
# _VERIFY_BLOCK_M // GQA. Use the most conservative supported group on all ranks.
_MIN_GQA = 2
_TAIL_BLOCK = 256


def max_decode_query(group: int) -> int:
    """Match plan_decode_attention in the pinned backend."""
    return _VERIFY_BLOCK_M // group


MIN_PREFILL_QUERY = max_decode_query(_MIN_GQA) + 1


def supports_triton_attention(device: torch.device) -> bool:
    from vllm.models.inkling2.nvidia.ops import use_sm100_kernels

    return (
        current_platform.is_cuda()
        and torch.cuda.get_device_capability(device)[0] >= 8
        and not use_sm100_kernels()
    )


def attention_error(attn: Any) -> str | None:
    if "_fa4_attention" in vars(attn):
        return "relative attention already overridden"
    if attn.num_kv_heads <= 0 or attn.num_heads < _MIN_GQA * attn.num_kv_heads:
        return f"relative attention needs at least {_MIN_GQA} query heads per KV head"
    if attn.num_heads % attn.num_kv_heads:
        return "query heads must be divisible by KV heads"
    if attn.num_heads > _TAIL_BLOCK:
        return f"tail guard supports at most {_TAIL_BLOCK} query heads"
    try:
        native = signature(attn._fa4_attention)
        expected = signature(_guard_tail(attn._fa4_attention, None))
        if tuple(native.parameters) != tuple(expected.parameters):
            return "incompatible vLLM _fa4_attention signature"
        native.bind(*expected.parameters)
    except (AttributeError, TypeError, ValueError):
        return "incompatible vLLM _fa4_attention signature"
    return None


@triton.jit
def _clear_unused(
    Out,
    Lse,
    Live,
    ROW: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Captured nt is the bucket size. The native out[nt:] cleanup is
    # therefore empty even when the live kernel skips a partial last tile.
    start = tl.load(Live) + tl.program_id(0)
    if start >= T:
        return
    for i in range(tl.cdiv(ROW, BLOCK)):
        col = i * BLOCK + tl.arange(0, BLOCK)
        tl.store(Out + start * ROW + col, 0.0, mask=col < ROW)
    h = tl.arange(0, BLOCK)
    tl.store(Lse + h * T + start, 0.0, mask=h < ROW // D)


def _guard_tail(native, query):
    def attention(md, kv_cache, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes):
        if num_decodes or not out.is_contiguous() or not lse.is_contiguous():
            raise RuntimeError("Unsupported attention output in FULL prefill capture")
        native(md, kv_cache, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes)
        t, heads, d = out.shape
        if lse.shape != (heads, t) or heads > _TAIL_BLOCK:
            raise RuntimeError("Unexpected attention LSE layout in FULL prefill capture")
        _clear_unused[(t,)](out, lse, query[-1:], heads * d, d, t, _TAIL_BLOCK)

    return attention


@contextmanager
def guard_attention_tail(model: Any, query: torch.Tensor) -> Iterator[None]:
    """Override only these instances during capture, restoring partial installs too."""
    bound = []
    try:
        for layer in model.model.layers:
            attn = layer.attn
            if error := attention_error(attn):
                raise ValueError(f"Incompatible Inkling attention capture: {error}")
            attn._fa4_attention = _guard_tail(attn._fa4_attention, query)
            bound.append(attn)
        yield
    finally:
        for attn in bound:
            del attn._fa4_attention
