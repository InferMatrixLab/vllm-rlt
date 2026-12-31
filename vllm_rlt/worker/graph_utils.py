"""Device-independent CUDA/ACL graph size helpers."""

from __future__ import annotations

from bisect import bisect_left

from vllm.config import VllmConfig
from vllm.config.compilation import (
    decode_cudagraph_capture_max_tokens,
    decode_cudagraph_capture_shapes,
)

from vllm_rlt.core.loop_types import LoopLayout, LoopOp


def graph_stages(
    layout: LoopLayout, num_loops: int | None = None
) -> tuple[tuple[LoopOp, int], ...]:
    """Ordered graph keys at the requested capture depth."""
    depth = layout.num_loops if num_loops is None else num_loops
    stages = [(LoopOp.CORE, i) for i in range(depth)]
    if layout.has_prelude:
        stages.insert(0, (LoopOp.PRELUDE, 0))
    if layout.has_coda:
        stages.append((LoopOp.CODA, 0))
    return tuple(stages)


def get_full_decode_sizes(config: VllmConfig) -> tuple[int, ...]:
    """Return sorted FULL decode capture batch sizes in requests."""
    compilation = config.compilation_config
    scheduler = config.scheduler_config
    limit = min(scheduler.max_num_seqs, scheduler.max_num_batched_tokens)
    shapes = decode_cudagraph_capture_shapes(
        compilation.decode_cudagraph_capture_request_sizes or (),
        {1: limit},
        decode_cudagraph_capture_max_tokens(compilation),
    )
    return tuple(num_reqs for num_reqs, _ in shapes)


def get_padded_size(sizes: tuple[int, ...], requested: int) -> int | None:
    """Return the smallest captured size >= requested, or None."""
    index = bisect_left(sizes, requested)
    return sizes[index] if index < len(sizes) else None
