"""Device-independent CUDA/ACL graph size helpers."""

from __future__ import annotations

from bisect import bisect_left

from vllm.config import VllmConfig
from vllm.config.compilation import (
    decode_cudagraph_capture_max_tokens,
    decode_cudagraph_capture_shapes,
)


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
