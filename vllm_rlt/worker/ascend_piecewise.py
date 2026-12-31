"""Stage-local Ascend breakable graphs. The engine keeps its native graph mode."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from copy import copy
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import BatchDescriptor, get_forward_context, override_forward_context

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.graph_utils import get_padded_size


def prefill_capacity(
    sizes: tuple[int, ...],
    spans: tuple[LoopSpan, ...],
) -> int | None:
    """Select from shared spans. MRv2 owns physical row order and live attention."""
    if not sizes or not spans:
        return None
    seen = set()
    tokens = 0
    has_prefill = False
    for span in spans:
        if span.request_id in seen:
            return None
        if span.prefill:
            # A cached final token may look like decode to SFA. Keep the
            # scheduler's prefill identity for slot writes and sampling.
            if span.token_count == 1 and not span.token_start:
                return None
            has_prefill = True
        elif span.token_count != 1 or not span.token_start:
            return None
        seen.add(span.request_id)
        tokens += span.token_count
    if not has_prefill:
        return None
    size = get_padded_size(sizes, tokens)
    # Only a batch of single-token rows containing a real continuation
    # may use the smallest bucket beyond the usual 2x padding limit.
    if size is None or (size > 2 * tokens and tokens != len(spans)):
        return None
    return size


@dataclass(frozen=True, slots=True)
class BreakableRegion:
    """Bind per-call model state outside recorded device computations."""

    bind: Callable[[LoopOp, int, torch.Tensor, torch.Tensor], AbstractContextManager[None]]
    min_breaks: Callable[[LoopOp, int], int]
    compute: Callable[[LoopOp, int, torch.Tensor, torch.Tensor], torch.Tensor]


def copy_static(dst: torch.Tensor, src: torch.Tensor) -> None:
    if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
        raise RuntimeError("Ascend stage graph input changed shape, dtype or device")
    if dst.data_ptr() != src.data_ptr() or dst.stride() != src.stride():
        dst.copy_(src)


@dataclass(slots=True)
class BreakableStage:
    """A single eagerly captured (op, depth, capacity) with stable device inputs."""

    wrapper: Any
    bind: Callable[[torch.Tensor, torch.Tensor], AbstractContextManager[None]]
    positions: torch.Tensor
    data: torch.Tensor
    descriptor: BatchDescriptor
    breaks: int
    segments: int
    replays: int = 0
    live_rows: int = 0

    @classmethod
    def capture(
        cls,
        config: VllmConfig,
        region: BreakableRegion,
        op: LoopOp,
        depth: int,
        positions: torch.Tensor,
        data: torch.Tensor,
        pool: Any,
    ) -> BreakableStage:
        # Import only for opted-in models. Ascend MRv2 has already installed its
        # NPU graph and weak-reference bindings in the worker.
        from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper

        compute = partial(region.compute, op, depth)
        bind = partial(region.bind, op, depth)
        wrapper = BreakableACLGraphWrapper(compute, config)
        wrapper.graph_pool = pool
        descriptor = BatchDescriptor(num_tokens=positions.shape[-1])
        context = get_forward_context()
        context.batch_descriptor = descriptor
        with bind(positions, data):
            wrapper(positions, data)
        entry = wrapper.entries.get(descriptor)
        capture = entry.capture if entry is not None else None
        if (
            capture is None
            or not capture.num_graphs
            or capture.num_eager_breaks < region.min_breaks(op, depth)
        ):
            # A monolithic graph would pin the warmup request's attention state.
            raise RuntimeError(f"Missing live attention breaks for {op.value}/{depth}")
        return cls(
            wrapper,
            bind,
            positions,
            data,
            descriptor,
            capture.num_eager_breaks,
            capture.num_graphs,
        )

    def replay(self, positions: torch.Tensor, data: torch.Tensor, live_rows: int) -> torch.Tensor:
        # The official wrapper otherwise captures on a cache miss. Never begin
        # a new collective capture after TP ranks have agreed on the inventory.
        entry = self.wrapper.entries.get(self.descriptor)
        if entry is None or entry.capture is None:
            raise RuntimeError("Breakable Ascend stage lost its capture")
        copy_static(self.positions, positions)
        copy_static(self.data, data)
        # Preserve MRv2's live metadata, slot mapping and padding mask. Its outer
        # descriptor is normally NONE because RLT owns the four stage dispatches.
        context = copy(get_forward_context())
        context.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
        context.batch_descriptor = self.descriptor
        with override_forward_context(context), self.bind(self.positions, self.data):
            output = self.wrapper(self.positions, self.data)
        self.replays += 1
        self.live_rows += live_rows
        return output
