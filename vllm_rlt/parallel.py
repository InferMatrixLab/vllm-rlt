"""Operation agreement for data-parallel loop steps."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch

from vllm_rlt.core.loop_types import LoopOp

_LOOP_OPS: tuple[LoopOp, LoopOp, LoopOp] = (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CODA)
_OP_INDEX: dict[LoopOp, int] = {op: idx for idx, op in enumerate(_LOOP_OPS)}
_UNNEGOTIATED = object()


def validate_dp_parallel_config(parallel: Any) -> None:
    """Reject DP-incompatible parallel modes before engine/worker startup."""
    if parallel is None or getattr(parallel, "data_parallel_size", 1) <= 1:
        return
    unsupported: list[str] = []
    if getattr(parallel, "enable_fault_tolerance", False):
        unsupported.append("enable_fault_tolerance")
    if getattr(parallel, "enable_elastic_ep", False):
        unsupported.append("enable_elastic_ep")
    if getattr(parallel, "enable_dbo", False):
        unsupported.append("enable_dbo")
    if (getattr(parallel, "ubatch_size", None) or 0) > 1:
        unsupported.append("ubatch_size > 1")
    if getattr(parallel, "data_parallel_external_lb", False):
        unsupported.append("data_parallel_external_lb")
    if getattr(parallel, "data_parallel_hybrid_lb", False):
        unsupported.append("data_parallel_hybrid_lb")
    if getattr(parallel, "prefill_context_parallel_size", 1) != 1:
        unsupported.append("prefill_context_parallel_size > 1")
    if getattr(parallel, "decode_context_parallel_size", 1) != 1:
        unsupported.append("decode_context_parallel_size > 1")
    if unsupported:
        raise ValueError("vLLM-RLT DP stage lockstep does not support " + ", ".join(unsupported))


@dataclass(frozen=True, slots=True)
class DummyLoopStep:
    op: LoopOp
    rows: int

    def __post_init__(self) -> None:
        if self.rows < 1:
            raise ValueError("a dummy loop step requires at least one row")


def choose_op(proposals: Iterable[tuple[LoopOp, int]]) -> LoopOp | None:
    """Choose among rank proposals, breaking ties in Prelude/Core/Coda order."""
    counts = dict.fromkeys(LoopOp, 0)
    for op, rows in proposals:
        if rows < 0:
            raise ValueError("a rank proposal cannot have a negative row count")
        counts[op] += rows
    chosen = max(counts, key=counts.__getitem__)
    return chosen if counts[chosen] else None


def dummy_for_idle_rank(
    op: LoopOp | None, ready_rows: int, padded_rows: int
) -> DummyLoopStep | None:
    """Describe the agreed op on a rank that has no rows for it."""
    if op is None or ready_rows:
        return None
    return DummyLoopStep(op, padded_rows)


def _default_dp_cpu_all_reduce(tensor: torch.Tensor) -> None:
    from vllm.distributed.parallel_state import get_dp_group
    from vllm.v1.worker.dp_utils import should_skip_dp_coordination

    if should_skip_dp_coordination():
        return
    get_dp_group().cpu_all_reduce_(tensor)


class DPStageCoordinator:
    """Coordinate a single global `LoopOp` across DP ranks via a CPU collective.

    Each active DP step runs one 6-element int32 CPU all-reduce:
      - slots `[0..2]`: aged work weights for `(PRELUDE, CORE, CODA)` (anti-starvation)
      - slots `[3..5]`: normal preferred work weights for `(PRELUDE, CORE, CODA)`

    An active rank enters `negotiate_op()` from `LoopScheduler.schedule()`.
    If the agreed `chosen_op` leaves this rank with zero runnable spans, the
    scheduler records `pending_dummy_op = chosen_op` and returns an empty
    `LoopSchedulerOutput`; `DPEngineCoreProc` then calls `execute_dummy_batch()`,
    which consumes `pending_dummy_op` without issuing a second collective.
    An idle rank that skipped `schedule()` calls `take_or_negotiate_dummy_op()`
    directly from `execute_dummy_batch()`, participating with all-zero votes.
    """

    def __init__(
        self,
        dp_rank: int,
        dp_size: int,
        *,
        all_reduce_fn: Callable[[torch.Tensor], None] | None = None,
    ) -> None:
        if dp_size < 2:
            raise ValueError(f"DPStageCoordinator requires dp_size >= 2, got {dp_size}")
        if not 0 <= dp_rank < dp_size:
            raise ValueError(f"dp_rank {dp_rank} out of range for dp_size {dp_size}")
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self._all_reduce = all_reduce_fn or _default_dp_cpu_all_reduce
        self._vote_buf = torch.zeros(6, dtype=torch.int32, device="cpu")
        self._pending_dummy_op: LoopOp | None | object = _UNNEGOTIATED
        self._stalled_ops: set[LoopOp] = set()

    @property
    def pending_dummy_op(self) -> LoopOp | None:
        return self._pending_dummy_op if isinstance(self._pending_dummy_op, LoopOp) else None

    @property
    def stalled_ops(self) -> frozenset[LoopOp]:
        return frozenset(self._stalled_ops)

    def is_op_stalled(self, op: LoopOp) -> bool:
        return op in self._stalled_ops

    def mark_stalled_op(self, op: LoopOp) -> None:
        self._stalled_ops.add(op)

    def clear_stalled_ops(self) -> None:
        self._stalled_ops.clear()

    def reset(self) -> None:
        """Reset per-wave DP coordination state (e.g. on pause/resume)."""
        self._pending_dummy_op = _UNNEGOTIATED
        self._stalled_ops.clear()

    def set_all_reduce(self, all_reduce_fn: Callable[[torch.Tensor], None]) -> None:
        """Bind the CPU all-reduce transport (e.g. `DPEngineCoreProc.dp_group`)."""
        self._all_reduce = all_reduce_fn

    def negotiate_op(
        self,
        preferred_op: LoopOp | None,
        weight: int,
        *,
        aged_op: LoopOp | None = None,
        aged_weight: int = 0,
    ) -> LoopOp | None:
        if weight < 0 or aged_weight < 0:
            raise ValueError("DP stage proposal weights must be non-negative")
        buf = self._vote_buf
        buf.zero_()
        if aged_op is not None and aged_weight > 0:
            buf[_OP_INDEX[aged_op]] = aged_weight
        if preferred_op is not None and weight > 0:
            buf[3 + _OP_INDEX[preferred_op]] = weight
        self._all_reduce(buf)
        aged_votes = buf[:3].tolist()
        if any(aged_votes):
            return choose_op(zip(_LOOP_OPS, aged_votes, strict=True))
        pref_votes = buf[3:].tolist()
        return choose_op(zip(_LOOP_OPS, pref_votes, strict=True))

    def set_pending_dummy_op(self, op: LoopOp) -> None:
        if self._pending_dummy_op is not _UNNEGOTIATED:
            raise RuntimeError(
                f"DPStageCoordinator already has pending dummy op {self._pending_dummy_op!r} "
                f"before setting {op!r}"
            )
        self._pending_dummy_op = op

    def set_negotiated_empty(self) -> None:
        """Record that this step already negotiated an empty global op (`None`)."""
        if self._pending_dummy_op is not _UNNEGOTIATED:
            raise RuntimeError(
                f"DPStageCoordinator already has pending dummy state {self._pending_dummy_op!r} "
                "before recording an empty negotiation"
            )
        self._pending_dummy_op = None

    def clear_negotiated_empty(self) -> None:
        """Clear an unconsumed empty-negotiation marker before a fresh schedule step."""
        if self._pending_dummy_op is None:
            self._pending_dummy_op = _UNNEGOTIATED

    def take_or_negotiate_dummy_op(self) -> LoopOp | None:
        if self._pending_dummy_op is not _UNNEGOTIATED:
            op = self._pending_dummy_op
            self._pending_dummy_op = _UNNEGOTIATED
            return op if isinstance(op, LoopOp) else None
        return self.negotiate_op(None, 0)
