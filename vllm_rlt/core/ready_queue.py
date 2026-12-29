"""A dispatch-local P/D view over the scheduler's authoritative ready spans."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from vllm_rlt.core.loop_types import LoopOp


class DispatchContext(NamedTuple):
    """Read-only per-dispatch scheduling parameters and limits."""

    num_loops: int
    has_coda: bool
    variable_depth: bool
    max_num_tokens: int
    max_num_spans: int
    prefill_chunk_size: int
    prefill_capacity: int
    num_dispatches: int
    base_aging_steps: int
    base_aging_cutoff: int
    block_aging_cutoff: int
    priority_policy: bool
    core_fcfs: bool
    block_verification_enabled: bool
    piggyback_draft_coda: bool
    mixed_prefill_core: bool
    packed_cross_depth_decode: bool
    optimistic_adaptive_enabled: bool
    coda_merge_enabled: bool
    has_inflight_prefill: bool
    piggyback_bus_available: bool
    prefill_chunk_alignment: int = 1


class ReadyWork(NamedTuple):
    """Read-only snapshot of a reserved span or an entry eligible for KV reservation."""

    request_id: str
    op: LoopOp
    depth: int
    token_count: int
    prefill: bool
    priority_key: tuple[int, int]
    ready_since_dispatch: int
    arrival_time: float
    chunk_id: int
    token_start: int
    running: bool
    reserved: bool
    depth_limit: int
    adaptive: bool = False
    completed_depth: int = -1
    produces_token: bool = False
    draft_eligible: bool = False
    draft_coda: bool = False
    in_speculative_block: bool = False
    is_head_span: bool = False
    proposes_standalone_draft: bool = False
    can_enter_core0: bool = False
    continues_to_prelude: bool = False
    waiter_chunk: int = 0
    prefill_tail: tuple[int, int, int, int] | None = None
    prefill_clip: tuple[int, int] | None = None

    def request_sort_key(self) -> tuple[tuple[int, int], float, int]:
        return self.priority_key, self.arrival_time, self.chunk_id


def align_prefill_tokens(
    start: int,
    num_tokens: int,
    budget: int,
    prefill_chunk_size: int,
    alignment: int,
) -> int:
    count = min(budget, prefill_chunk_size, num_tokens - start)
    if alignment == 1 or start + count == num_tokens:
        return count
    end = (start + count) // alignment * alignment
    if end == num_tokens - 1:
        end -= alignment
    return max(0, end - start)


CodaKey = tuple[int | None, bool]


def block_batch_key(item: ReadyWork, *, merge_core: bool = False) -> tuple[int, bool] | None:
    if not (item.reserved and item.in_speculative_block):
        return None
    if merge_core and item.op is LoopOp.CORE:
        # Merge depth-0 draft rows with ordinary decode, and terminal/continuing verify CORE.
        if item.depth == 0 and item.token_count == 1:
            return None
        return item.token_count, False
    # Draft and verification Coda use different samplers. Verification
    # graphs require uniform query widths and CORE terminal variants.
    if item.op is LoopOp.CODA:
        return item.token_count, item.draft_coda
    return item.token_count, item.depth + 1 == item.depth_limit


def coda_key(item: ReadyWork, draft: bool) -> CodaKey:
    # The successor's sampler can differ even for single-token speculation.
    return (item.token_count if item.reserved and item.in_speculative_block else None, draft)


def is_ordinary_decode(item: ReadyWork) -> bool:
    return (
        not item.prefill
        and item.token_count == 1
        and item.reserved
        and not (item.adaptive or item.draft_coda or item.in_speculative_block)
    )


def is_optimistic_adaptive_decode(item: ReadyWork) -> bool:
    return (
        not item.prefill
        and item.reserved
        and item.adaptive
        and item.completed_depth < item.depth - 1
    )


@dataclass(slots=True)
class QueueStats:
    num_ready_tokens: int = 0
    num_ready_spans: int = 0
    oldest_ready_dispatch: int | None = None

    def combined(self, other: QueueStats) -> QueueStats:
        if not self.num_ready_spans:
            return other
        if not other.num_ready_spans:
            return self
        return QueueStats(
            self.num_ready_tokens + other.num_ready_tokens,
            self.num_ready_spans + other.num_ready_spans,
            # Nonempty queues have a recorded dispatch age.
            min(self.oldest_ready_dispatch, other.oldest_ready_dispatch),  # type: ignore[type-var]
        )


class PrefillDecodeQueue:
    __slots__ = (
        "prefill",
        "decode",
        "ordered_work",
        "prefill_tokens",
        "prefill_spans",
        "prefill_oldest",
        "decode_tokens",
        "decode_spans",
        "decode_oldest",
    )

    def __init__(self) -> None:
        self.prefill: list[ReadyWork] = []
        self.decode: list[ReadyWork] = []
        self.ordered_work: list[ReadyWork] = []
        self.prefill_tokens = 0
        self.prefill_spans = 0
        self.prefill_oldest: int | None = None
        self.decode_tokens = 0
        self.decode_spans = 0
        self.decode_oldest: int | None = None

    @property
    def num_ready_tokens(self) -> int:
        return self.prefill_tokens + self.decode_tokens

    @property
    def prefill_stats(self) -> QueueStats:
        return QueueStats(self.prefill_tokens, self.prefill_spans, self.prefill_oldest)

    @property
    def decode_stats(self) -> QueueStats:
        return QueueStats(self.decode_tokens, self.decode_spans, self.decode_oldest)

    @property
    def stats(self) -> QueueStats:
        spans = self.prefill_spans + self.decode_spans
        if not spans:
            return QueueStats()
        if not self.prefill_spans:
            oldest = self.decode_oldest
        elif not self.decode_spans:
            oldest = self.prefill_oldest
        else:
            # Both partitions are nonempty so both oldest dispatches are recorded.
            oldest = min(self.prefill_oldest, self.decode_oldest)  # type: ignore[type-var]
        return QueueStats(self.prefill_tokens + self.decode_tokens, spans, oldest)

    def add(self, item: ReadyWork) -> None:
        self.ordered_work.append(item)
        age = item.ready_since_dispatch
        if item.prefill:
            self.prefill.append(item)
            self.prefill_tokens += item.token_count
            self.prefill_spans += 1
            if self.prefill_oldest is None or age < self.prefill_oldest:
                self.prefill_oldest = age
        else:
            self.decode.append(item)
            self.decode_tokens += item.token_count
            self.decode_spans += 1
            if self.decode_oldest is None or age < self.decode_oldest:
                self.decode_oldest = age


def _older(current: ReadyWork | None, item: ReadyWork) -> ReadyWork:
    if current is None or item.ready_since_dispatch < current.ready_since_dispatch:
        return item
    return current


@dataclass(slots=True)
class PackedCoreSummary:
    """Single-pass CORE summary for packed cross-depth decode planning."""

    highest_prefill_priority: tuple[int, int] | None = None
    highest_block_priority: tuple[int, int] | None = None
    highest_decode_priority: tuple[int, int] | None = None
    has_running_prefill: bool = False
    waiting_prefill_tokens: int = 0
    has_multi_token_decode: bool = False
    all_decode_depths: set[int] = field(default_factory=set)
    all_decode_limits: set[int] = field(default_factory=set)
    all_decode_adaptive: bool = False
    eligible_decode_count: int = 0
    eligible_decode_depths: set[int] = field(default_factory=set)
    eligible_decode_limits: set[int] = field(default_factory=set)
    eligible_decode_adaptive: bool = False

    def add(
        self,
        item: ReadyWork,
        *,
        prio_policy: bool,
        block_verification_enabled: bool,
    ) -> None:
        """Accumulate one CORE item (priority_key-ordered when prio_policy is True)."""
        if item.prefill:
            if prio_policy:
                if self.highest_prefill_priority is None:
                    self.highest_prefill_priority = item.priority_key
                if (
                    self.highest_decode_priority is not None
                    and item.priority_key > self.highest_decode_priority
                ):
                    return
            if item.running:
                self.has_running_prefill = True
            else:
                self.waiting_prefill_tokens += item.token_count
            return
        if block_verification_enabled and item.in_speculative_block:
            if prio_policy and self.highest_block_priority is None:
                self.highest_block_priority = item.priority_key
            return
        if item.token_count != 1:
            self.has_multi_token_decode = True
            return
        limit, adaptive = item.depth_limit, item.adaptive
        if prio_policy:
            if self.highest_decode_priority is None:
                self.highest_decode_priority = item.priority_key
            self.all_decode_depths.add(item.depth)
            self.all_decode_limits.add(limit)
            self.all_decode_adaptive |= adaptive
            max_prio = self.highest_prefill_priority
            if self.highest_block_priority is not None and (
                max_prio is None or self.highest_block_priority < max_prio
            ):
                max_prio = self.highest_block_priority
            if max_prio is not None and item.priority_key > max_prio:
                return
        self.eligible_decode_count += 1
        self.eligible_decode_depths.add(item.depth)
        self.eligible_decode_limits.add(limit)
        self.eligible_decode_adaptive |= adaptive


class ReadyQueueView:
    """Ordered dispatch-local views for stage packing and aging."""

    __slots__ = (
        "prelude",
        "core_by_depth",
        "nonempty_core_queues",
        "coda",
        "core_tokens",
        "core_spans",
        "core_oldest",
        "ready_core_work",
        "exits_by_coda",
        "coda_by_key",
        "coda_may_continue",
        "_overdue",
        "aged_waiting_prefill",
        "packed_core_summary",
    )

    def __init__(self, context: DispatchContext, ready: Sequence[ReadyWork]) -> None:
        build_coda_exits = context.coda_merge_enabled
        self.prelude = PrefillDecodeQueue()
        self.core_by_depth = [PrefillDecodeQueue() for _ in range(context.num_loops)]
        self.nonempty_core_queues: list[PrefillDecodeQueue] = []
        self.coda = PrefillDecodeQueue()
        core_tokens = 0
        core_spans = 0
        core_oldest: int | None = None
        self.ready_core_work: list[ReadyWork] = []
        self.exits_by_coda: dict[CodaKey, list[ReadyWork]] = {}
        self.coda_by_key: dict[CodaKey, list[ReadyWork]] = {}
        self.coda_may_continue = False
        self._overdue: ReadyWork | None = None
        self.aged_waiting_prefill: ReadyWork | None = None
        packed_summary = PackedCoreSummary() if context.packed_cross_depth_decode else None
        self.packed_core_summary: PackedCoreSummary | None = packed_summary
        prio_policy = context.priority_policy
        block_verification = context.block_verification_enabled
        base_cutoff = context.base_aging_cutoff
        block_cutoff = context.block_aging_cutoff
        core_fcfs = context.core_fcfs
        fcfs_entries = core_fcfs and all(not item.reserved for item in ready)
        if len(ready) > 1:
            if core_fcfs:
                # Native FCFS services running requests before
                # admitting waiters, including a running request's next prefill chunk.
                ready = sorted(
                    ready,
                    key=lambda item: (not item.running, item.request_sort_key()),
                )
            else:
                ready = sorted(ready, key=ReadyWork.request_sort_key)
        for item in ready:
            op = item.op
            if op is LoopOp.CORE:
                queue = self.core_by_depth[item.depth]
                if not queue.ordered_work:
                    self.nonempty_core_queues.append(queue)
                self.ready_core_work.append(item)
                core_tokens += item.token_count
                core_spans += 1
                if core_oldest is None or item.ready_since_dispatch < core_oldest:
                    core_oldest = item.ready_since_dispatch
                if packed_summary is not None:
                    packed_summary.add(
                        item,
                        prio_policy=prio_policy,
                        block_verification_enabled=block_verification,
                    )
                if build_coda_exits and item.reserved:
                    draft = item.proposes_standalone_draft
                    if draft or (
                        item.depth + 1 == item.depth_limit
                        and not item.adaptive
                        and not item.draft_eligible
                    ):
                        key = coda_key(item, draft)
                        self.exits_by_coda.setdefault(key, []).append(item)
            elif op is LoopOp.CODA:
                queue = self.coda
                key = coda_key(item, item.draft_coda)
                self.coda_by_key.setdefault(key, []).append(item)
                if item.produces_token and not item.in_speculative_block and not item.draft_coda:
                    self.coda_may_continue = True
            else:
                queue = self.prelude
            queue.add(item)
            cutoff = base_cutoff if item.prefill else block_cutoff
            if item.ready_since_dispatch <= cutoff:
                # Ouro FCFS ages only work already admitted to KV.
                if not fcfs_entries and (not core_fcfs or item.running):
                    self._overdue = _older(self._overdue, item)
                if op is LoopOp.CORE and item.prefill and not item.running:
                    self.aged_waiting_prefill = _older(self.aged_waiting_prefill, item)
        self.core_tokens = core_tokens
        self.core_spans = core_spans
        self.core_oldest = core_oldest

    @property
    def core_stats(self) -> QueueStats:
        return QueueStats(self.core_tokens, self.core_spans, self.core_oldest)

    def aging_candidates(self, *, promote_waiter: bool = False) -> tuple[ReadyWork, ...]:
        overdue = self._overdue
        waiter = self.aged_waiting_prefill if promote_waiter else None
        if waiter is None or waiter is overdue:
            return () if overdue is None else (overdue,)
        if overdue is None:
            return (waiter,)
        if waiter.ready_since_dispatch < overdue.ready_since_dispatch:
            return (waiter, overdue)
        return (overdue, waiter)

    @property
    def stats(self) -> QueueStats:
        return self.core_stats.combined(self.prelude.stats).combined(self.coda.stats)
