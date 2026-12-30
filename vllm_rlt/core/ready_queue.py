"""A dispatch-local P/D view over the scheduler's authoritative ready spans."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.v1.request import RequestStatus

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.core.state import _RequestState, _SpanProgress

if TYPE_CHECKING:
    from vllm_rlt.core.scheduler import LoopScheduler


@dataclass(slots=True)
class ReadyWork:
    """A reserved span or an entry eligible for KV reservation."""

    state: _RequestState
    progress: _SpanProgress | None
    op: LoopOp
    depth: int
    token_count: int
    prefill: bool
    priority_key: tuple[int, int]
    ready_since_dispatch: int

    @property
    def request_id(self) -> str:
        return self.state.request.request_id

    def request_sort_key(self) -> tuple[tuple[int, int], float, int]:
        chunk = self.state.next_chunk_id if self.progress is None else self.progress.chunk_id
        return self.priority_key, self.state.request.arrival_time, chunk


CodaKey = tuple[int | None, int | None, bool]


def block_batch_key(item: ReadyWork, *, merge_core: bool = False) -> tuple[int, bool] | None:
    work = item.progress
    if work is None or work.speculative_block is None:
        return None
    if merge_core and item.op is LoopOp.CORE:
        # Merge depth-0 draft rows with ordinary decode, and terminal/continuing verify CORE.
        if item.depth == 0 and item.token_count == 1:
            return None
        return item.token_count, False
    # Draft and verification Coda use different samplers. Verification
    # graphs require uniform query widths and CORE terminal variants.
    if item.op is LoopOp.CODA:
        return item.token_count, work.draft_coda
    return item.token_count, item.depth + 1 == work.depth_limit


def coda_key(item: ReadyWork, draft: bool, *, unified: bool) -> CodaKey:
    # The successor's sampler can differ even for single-token speculation.
    work = item.progress
    return (
        None if unified else item.depth,
        item.token_count if work is not None and work.speculative_block is not None else None,
        draft,
    )


def is_ordinary_decode(item: ReadyWork) -> bool:
    work = item.progress
    return (
        not item.prefill
        and item.token_count == 1
        and work is not None
        and not (work.adaptive or work.tentative or work.draft_coda)
        and work.speculative_block is None
    )


def is_optimistic_adaptive_decode(item: ReadyWork) -> bool:
    work = item.progress
    return (
        not item.prefill
        and work is not None
        and work.adaptive
        and work.completed_depth < item.depth - 1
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


@dataclass(slots=True)
class PrefillDecodeQueue:
    prefill: list[ReadyWork] = field(default_factory=list)
    decode: list[ReadyWork] = field(default_factory=list)
    prefill_stats: QueueStats = field(default_factory=QueueStats)
    decode_stats: QueueStats = field(default_factory=QueueStats)
    ordered_work: list[ReadyWork] = field(default_factory=list)

    @property
    def num_ready_tokens(self) -> int:
        return self.prefill_stats.num_ready_tokens + self.decode_stats.num_ready_tokens

    @property
    def stats(self) -> QueueStats:
        return self.prefill_stats.combined(self.decode_stats)

    def add(self, item: ReadyWork) -> None:
        if item.prefill:
            self.prefill.append(item)
            stats = self.prefill_stats
        else:
            self.decode.append(item)
            stats = self.decode_stats
        self.ordered_work.append(item)
        stats.num_ready_tokens += item.token_count
        stats.num_ready_spans += 1
        if (
            stats.oldest_ready_dispatch is None
            or item.ready_since_dispatch < stats.oldest_ready_dispatch
        ):
            stats.oldest_ready_dispatch = item.ready_since_dispatch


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

    def add(self, item: ReadyWork, scheduler: LoopScheduler, *, prio_policy: bool) -> None:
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
            if item.state.request.status == RequestStatus.RUNNING:
                self.has_running_prefill = True
            else:
                self.waiting_prefill_tokens += item.token_count
            return
        if scheduler._is_speculative_block_work(item):
            if prio_policy and self.highest_block_priority is None:
                self.highest_block_priority = item.priority_key
            return
        if item.token_count != 1:
            self.has_multi_token_decode = True
            return
        work = item.progress
        limit, adaptive = (
            scheduler._decode_limits(item.state.request)
            if work is None
            else (work.depth_limit, work.adaptive)
        )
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


def is_aging_eligible(
    item: ReadyWork,
    *,
    prefill_cutoff: int,
    decode_cutoff: int,
    core_fcfs: bool,
    fcfs_entries: bool,
) -> bool:
    """Return whether `item` qualifies for anti-starvation aging under FCFS rules."""
    cutoff = prefill_cutoff if item.prefill else decode_cutoff
    return (
        item.ready_since_dispatch <= cutoff
        and not fcfs_entries
        and (not core_fcfs or item.state.request.status == RequestStatus.RUNNING)
    )


class ReadyQueueView:
    """Ordered dispatch-local views for stage packing and aging."""

    def __init__(self, scheduler: LoopScheduler, ready: list[ReadyWork]) -> None:
        self_speculation = scheduler.self_speculation
        build_coda_exits = scheduler.layout.has_coda and scheduler.options.scheduler_enable_merge
        self.prelude = PrefillDecodeQueue()
        self.core_by_depth = [PrefillDecodeQueue() for _ in range(scheduler.layout.num_loops)]
        self.nonempty_core_queues: list[PrefillDecodeQueue] = []
        self.coda = PrefillDecodeQueue()
        self.core_stats = QueueStats()
        self.ready_core_work: list[ReadyWork] = []
        self.exits_by_coda: dict[CodaKey, list[ReadyWork]] = {}
        self.coda_by_key: dict[CodaKey, list[ReadyWork]] = {}
        self.coda_may_continue = False
        self._overdue: ReadyWork | None = None
        self.aged_counts_by_op: dict[LoopOp, int] = {}
        self.aged_waiting_prefill: ReadyWork | None = None
        packed_summary = (
            PackedCoreSummary()
            if scheduler._packed_cross_depth_decode
            and scheduler.options.scheduler_enable_cross_depth
            else None
        )
        self.packed_core_summary: PackedCoreSummary | None = packed_summary
        prio_policy = scheduler._priority_policy
        base_cutoff, block_cutoff = scheduler.aging_cutoffs()
        fcfs_entries = scheduler._core_fcfs and all(item.progress is None for item in ready)
        if scheduler._core_fcfs:
            # Native FCFS services running requests before
            # admitting waiters, including a running request's next prefill chunk.
            ready = sorted(
                ready,
                key=lambda item: (
                    item.state.request.status != RequestStatus.RUNNING,
                    item.request_sort_key(),
                ),
            )
        else:
            ready = sorted(ready, key=ReadyWork.request_sort_key)
        for item in ready:
            work = item.progress
            if item.op is LoopOp.CORE:
                queue = self.core_by_depth[item.depth]
                if not queue.ordered_work:
                    self.nonempty_core_queues.append(queue)
                self.ready_core_work.append(item)
                if packed_summary is not None:
                    packed_summary.add(item, scheduler, prio_policy=prio_policy)
                if build_coda_exits and work is not None:
                    draft = self_speculation and scheduler._proposes_standalone_draft(
                        item.state.request, work
                    )
                    if draft or (
                        item.depth + 1 == work.depth_limit
                        and not work.adaptive
                        and not work.draft_eligible
                    ):
                        key = coda_key(item, draft, unified=scheduler._unified_coda)
                        self.exits_by_coda.setdefault(key, []).append(item)
            elif item.op is LoopOp.CODA:
                queue = self.coda
                assert work is not None
                key = coda_key(item, work.draft_coda, unified=scheduler._unified_coda)
                self.coda_by_key.setdefault(key, []).append(item)
                if work.produces_token and work.speculative_block is None and not work.draft_coda:
                    self.coda_may_continue = True
            else:
                queue = self.prelude
            queue.add(item)
            if is_aging_eligible(
                item,
                prefill_cutoff=base_cutoff,
                decode_cutoff=block_cutoff,
                core_fcfs=scheduler._core_fcfs,
                fcfs_entries=fcfs_entries,
            ):
                self._overdue = _older(self._overdue, item)
                self.aged_counts_by_op[item.op] = self.aged_counts_by_op.get(item.op, 0) + 1
            cutoff = base_cutoff if item.prefill else block_cutoff
            if (
                item.ready_since_dispatch <= cutoff
                and item.op is LoopOp.CORE
                and item.prefill
                and item.state.request.status != RequestStatus.RUNNING
            ):
                self.aged_waiting_prefill = _older(self.aged_waiting_prefill, item)

        for queue in self.nonempty_core_queues:
            self.core_stats = self.core_stats.combined(queue.stats)

    def aged_vote(self) -> tuple[LoopOp | None, int]:
        """Return `(oldest_aged_op, count_in_that_op)` collected during queue construction."""
        overdue = self._overdue
        if overdue is None:
            return None, 0
        return overdue.op, self.aged_counts_by_op[overdue.op]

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
