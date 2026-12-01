"""A dispatch-local P/D view over the scheduler's authoritative ready spans."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm_rlt.core.loop import LoopOp
from vllm_rlt.core.state import _RequestState, _SpanProgress

if TYPE_CHECKING:
    from vllm_rlt.core.scheduler import LoopScheduler


@dataclass(slots=True)
class ReadyWork:
    """Candidate work before its entry KV has necessarily been reserved."""

    state: _RequestState
    progress: _SpanProgress | None
    op: LoopOp
    depth: int
    token_count: int
    prefill: bool
    rank: tuple[int, int]
    since: int

    @property
    def request_id(self) -> str:
        return self.state.request.request_id

    def request_order(self) -> tuple[tuple[int, int], float, int]:
        chunk = self.state.next_chunk_id if self.progress is None else self.progress.chunk_id
        return self.rank, self.state.request.arrival_time, chunk


CodaKey = tuple[int | None, int | None, bool]


def block_batch_key(item: ReadyWork) -> tuple[int, bool] | None:
    work = item.progress
    if work is None or work.block is None:
        return None
    # Draft and verification Coda use different samplers. Verification
    # graphs require uniform query widths and CORE terminal variants.
    if item.op is LoopOp.CODA:
        return item.token_count, work.draft_coda
    return item.token_count, item.depth + 1 == work.depth_limit


def coda_key(item: ReadyWork, draft: bool, *, unified: bool) -> CodaKey:
    # CORE and CODA block keys both carry their query width. The
    # successor's sampler can differ even for single-token speculation.
    block = block_batch_key(item)
    return (
        None if unified else item.depth,
        None if block is None else block[0],
        draft,
    )


def ordinary_decode(item: ReadyWork) -> bool:
    work = item.progress
    return (
        not item.prefill
        and item.token_count == 1
        and work is not None
        and not (work.adaptive or work.tentative or work.draft_coda)
        and work.block is None
    )


@dataclass(slots=True)
class QueueStats:
    ready_tokens: int = 0
    ready_slots: int = 0
    known_exit_tokens: int = 0
    known_exit_slots: int = 0
    oldest_ready_dispatch: int | None = None

    def add(self, item: ReadyWork, known_exit: bool) -> None:
        self.ready_tokens += item.token_count
        self.ready_slots += 1
        if known_exit:
            self.known_exit_tokens += item.token_count
            self.known_exit_slots += 1
        if self.oldest_ready_dispatch is None or item.since < self.oldest_ready_dispatch:
            self.oldest_ready_dispatch = item.since

    def combined(self, other: QueueStats) -> QueueStats:
        if not self.ready_slots:
            return other
        if not other.ready_slots:
            return self
        return QueueStats(
            self.ready_tokens + other.ready_tokens,
            self.ready_slots + other.ready_slots,
            self.known_exit_tokens + other.known_exit_tokens,
            self.known_exit_slots + other.known_exit_slots,
            # Nonempty queues have a recorded dispatch age.
            min(self.oldest_ready_dispatch, other.oldest_ready_dispatch),  # type: ignore[type-var]
        )


@dataclass(slots=True)
class PDQueue:
    prefill: list[ReadyWork] = field(default_factory=list)
    decode: list[ReadyWork] = field(default_factory=list)
    prefill_stats: QueueStats = field(default_factory=QueueStats)
    decode_stats: QueueStats = field(default_factory=QueueStats)
    ordered: list[ReadyWork] = field(default_factory=list)

    @property
    def stats(self) -> QueueStats:
        return self.prefill_stats.combined(self.decode_stats)

    def add(self, item: ReadyWork, known_exit: bool) -> None:
        items, stats = (
            (self.prefill, self.prefill_stats) if item.prefill else (self.decode, self.decode_stats)
        )
        items.append(item)
        self.ordered.append(item)
        stats.add(item, known_exit)


class ReadyQueueView:
    """Ordered dispatch-local views for stage packing and aging."""

    def __init__(self, scheduler: LoopScheduler, ready: list[ReadyWork]) -> None:
        self.prelude = PDQueue()
        self.core = [PDQueue() for _ in range(scheduler.layout.num_loops)]
        self.active_core_depths: list[PDQueue] = []
        self.coda = PDQueue()
        self.core_stats = QueueStats()
        self.core_work: list[ReadyWork] = []
        self.exits_by_coda = defaultdict(list)
        self.coda_by_key = defaultdict(list)
        self.coda_may_continue = False
        self._overdue = None
        base_age = scheduler.options.v1_aging_steps
        base_cutoff = scheduler._dispatch_step - base_age
        block_cutoff = base_cutoff
        if scheduler.speculative_tokens > 1:
            draft_stages = int(scheduler.layout.has_prelude) + 1 + int(scheduler.layout.has_coda)
            block_age = (
                base_age
                + draft_stages * (scheduler.speculative_tokens - 1)
                + (scheduler.layout.num_loops - 1)
            )
            block_cutoff = scheduler._dispatch_step - block_age
        # Insertion order breaks exact FCFS ties. Aging never reorders a queue.
        for item in sorted(ready, key=ReadyWork.request_order):
            work = item.progress
            known_exit = False
            if item.op is LoopOp.CORE:
                queue = self.core[item.depth]
                if not queue.ordered:
                    self.active_core_depths.append(queue)
                self.core_work.append(item)
                if work is not None:
                    draft = scheduler._proposes_draft(work)
                    known_exit = draft or (item.depth + 1 == work.depth_limit and not work.adaptive)
                    if known_exit:
                        key = coda_key(item, draft, unified=scheduler._unified_coda)
                        self.exits_by_coda[key].append(item)
                self.core_stats.add(item, known_exit)
            elif item.op is LoopOp.CODA:
                queue = self.coda
                assert work is not None
                key = coda_key(item, work.draft_coda, unified=scheduler._unified_coda)
                self.coda_by_key[key].append(item)
                if work.produces_token and work.block is None and not work.draft_coda:
                    self.coda_may_continue = True
            else:
                queue = self.prelude
            queue.add(item, known_exit)
            cutoff = base_cutoff if item.prefill else block_cutoff
            if item.since <= cutoff and (self._overdue is None or item.since < self._overdue.since):
                self._overdue = item

    def oldest_overdue_work(self) -> ReadyWork | None:
        return self._overdue

    @property
    def stats(self) -> QueueStats:
        return self.core_stats.combined(self.prelude.stats).combined(self.coda.stats)
