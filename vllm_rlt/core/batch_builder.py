"""Build and validate loop batches without consuming work or reserving KV."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import chain
from typing import TYPE_CHECKING

from vllm.v1.request import RequestStatus

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.core.ready_queue import (
    CodaKey,
    ReadyQueueView,
    ReadyWork,
    block_batch_key,
    coda_key,
    is_ordinary_decode,
)
from vllm_rlt.core.scheduling_policy import (
    FALLBACK_OPS,
    ScheduleOp,
    estimate_batches,
    estimate_dispatches_saved,
    is_full,
)

if TYPE_CHECKING:
    from vllm_rlt.core.scheduler import LoopScheduler
    from vllm_rlt.core.state import _SpanProgress


@dataclass(slots=True)
class BatchCandidate:
    batch_work: list[ReadyWork]
    # For a merge, retain the ready side of the proposed successor dispatch.
    merge_target: list[ReadyWork] = field(default_factory=list)
    required_work: ReadyWork | None = None
    coda_step_limit: int = 1
    require_prefill: bool = False


def total_tokens(items: Iterable[ReadyWork]) -> int:
    return sum(item.token_count for item in items)


class LoopBatchBuilder:
    """Propose ordered dispatches against one view of the ready queues."""

    def __init__(
        self, scheduler: LoopScheduler, queues: ReadyQueueView, prefill_capacity: int
    ) -> None:
        self.scheduler = scheduler
        self.queues = queues
        self.config = scheduler.options
        self.max_num_tokens = scheduler.max_num_scheduled_tokens
        self.max_num_spans = scheduler.max_num_seqs
        self.prefill_capacity = prefill_capacity
        (
            self.ouro_packed_decode,
            self.ouro_prefer_prefill,
            self.ouro_defer_waiters,
            self.ouro_aged_waiter,
            self.ouro_max_decode_priority,
            self.ouro_min_priority,
        ) = self._analyze_ouro_decode()
        self.allow_cross_depth = self.config.scheduler_enable_cross_depth and (
            scheduler._mixed_prefill_core or scheduler.decode_pipeline or self.ouro_packed_decode
        )
        self.allow_cross_depth_best_effort = (
            self.allow_cross_depth and self.config.scheduler_enable_full_core
        )

    def _analyze_ouro_decode(
        self,
    ) -> tuple[bool, bool, bool, ReadyWork | None, tuple[int, int] | None, tuple[int, int] | None]:
        if not (
            self.scheduler._packed_cross_depth_decode and self.config.scheduler_enable_cross_depth
        ):
            return False, False, False, None, None, None
        work = self.queues.ready_core_work
        prio_policy = self.scheduler._priority_policy
        min_prefill_prio = (
            min((item.priority_key for item in work if item.prefill), default=None)
            if prio_policy
            else None
        )
        top_decode_prio = (
            min((item.priority_key for item in work if not item.prefill), default=None)
            if prio_policy
            else None
        )
        has_running_prefill = False
        waiting_prefill_items: list[ReadyWork] = []
        waiting_prefill_tokens = 0
        aged_waiter: ReadyWork | None = None
        aging_cutoff = self.scheduler._num_dispatches - self.config.scheduler_aging_steps
        all_depths: set[int] = set()
        all_limits: set[int] = set()
        all_adaptive = False
        decode_depths: set[int] = set()
        decode_limits: set[int] = set()
        has_adaptive = False
        for item in work:
            if item.prefill:
                lower_prio = top_decode_prio is not None and item.priority_key > top_decode_prio
                if item.state.request.status == RequestStatus.RUNNING:
                    if not lower_prio:
                        has_running_prefill = True
                else:
                    if not lower_prio:
                        waiting_prefill_items.append(item)
                        waiting_prefill_tokens += item.token_count
                    if item.ready_since_dispatch <= aging_cutoff and (
                        aged_waiter is None
                        or item.ready_since_dispatch < aged_waiter.ready_since_dispatch
                    ):
                        aged_waiter = item
                continue
            if item.token_count != 1:
                return False, False, False, None, None, None
            progress = item.progress
            limit, adaptive = (
                self.scheduler._decode_limits(item.state.request)
                if progress is None
                else (progress.depth_limit, progress.adaptive)
            )
            all_depths.add(item.depth)
            all_limits.add(limit)
            all_adaptive |= adaptive
            if min_prefill_prio is not None and item.priority_key > min_prefill_prio:
                continue
            decode_depths.add(item.depth)
            has_adaptive |= adaptive
            decode_limits.add(limit)
        min_prio = (
            min(p for p in (min_prefill_prio, top_decode_prio) if p is not None)
            if prio_policy and (min_prefill_prio is not None or top_decode_prio is not None)
            else None
        )
        # Do not force-age a waiting prompt while running prefills already own the
        # prefill pipeline or while in-flight prefill spans saturate the prefill window.
        if aged_waiter is not None:
            waiter_req = aged_waiter.state.request
            waiter_chunk = min(
                self.scheduler.prefill_chunk_size,
                max(1, waiter_req.num_tokens - waiter_req.num_computed_tokens),
            )
            if has_running_prefill or (
                self.scheduler._num_active_prefill_spans > 0
                and self.prefill_capacity < waiter_chunk
            ):
                aged_waiter = None

        is_hetero = has_adaptive or len(decode_limits) > 1
        packed_decode = len(decode_depths) >= 2 and is_hetero
        has_inflight_prefill = self.scheduler._num_active_prefill_spans > 0
        full_target = (
            self.max_num_tokens
            if has_inflight_prefill
            else min(self.max_num_tokens, self.prefill_capacity)
        )
        window_clipped = (
            has_inflight_prefill
            and bool(waiting_prefill_items)
            and not has_running_prefill
            and aged_waiter is None
            and all(
                self.prefill_capacity
                < min(
                    self.scheduler.prefill_chunk_size,
                    max(
                        1,
                        item.state.request.num_tokens - item.state.request.num_computed_tokens,
                    ),
                )
                for item in waiting_prefill_items
            )
        )
        should_defer = window_clipped and is_hetero and bool(decode_depths)
        if (
            not should_defer
            and is_hetero
            and (
                packed_decode
                or (len(decode_depths) == 1 and len(decode_limits) > 1 and not has_adaptive)
            )
            and waiting_prefill_items
            and not has_running_prefill
            and aged_waiter is None
            and waiting_prefill_tokens < full_target
        ):
            oldest_ready = min(item.ready_since_dispatch for item in waiting_prefill_items)
            remaining_age = max(
                1,
                oldest_ready + self.config.scheduler_aging_steps - self.scheduler._num_dispatches,
            )
            horizon = min(remaining_age, 2 * self.scheduler.layout.num_loops)
            avg_waiter_tokens = max(1, waiting_prefill_tokens // len(waiting_prefill_items))
            max_waiter_prio = (
                min(item.state.request.priority for item in waiting_prefill_items)
                if prio_policy
                else None
            )
            inc_slots, next_waiter_tokens = self.scheduler.predict_incoming_waiter_work(
                avg_waiter_tokens, horizon, max_priority=max_waiter_prio
            )
            if (
                inc_slots > 0
                and estimate_dispatches_saved(
                    waiting_prefill_tokens,
                    len(waiting_prefill_items),
                    next_waiter_tokens,
                    1,
                    self.max_num_tokens,
                    self.max_num_spans,
                )
                > 0
            ):
                should_defer = True

        if not packed_decode:
            has_mixed_decodes = len(all_depths) >= 2 and (all_adaptive or len(all_limits) > 1)
            fallback_prio = min_prio if has_mixed_decodes and min_prefill_prio is not None else None
            return False, False, should_defer, None, None, fallback_prio
        prefer_prefill = (
            has_running_prefill
            or aged_waiter is not None
            or (waiting_prefill_tokens > 0 and not should_defer)
        )
        return True, prefer_prefill, False, aged_waiter, min_prefill_prio, min_prio

    def is_batch_full(self, work: Sequence[ReadyWork]) -> bool:
        return is_full(total_tokens(work), len(work), self.max_num_tokens, self.max_num_spans)

    @cached_property
    def core_groups(self) -> list[list[ReadyWork]]:
        groups: Iterable[list[ReadyWork]]
        if self.scheduler.speculative_tokens == 1:
            groups = [d.ordered_work for d in self.queues.nonempty_core_queues]
        else:
            by_key: defaultdict[tuple[int, tuple[int, bool] | None], list[ReadyWork]] = defaultdict(
                list
            )
            for item in self.queues.ready_core_work:
                by_key[item.depth, block_batch_key(item)].append(item)
            groups = by_key.values()
        if self.scheduler._core_fcfs:
            # ReadyQueueView already inserts Ouro candidates in FCFS order.
            return list(groups)
        # Among equally entitled heads, choose the one waiting longest.
        return sorted(
            groups,
            key=lambda group: (
                group[0].priority_key,
                group[0].ready_since_dispatch,
                group[0].request_sort_key(),
            ),
        )

    @cached_property
    def prelude_pack(self) -> list[ReadyWork]:
        queue = self.queues.prelude
        if not queue.prefill:
            work, _ = self._pack_in_order(queue.decode)
            return work
        return self.pack(queue.ordered_work, reserve=True)

    def _pack_in_order(self, candidates: Iterable[ReadyWork]) -> tuple[list[ReadyWork], bool]:
        chosen: list[ReadyWork] = []
        prefill_capacity = self.prefill_capacity
        budget = self.max_num_tokens
        keys: set[tuple[str, int]] = set()
        for item in candidates:
            if not budget or len(chosen) == self.max_num_spans:
                break
            key = item.state.request.request_id, item.depth
            if key in keys:
                continue
            num_tokens = item.token_count
            if item.progress is None:
                num_tokens = (
                    min(num_tokens, budget, prefill_capacity)
                    if item.prefill
                    else min(num_tokens, budget)
                )
            if not 0 < num_tokens <= budget:
                continue
            keys.add(key)
            chosen.append(
                item if num_tokens == item.token_count else replace(item, token_count=num_tokens)
            )
            budget -= num_tokens
            if item.progress is None and item.prefill:
                prefill_capacity -= num_tokens
        return chosen, budget == 0 or len(chosen) == self.max_num_spans

    @cached_property
    def coda_pack(self) -> list[ReadyWork]:
        groups = self.queues.coda_by_key
        group = self.queues.coda.ordered_work
        if len(groups) > 1:
            group = min(
                groups.values(),
                key=lambda group: (
                    group[0].priority_key,
                    -min(len(group), self.max_num_spans),
                    -min(total_tokens(group), self.max_num_tokens),
                    group[0].ready_since_dispatch,
                    group[0].request_sort_key(),
                ),
            )
        # One sampler class and at most the oldest ready CODA per request.
        work, _ = self._pack_in_order(group)
        return work

    def _count_reserved_decode_slots(
        self, candidates: list[ReadyWork], required_work: ReadyWork | None
    ) -> tuple[int, int]:
        """Reserve both dimensions before slicing the first prefill entry."""
        first = required_work or candidates[0]
        stage = first.op
        minimum = first.token_count if first.prefill and first.progress is not None else 1
        room = max(0, min(self.max_num_tokens - minimum, self.max_num_spans - 1))
        if not room:
            return 0, 0
        s = self.scheduler
        decodes = {
            i.request_id
            for i in candidates
            if not i.prefill
            and i.token_count == 1
            and (
                stage is not LoopOp.CORE  # CODA candidates already share one sampler class.
                or (
                    block_batch_key(i) == block_batch_key(first)
                    and (
                        i.depth == first.depth
                        or (self.config.scheduler_enable_cross_depth and s._mixed_prefill_core)
                    )
                )
            )
        }
        local = min(room, len(decodes))
        downstream = 0
        if local < room and stage is LoopOp.PRELUDE and s._mixed_prefill_core:
            owners = {i.request_id for i in candidates}
            downstream = sum(
                is_ordinary_decode(i) and i.request_id not in owners
                for i in self.queues.core_by_depth[0].decode
            )
        return local, min(room - local, downstream)

    def get_decode_reserved_batch_limits(
        self, work: list[ReadyWork], required_work: ReadyWork | None = None
    ) -> tuple[int, int, int]:
        local = downstream = 0
        if self.config.scheduler_enable_decode_reservation and any(i.prefill for i in work):
            local, downstream = self._count_reserved_decode_slots(work, required_work)
        return self.max_num_tokens - downstream, self.max_num_spans - downstream, local

    def prelude_extensions(
        self, work: list[ReadyWork], prefill_capacity: int, required_work: ReadyWork | None = None
    ) -> Iterator[tuple[ReadyWork, int]]:
        """Plan consecutive prompt chunks in spare PRELUDE space, in owner order."""
        s = self.scheduler
        if not s._mixed_prefill_core or not any(i.prefill for i in work):
            return
        tokens, slots, _ = self.get_decode_reserved_batch_limits(work, required_work)
        budget = min(prefill_capacity, tokens - total_tokens(work))
        slots -= len(work)
        if budget <= 0 or slots <= 0:
            return
        owners = []
        for item in work:
            if not item.prefill:
                continue
            state = item.state
            last = next(reversed(state.spans.values()), None)
            end = last.token_start + last.token_count if last else state.request.num_computed_tokens
            chunks = len(state.spans)
            if item.progress is None:
                end += item.token_count
                chunks += 1
            owners.append((item, end, chunks))
        while owners:
            remaining = []
            for item, start, chunks in owners:
                req = item.state.request
                if chunks >= s.layout.num_loops or start >= req.num_prompt_tokens:
                    continue
                count = min(budget, s.prefill_chunk_size, req.num_tokens - start)
                yield item, count
                budget -= count
                slots -= 1
                if not budget or not slots:
                    return
                remaining.append((item, start + count, chunks + 1))
            owners = remaining

    def pack(
        self,
        candidates: Iterable[ReadyWork],
        *,
        cross: bool = False,
        reserve: bool = False,
        required_work: ReadyWork | None = None,
    ) -> list[ReadyWork]:
        """Greedy same-stage packing. Only unreserved entries can change size."""
        items = candidates if isinstance(candidates, list) else list(candidates)
        if not items:
            return []
        s = self.scheduler
        budget, slots, local = (
            self.get_decode_reserved_batch_limits(items, required_work)
            if reserve
            else (self.max_num_tokens, self.max_num_spans, 0)
        )
        prefill_tokens, prefill_slots = budget - local, slots - local
        entry_capacity = self.prefill_capacity
        chosen: list[ReadyWork] = []
        owners: dict[str, ReadyWork] = {}
        keys = set()
        anchor = items[0]
        stage = anchor.op
        blockwise = s.speculative_tokens > 1
        block = block_batch_key(anchor) if blockwise else None
        coda = None
        if stage is LoopOp.CODA:
            assert anchor.progress is not None
            coda = coda_key(anchor, anchor.progress.draft_coda, unified=s._unified_coda)
        mixed_depth = contains_prefill = False
        ordinary = stage is LoopOp.CORE and cross and s._cross_depth_decode
        deferred: list[ReadyWork] = []
        # A prefill admitted later in the first pass can legalize cross-depth
        # decode num_tokens even when the worker has no pure cross-depth decode path.
        for source in (items, deferred):
            for item in source:
                if not budget or len(chosen) == slots:
                    return chosen
                owner = item.state.request.request_id
                key = owner, item.depth
                if key in keys:
                    continue
                count = item.token_count
                if item.prefill:
                    if not prefill_slots:
                        continue
                    if item.progress is None:
                        count = min(count, budget, prefill_tokens, entry_capacity)
                    if count > prefill_tokens:
                        continue
                if not 0 < count <= budget:
                    continue
                different = item.depth != anchor.depth
                if stage is LoopOp.CORE:
                    if blockwise and block_batch_key(item) != block:
                        continue
                    if different:
                        if not cross or block is not None:
                            continue
                        if s.decode_pipeline:
                            # Pipeline CORE candidates have reserved progress.
                            parent = owners.get(owner)
                            if (
                                parent is None
                                or parent.progress.tentative  # type: ignore[union-attr]
                                or not item.progress.tentative  # type: ignore[union-attr]
                                or parent.progress.token_start >= item.progress.token_start  # type: ignore[union-attr]
                            ):
                                continue
                        elif (
                            self.ouro_packed_decode
                            and not anchor.prefill
                            and not item.prefill
                            and item.token_count == 1
                        ):
                            pass
                        elif (
                            not s._mixed_prefill_core
                            or item.progress is None
                            or item.progress.draft_coda
                        ):
                            continue
                    if self.ouro_packed_decode and (different or mixed_depth):
                        if item.prefill:
                            continue
                        if (
                            self.ouro_max_decode_priority is not None
                            and item.priority_key > self.ouro_max_decode_priority
                        ):
                            continue
                    if (
                        (different or mixed_depth)
                        and not s.decode_pipeline
                        and not (
                            contains_prefill
                            or item.prefill
                            or (self.ouro_packed_decode and not anchor.prefill and not item.prefill)
                            or s._cross_depth_decode
                            and ordinary
                            and is_ordinary_decode(item)
                        )
                    ):
                        if source is items and s._mixed_prefill_core:
                            deferred.append(item)
                        continue
                    if owner in owners and not (
                        different
                        and (
                            s.decode_pipeline
                            or s._mixed_prefill_core
                            and owners[owner].prefill
                            and item.prefill
                        )
                    ):
                        continue
                elif owner in owners or (
                    stage is LoopOp.CODA
                    and coda_key(item, item.progress.draft_coda, unified=s._unified_coda) != coda  # type: ignore[union-attr]
                ):
                    continue
                taken = item if count == item.token_count else replace(item, token_count=count)
                chosen.append(taken)
                keys.add(key)
                owners[owner] = item
                budget -= count
                if item.prefill:
                    contains_prefill = True
                    prefill_tokens -= count
                    prefill_slots -= 1
                    if item.progress is None:
                        entry_capacity -= count
                mixed_depth |= different
                ordinary = ordinary and is_ordinary_decode(item)
        return chosen

    def _core_packs(
        self,
        *,
        cross: bool,
        full_only: bool = False,
        prefer: Iterable[ReadyWork] = (),
        required_work: ReadyWork | None = None,
    ) -> Iterator[list[ReadyWork]]:
        q = self.queues
        if full_only and not is_full(
            q.core_stats.num_ready_tokens,
            q.core_stats.num_ready_spans,
            self.max_num_tokens,
            self.max_num_spans,
        ):
            return
        preferred = {id(i) for i in prefer}
        groups = self.core_groups
        if len(groups) > 1 and not full_only and not preferred and required_work is None:
            if self.scheduler._core_fcfs:
                # Drain admitted mid-pass work before starting depth-0 work or admitting waiters.
                groups = sorted(
                    groups,
                    key=lambda g: (
                        not any(i.state.request.status == RequestStatus.RUNNING for i in g),
                        -g[0].depth,
                    ),
                )
            else:
                groups = sorted(
                    groups,
                    key=lambda g: (
                        g[0].priority_key,
                        -min(len(g), self.max_num_spans),
                        -g[0].depth,
                        g[0].ready_since_dispatch,
                    ),
                )
        elif len(groups) > 1 and cross and not preferred and required_work is None:
            groups = sorted(
                groups,
                key=lambda g: (
                    g[0].priority_key,
                    -min(total_tokens(g), self.max_num_tokens),
                    -min(len(g), self.max_num_spans),
                    g[0].ready_since_dispatch,
                    g[0].request_sort_key(),
                ),
            )
        for group in groups:
            defer_prefill = self.ouro_defer_waiters and required_work is None and not cross
            if defer_prefill:
                ordered = [i for i in group if not i.prefill]
                if not ordered or (full_only and not self.is_batch_full(ordered)):
                    continue
                work, full = self._pack_in_order(ordered)
                if work and (not full_only or full):
                    yield work
                continue
            if (
                cross
                and self.ouro_packed_decode
                and required_work is None
                and all(i.prefill for i in group)
            ):
                continue
            if not cross and full_only and not self.is_batch_full(group):
                continue
            if required_work is not None and not any(i is required_work for i in group):
                continue
            if preferred and not any(id(i) in preferred for i in group):
                continue
            ordered = (
                [
                    i
                    for i in group
                    if not i.prefill
                    and (
                        self.ouro_max_decode_priority is None
                        or i.priority_key <= self.ouro_max_decode_priority
                    )
                ]
                if cross and self.ouro_packed_decode and required_work is None
                else group
            )
            if cross and self.ouro_packed_decode and required_work is None and not ordered:
                continue
            if cross and len(group) < len(q.ready_core_work):
                extra = (
                    i
                    for i in q.ready_core_work
                    if i.depth != group[0].depth
                    and (
                        not self.ouro_packed_decode
                        or (
                            not i.prefill
                            and (
                                self.ouro_max_decode_priority is None
                                or i.priority_key <= self.ouro_max_decode_priority
                            )
                        )
                    )
                )
                ordered = [*ordered, *extra]
            if cross and self.ouro_packed_decode and self.scheduler._priority_policy:
                ordered.sort(key=lambda i: i.priority_key)
            if preferred:
                ordered = sorted(ordered, key=lambda i: id(i) not in preferred)
            if required_work is not None:
                ordered = [required_work, *(i for i in ordered if i is not required_work)]
            if required_work is None and ordered is group:
                # A single execution class at one depth needs just the shared budget/owner packer.
                work, full = self._pack_in_order(ordered)
            else:
                work = self.pack(
                    ordered,
                    cross=cross,
                    reserve=required_work is not None,
                    required_work=required_work,
                )
                full = full_only and self.is_batch_full(work)
            if work and (not full_only or full):
                yield work

    @cached_property
    def best_core_pack(self) -> list[ReadyWork]:
        return next(self._core_packs(cross=self.allow_cross_depth_best_effort), [])

    def fallback_order(self) -> tuple[ScheduleOp, ...]:
        q = self.queues
        if self.scheduler.decode_pipeline:
            # A requested one-token pipeline prepares its own draft input
            # before validating the parent. It does not require a CORE refill.
            if (
                q.ready_core_work
                and not q.coda.ordered_work
                and any(
                    i.state.spans
                    and i.priority_key <= q.ready_core_work[0].priority_key
                    and self.scheduler._get_lookahead_draft_token(i.state) is not None
                    for i in self.prelude_pack
                )
            ):
                return (
                    ScheduleOp.CODA_SUBMIT,
                    ScheduleOp.PRELUDE_SUBMIT,
                    ScheduleOp.CORE_BEST_EFFORT,
                )
        elif self.scheduler.speculative_tokens > 1:
            if (
                not q.coda.ordered_work
                and q.prelude.prefill
                and self.is_batch_full(self.prelude_pack)
                and any(item.prefill for item in self.prelude_pack)
                and (
                    not (core := self.best_core_pack)
                    or not self.is_batch_full(core)
                    and self.prelude_pack[0].priority_key <= core[0].priority_key
                )
            ):
                return (
                    ScheduleOp.CODA_SUBMIT,
                    ScheduleOp.PRELUDE_SUBMIT,
                    ScheduleOp.CORE_BEST_EFFORT,
                )
            if sum(map(bool, (q.coda.ordered_work, q.ready_core_work, q.prelude.ordered_work))) > 1:
                packs = (self.coda_pack, self.best_core_pack, self.prelude_pack)
                priority_key = min(work[0].priority_key for work in packs if work)
                peers = [
                    (op, work)
                    for op, work in zip(FALLBACK_OPS, packs, strict=True)
                    if work
                    and work[0].priority_key == priority_key
                    and not any(i.prefill for i in work)
                ]
                if any(
                    i.progress is not None and i.progress.speculative_block is not None
                    for _, work in peers
                    for i in work
                ):
                    winner, _ = max(peers, key=lambda p: len(p[1]))
                    return (winner, *(op for op in FALLBACK_OPS if op is not winner))
        return FALLBACK_OPS

    def _get_or_plan_span_progress(self, item: ReadyWork) -> _SpanProgress | None:
        if item.progress is not None:
            return item.progress
        state = item.state
        last = next(reversed(state.spans.values()), None)
        start = last.token_start + last.token_count if last else state.request.num_computed_tokens
        return self.scheduler._plan_entry_span(
            state,
            item.token_count,
            start,
            self.scheduler._get_pending_span_for_lookahead(state),
        )

    def _predict_first_core_work(self, item: ReadyWork) -> ReadyWork | None:
        work = self._get_or_plan_span_progress(item)
        if work is None or work.awaiting_commit_at is not None:
            return None
        previous = None
        for previous_work in item.state.spans.values():
            if previous_work is work or previous_work.token_start == work.token_start:
                break
            previous = previous_work
        if previous is not None and previous.completed_depth < 0:
            return None
        return ReadyWork(
            item.state,
            work,
            LoopOp.CORE,
            0,
            work.token_count,
            work.prefill,
            item.priority_key,
            item.ready_since_dispatch,
        )

    def _exits_to_coda(self, item: ReadyWork, target_key: CodaKey, step_limit: int) -> bool:
        work = item.progress
        if work is None or next(iter(item.state.spans.values())) is not work:
            return False  # An earlier chunk owns the next commit position.
        draft = self.scheduler._proposes_draft(work)
        if step_limit == 1:
            exits = draft or (not work.adaptive and item.depth + 1 == work.depth_limit)
        else:
            exits = (
                not draft
                and is_ordinary_decode(item)
                and 0 < work.depth_limit - item.depth <= step_limit
            )
        return exits and coda_key(item, draft, unified=self.scheduler._unified_coda) == target_key

    def _continues_to_prelude(self, item: ReadyWork) -> bool:
        w, req = item.progress, item.state.request
        params = req.sampling_params
        assert w is not None and params is not None
        next_depth = req.loop_params.target_loops or self.scheduler.layout.num_loops
        return not (
            not w.produces_token
            or w.draft_coda
            or w.tentative
            or w.speculative_block is not None
            or self.scheduler.self_speculation
            and next_depth > 1
            or len(item.state.spans) != 1
            or req.stop_reason is not None
            or req.num_output_tokens + 1 >= req.max_tokens
            or req.num_tokens + 1 >= self.scheduler.max_model_len
            or params.eos_token_id is not None
            or params.stop_token_ids
            or params.stop
            or params.repetition_detection is not None
        )

    def is_candidate_valid(
        self, op: ScheduleOp, candidate: BatchCandidate, work: list[ReadyWork]
    ) -> bool:
        if not work:
            return False
        if candidate.require_prefill and not any(i.prefill for i in work):
            return False
        if op is ScheduleOp.AGING_SUBMIT:
            required_work = candidate.required_work
            assert required_work is not None
            return any(
                i.state is required_work.state
                and i.depth == required_work.depth
                and (required_work.progress is None or i.progress is required_work.progress)
                for i in work
            )
        if op in (ScheduleOp.SAME_DEPTH_CORE_FULL, ScheduleOp.CROSS_DEPTH_CORE_FULL):
            return self.is_batch_full(work) and (
                op is ScheduleOp.SAME_DEPTH_CORE_FULL or len({i.depth for i in work}) > 1
            )
        target = candidate.merge_target
        if not target:
            return True
        head = target[0]
        if op is ScheduleOp.CORE_FOR_CODA_MERGE:
            if self.scheduler._priority_policy:
                coda_priority = self.queues.coda.ordered_work[0].priority_key
                if any(item.priority_key > coda_priority for item in work):
                    return False
            assert head.progress is not None
            coda = coda_key(head, head.progress.draft_coda, unified=self.scheduler._unified_coda)
            step_limit = candidate.coda_step_limit
            incoming = [i for i in work if self._exits_to_coda(i, coda, step_limit)]
            if step_limit > 1 and len(incoming) != len(work):
                return False
        elif op is ScheduleOp.PRELUDE_FOR_CORE_REFILL:
            key = block_batch_key(head)
            incoming = [
                next_i
                for i in work
                if (next_i := self._predict_first_core_work(i)) is not None
                and block_batch_key(next_i) == key
            ]
        else:
            incoming = [
                ReadyWork(
                    i.state,
                    None,
                    LoopOp.PRELUDE,
                    0,
                    1,
                    False,
                    i.priority_key,
                    i.ready_since_dispatch,
                )
                for i in work
                if self._continues_to_prelude(i)
            ]
        if not incoming:
            return False
        ready_rows, incoming_rows = total_tokens(target), total_tokens(incoming)
        target_rows, target_slots = ready_rows, len(target)
        if op is ScheduleOp.CODA_FOR_PRELUDE_MERGE:
            capacity = self.prefill_capacity - sum(
                i.token_count for i in target if i.prefill and i.progress is None
            )
            for _, count in self.prelude_extensions(target, capacity):
                target_rows += count
                target_slots += 1
        if (
            estimate_dispatches_saved(
                target_rows,
                target_slots,
                incoming_rows,
                len(incoming),
                self.max_num_tokens,
                self.max_num_spans,
            )
            <= 0
        ):
            return False
        if op is ScheduleOp.CORE_FOR_CODA_MERGE:
            # One compatible CODA class may already span several dispatches.
            # Prove the estimate by packing whole spans in queue order.
            combined = [*target, *incoming]
            if len({i.request_id for i in combined}) != len(combined):
                return False
            limit = estimate_batches(
                target_rows, target_slots, self.max_num_tokens, self.max_num_spans
            )
            if limit == 1:
                return True  # Saving, uniform CODA class and distinct owners prove the fit.
            # In FCFS order each whole span goes in the earliest batch with room.
            budgets = [[self.max_num_tokens, self.max_num_spans] for _ in range(limit)]
            for item in sorted(combined, key=ReadyWork.request_sort_key):
                for budget in budgets:
                    if budget[0] >= item.token_count and budget[1]:
                        budget[0] -= item.token_count
                        budget[1] -= 1
                        break
                else:
                    return False
            return True
        combined = [*target, *incoming]
        packed = self.pack(combined, cross=False, reserve=op is ScheduleOp.CODA_FOR_PRELUDE_MERGE)
        if len(packed) != len(combined) or total_tokens(packed) != ready_rows + incoming_rows:
            return False
        if op is ScheduleOp.CODA_FOR_PRELUDE_MERGE:
            tokens, slots, _ = self.get_decode_reserved_batch_limits(combined)
            return target_rows + incoming_rows <= tokens and target_slots + len(incoming) <= slots
        return True

    def candidates(self, op: ScheduleOp) -> Iterator[BatchCandidate]:
        q = self.queues
        if op is ScheduleOp.AGING_SUBMIT:
            overdue = [
                item
                for item in (q.oldest_overdue_work(), self.ouro_aged_waiter)
                if item is not None
            ]
            if len(overdue) == 2 and overdue[0] is overdue[1]:
                overdue.pop()
            overdue.sort(key=lambda item: item.ready_since_dispatch)
            for aged in overdue:
                if aged.op is LoopOp.CORE:
                    cross = self.allow_cross_depth_best_effort and not (
                        self.ouro_packed_decode and aged.prefill
                    )
                    for work in self._core_packs(cross=cross, required_work=aged):
                        yield BatchCandidate(work, required_work=aged)
                else:
                    items = (
                        q.prelude.ordered_work
                        if aged.op is LoopOp.PRELUDE
                        else q.coda_by_key[
                            coda_key(
                                aged,
                                aged.progress.draft_coda,  # type: ignore[union-attr]
                                unified=self.scheduler._unified_coda,
                            )
                        ]
                    )
                    ordered = chain((aged,), (i for i in items if i is not aged))
                    yield BatchCandidate(
                        self.pack(ordered, reserve=True, required_work=aged), required_work=aged
                    )
        elif op is ScheduleOp.SAME_DEPTH_CORE_FULL:
            for work in self._core_packs(cross=False, full_only=True):
                if (
                    self.ouro_packed_decode
                    and not self.ouro_prefer_prefill
                    and any(i.prefill for i in work)
                ):
                    continue
                if self.ouro_min_priority is not None and any(
                    i.priority_key > self.ouro_min_priority and i is not self.ouro_aged_waiter
                    for i in work
                ):
                    continue
                # Do not admit waiters at depth 0 ahead of mid-pass admitted work.
                if (
                    self.scheduler._core_fcfs
                    and work[0].depth == 0
                    and any(queue.ordered_work for queue in q.core_by_depth[1:])
                    and any(item.state.request.status != RequestStatus.RUNNING for item in work)
                ):
                    continue
                yield BatchCandidate(work)
        elif op is ScheduleOp.CORE_BEST_EFFORT:
            if self.ouro_packed_decode and self.ouro_prefer_prefill:
                for work in self._core_packs(cross=False, required_work=self.ouro_aged_waiter):
                    if any(
                        item.prefill
                        and (
                            self.ouro_min_priority is None
                            or item.priority_key <= self.ouro_min_priority
                            or item is self.ouro_aged_waiter
                        )
                        for item in work
                    ):
                        has_running_prefill = any(
                            item.prefill and item.state.request.status == RequestStatus.RUNNING
                            for item in work
                        )
                        yield BatchCandidate(
                            work,
                            required_work=self.ouro_aged_waiter,
                            require_prefill=not has_running_prefill,
                        )
                        break
            if self.best_core_pack:
                yield BatchCandidate(self.best_core_pack)
        elif op is ScheduleOp.CROSS_DEPTH_CORE_FULL:
            if self.ouro_packed_decode and self.ouro_prefer_prefill:
                return
            if (
                not self.allow_cross_depth_best_effort
                or not is_full(
                    q.core_stats.num_ready_tokens,
                    q.core_stats.num_ready_spans,
                    self.max_num_tokens,
                    self.max_num_spans,
                )
                or len(q.nonempty_core_queues) < 2
            ):
                return
            for work in self._core_packs(cross=True, full_only=True):
                yield BatchCandidate(work)
        elif op is ScheduleOp.CORE_FOR_CODA_MERGE:
            if not q.coda.ordered_work or not q.ready_core_work:
                return
            scheduler = self.scheduler
            known_exits = q.core_stats.num_known_exit_spans
            # Keep refill and first-token delivery eligible without another CORE round.
            can_wait = scheduler._unified_coda and not (q.prelude.ordered_work or q.coda.prefill)
            if not (known_exits or can_wait):
                return
            stats = q.coda.stats
            if len(q.coda_by_key) == 1 and not estimate_dispatches_saved(
                stats.num_ready_tokens,
                stats.num_ready_spans,
                1,
                1,
                self.max_num_tokens,
                self.max_num_spans,
            ):
                return  # Even one exit would add a dispatch to this sampler class.
            if known_exits:
                for key, target in q.coda_by_key.items():
                    exits = [
                        i
                        for i in q.exits_by_coda.get(key, ())
                        if next(iter(i.state.spans.values())) is i.progress
                    ]
                    if exits:
                        for work in self._core_packs(cross=self.allow_cross_depth, prefer=exits):
                            yield BatchCandidate(work, target)
            if not can_wait:
                return
            head = q.coda.ordered_work[0]
            assert head.progress is not None
            if head.progress.draft_coda or head.progress.speculative_block is not None:
                return
            # Leave a dispatch for CODA before the oldest waiter ages.
            assert stats.oldest_ready_dispatch is not None
            steps_left = (
                stats.oldest_ready_dispatch
                + self.config.scheduler_aging_steps
                - scheduler._num_dispatches
            )
            step_limit = min(scheduler.layout.num_loops, steps_left - 1)
            if step_limit > 1:
                target = q.coda_by_key[coda_key(head, False, unified=scheduler._unified_coda)]
                for work in self._core_packs(cross=False):
                    yield BatchCandidate(work, target, coda_step_limit=step_limit)
        elif op is ScheduleOp.PRELUDE_FOR_CORE_REFILL:
            core0 = q.core_by_depth[0]
            if not q.prelude.ordered_work or not core0.ordered_work:
                return
            stats = core0.stats
            if is_full(
                stats.num_ready_tokens,
                stats.num_ready_spans,
                self.max_num_tokens,
                self.max_num_spans,
            ):
                return
            groups = (
                (core0.ordered_work,)
                if self.scheduler.speculative_tokens == 1
                else (g for g in self.core_groups if g[0].depth == 0)
            )
            for group in groups:
                target = self.pack(group, cross=False)
                if not target:
                    continue
                yield BatchCandidate(self.prelude_pack, target)
                # A blocked later chunk or a different verification width at
                # the head need not hide a ready producer.
                block = block_batch_key(target[0])
                eligible = [
                    i
                    for i in q.prelude.ordered_work
                    if (succ := self._predict_first_core_work(i)) is not None
                    and block_batch_key(succ) == block
                ]
                if eligible and len(eligible) != len(q.prelude.ordered_work):
                    ids = {id(i) for i in eligible}
                    ordered = chain(
                        eligible, (i for i in q.prelude.ordered_work if id(i) not in ids)
                    )
                    yield BatchCandidate(self.pack(ordered, reserve=True), target)
        elif op is ScheduleOp.CODA_FOR_PRELUDE_MERGE:
            if not q.coda_may_continue or not q.prelude.ordered_work:
                return
            if not q.prelude.prefill and q.prelude.decode_stats.num_ready_spans >= min(
                self.max_num_tokens, self.max_num_spans
            ):
                return  # Ready one-token decode entries already fill the next PRELUDE.
            target = self.prelude_pack
            if not target or self.is_batch_full(target):
                return
            for (_, width, draft), group in q.coda_by_key.items():
                if width is not None or draft:
                    continue
                producers = [i for i in group if self._continues_to_prelude(i)]
                if not producers:
                    continue
                if len(producers) == len(group):
                    work = (
                        self.coda_pack
                        if self.coda_pack and group[0] is self.coda_pack[0]
                        else self.pack(group)
                    )
                else:
                    ids = {id(i) for i in producers}
                    work = self.pack(chain(producers, (i for i in group if id(i) not in ids)))
                yield BatchCandidate(work, target)
        elif op is ScheduleOp.CODA_SUBMIT:
            if q.coda.ordered_work:
                yield BatchCandidate(self.coda_pack)
        elif op is ScheduleOp.PRELUDE_SUBMIT:
            if q.prelude.ordered_work:
                yield BatchCandidate(self.prelude_pack)
