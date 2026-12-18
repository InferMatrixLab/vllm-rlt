"""Build and validate loop batches without consuming work or reserving KV."""

from __future__ import annotations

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
    aging_cutoffs,
    block_batch_key,
    coda_key,
    is_ordinary_decode,
)
from vllm_rlt.core.scheduling_policy import (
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


@dataclass(frozen=True, slots=True)
class PackedDecodePlan:
    """Policy decisions for cross-depth packed decode on one ready-queue view."""

    enabled: bool = False
    prefer_prefill: bool = False
    aged_waiter: ReadyWork | None = None
    max_decode_priority: tuple[int, int] | None = None
    min_priority: tuple[int, int] | None = None
    eligible_decode_count: int = 0


@dataclass(frozen=True, slots=True)
class _CoreGroup:
    """One ready CORE execution group with precomputed summary fields."""

    work: list[ReadyWork]
    depth: int
    token_count: int
    has_prefill: bool
    has_running: bool
    block_key: tuple[int, bool] | None = None


@dataclass(frozen=True, slots=True)
class _PackedBatch:
    """Result of packing one candidate batch without rescanning its rows."""

    work: list[ReadyWork]
    token_count: int
    is_full: bool
    has_multiple_depths: bool


def total_tokens(items: Iterable[ReadyWork]) -> int:
    return sum(item.token_count for item in items)


def has_multiple_depths(work: Sequence[ReadyWork]) -> bool:
    if len(work) < 2:
        return False
    it = iter(work)
    first_depth = next(it).depth
    return any(item.depth != first_depth for item in it)


class LoopBatchBuilder:
    """Propose ordered dispatches against one view of the ready queues."""

    @staticmethod
    def _uniform_stage_op(
        scheduler: LoopScheduler, stage: LoopOp, tokens: int, spans: int
    ) -> ScheduleOp:
        if stage is LoopOp.CODA:
            return ScheduleOp.CODA_SUBMIT
        if scheduler.options.scheduler_enable_full_core and is_full(
            tokens, spans, scheduler.max_num_scheduled_tokens, scheduler.max_num_seqs
        ):
            return ScheduleOp.SAME_DEPTH_CORE_FULL
        return ScheduleOp.CORE_BEST_EFFORT

    @staticmethod
    def select_single_request_op(scheduler: LoopScheduler, item: ReadyWork) -> ScheduleOp | None:
        if (
            not scheduler.layout.has_prelude
            or scheduler.self_speculation
            or scheduler.split_prefill_coda
            or item.ready_since_dispatch
            <= scheduler._num_dispatches - scheduler.options.scheduler_aging_steps
            or not 0 < item.token_count <= scheduler.max_num_scheduled_tokens
        ):
            return None
        work = item.progress
        if item.op is LoopOp.PRELUDE:
            if work is not None:
                return None
            if item.prefill and scheduler._mixed_prefill_core:
                state = item.state
                last = next(reversed(state.spans.values()), None)
                start = (
                    last.token_start + last.token_count
                    if last
                    else state.request.num_computed_tokens
                )
                if start + item.token_count < state.request.num_prompt_tokens:
                    return None  # The builder may append another prompt chunk.
            return ScheduleOp.PRELUDE_SUBMIT
        if work is None:
            return None
        return LoopBatchBuilder._uniform_stage_op(scheduler, item.op, item.token_count, 1)

    @staticmethod
    def select_uniform_batch_op(
        scheduler: LoopScheduler, ready: list[ReadyWork]
    ) -> ScheduleOp | None:
        if scheduler.decode_pipeline or len(ready) > scheduler.max_num_seqs:
            return None
        first = ready[0]
        stage = first.op
        prefill_cutoff, decode_cutoff = aging_cutoffs(scheduler)
        if stage is LoopOp.PRELUDE:
            if len(ready) <= scheduler.max_num_scheduled_tokens and all(
                i.op is stage
                and not i.prefill
                and i.progress is None
                and i.token_count == 1
                and i.ready_since_dispatch > decode_cutoff
                for i in ready
            ):
                # Readiness exposes at most one new entry per request.
                return ScheduleOp.PRELUDE_SUBMIT
            return None

        if first.progress is None:
            return None
        blockwise = scheduler.speculative_tokens > 1
        depth = first.depth
        first_key: CodaKey | tuple[int, bool] | None = None
        if stage is LoopOp.CODA:
            first_key = coda_key(first, first.progress.draft_coda, unified=scheduler._unified_coda)
        elif blockwise:
            first_key = block_batch_key(first)
        tokens = 0
        owners: set[str] = set()
        for item in ready:
            work = item.progress
            if (
                item.op is not stage
                or work is None
                or item.ready_since_dispatch <= (prefill_cutoff if item.prefill else decode_cutoff)
                or item.token_count <= 0
            ):
                return None
            if stage is LoopOp.CODA:
                if coda_key(item, work.draft_coda, unified=scheduler._unified_coda) != first_key:
                    return None
            elif item.depth != depth or (blockwise and block_batch_key(item) != first_key):
                return None
            owner = item.state.request.request_id
            if owner in owners:
                return None
            owners.add(owner)
            tokens += item.token_count
        if tokens > scheduler.max_num_scheduled_tokens:
            return None

        # Every row fits the same execution class. A single stage provides
        # no merge target, and there is no overdue work to promote.
        return LoopBatchBuilder._uniform_stage_op(scheduler, stage, tokens, len(ready))

    def __init__(
        self, scheduler: LoopScheduler, queues: ReadyQueueView, prefill_capacity: int
    ) -> None:
        self.scheduler = scheduler
        self.queues = queues
        self.config = scheduler.options
        self.max_num_tokens = scheduler.max_num_scheduled_tokens
        self.max_num_spans = scheduler.max_num_seqs
        self.prefill_capacity = prefill_capacity
        self.packed_decode = self._plan_packed_decode()
        self.allow_cross_depth = self.config.scheduler_enable_cross_depth and (
            scheduler._mixed_prefill_core or scheduler.decode_pipeline or self.packed_decode.enabled
        )
        self.allow_cross_depth_best_effort = (
            self.allow_cross_depth and self.config.scheduler_enable_full_core
        )
        self._core_pack_cache: dict[tuple[int, bool], _PackedBatch] = {}

    def _plan_packed_decode(self) -> PackedDecodePlan:
        summary = self.queues.packed_core_summary
        if summary is None or summary.has_multi_token_decode:
            return PackedDecodePlan()
        highest_prefill_priority = summary.highest_prefill_priority
        core = self.queues.ready_core_work
        highest_core_priority = (
            core[0].priority_key if self.scheduler._priority_policy and core else None
        )
        if len(summary.eligible_decode_depths) < 2 or not (
            summary.eligible_decode_adaptive or len(summary.eligible_decode_limits) > 1
        ):
            if highest_prefill_priority is None:
                return PackedDecodePlan()
            has_mixed_decodes = len(summary.all_decode_depths) >= 2 and (
                summary.all_decode_adaptive or len(summary.all_decode_limits) > 1
            )
            return PackedDecodePlan(
                min_priority=highest_core_priority if has_mixed_decodes else None
            )
        aged_waiter = self.queues.aged_waiting_prefill
        prefer_prefill = (
            summary.has_running_prefill
            or aged_waiter is not None
            or (
                summary.waiting_prefill_tokens > 0
                and summary.waiting_prefill_tokens
                >= min(self.max_num_tokens, self.prefill_capacity)
            )
        )
        return PackedDecodePlan(
            enabled=True,
            prefer_prefill=prefer_prefill,
            aged_waiter=aged_waiter,
            max_decode_priority=highest_prefill_priority,
            min_priority=highest_core_priority,
            eligible_decode_count=summary.eligible_decode_count,
        )

    def is_batch_full(self, work: Sequence[ReadyWork]) -> bool:
        return len(work) >= self.max_num_spans or total_tokens(work) >= self.max_num_tokens

    @cached_property
    def core_groups(self) -> list[_CoreGroup]:
        fcfs = self.scheduler._core_fcfs
        if self.scheduler.speculative_tokens == 1:
            groups = [
                _CoreGroup(
                    d.ordered_work,
                    d.ordered_work[0].depth,
                    d.num_ready_tokens,
                    bool(d.prefill),
                    fcfs and d.ordered_work[0].state.request.status == RequestStatus.RUNNING,
                )
                for d in self.queues.nonempty_core_queues
            ]
        else:
            by_key: dict[tuple[int, tuple[int, bool] | None], list[ReadyWork]] = {}
            tokens_by_key: dict[tuple[int, tuple[int, bool] | None], int] = {}
            for item in self.queues.ready_core_work:
                key = item.depth, block_batch_key(item)
                bucket = by_key.get(key)
                if bucket is None:
                    by_key[key] = [item]
                    tokens_by_key[key] = item.token_count
                else:
                    bucket.append(item)
                    tokens_by_key[key] += item.token_count
            check_prefill = self.packed_decode.enabled
            groups = [
                _CoreGroup(
                    items,
                    depth,
                    tokens_by_key[(depth, bkey)],
                    check_prefill and any(i.prefill for i in items),
                    fcfs and items[0].state.request.status == RequestStatus.RUNNING,
                    bkey,
                )
                for (depth, bkey), items in by_key.items()
            ]
        if fcfs:
            # ReadyQueueView already inserts Ouro candidates in FCFS order.
            return groups
        # Among equally entitled heads, choose the one waiting longest.
        return sorted(
            groups,
            key=lambda group: (
                group.work[0].priority_key,
                group.work[0].ready_since_dispatch,
                group.work[0].request_sort_key(),
            ),
        )

    @cached_property
    def _prelude_pack_batch(self) -> _PackedBatch:
        queue = self.queues.prelude
        if not queue.prefill:
            return self._pack_in_order(queue.decode)
        return self._pack_batch(queue.ordered_work, reserve=True)

    @property
    def prelude_pack(self) -> list[ReadyWork]:
        return self._prelude_pack_batch.work

    def _pack_in_order(self, candidates: Iterable[ReadyWork]) -> _PackedBatch:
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
        return _PackedBatch(
            chosen,
            self.max_num_tokens - budget,
            budget == 0 or len(chosen) == self.max_num_spans,
            False,
        )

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
        return self._pack_in_order(group).work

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
        self,
        work: list[ReadyWork],
        prefill_capacity: int,
        required_work: ReadyWork | None = None,
        *,
        work_tokens: int | None = None,
    ) -> Iterator[tuple[ReadyWork, int]]:
        """Plan consecutive prompt chunks in spare PRELUDE space, in owner order."""
        s = self.scheduler
        if not s._mixed_prefill_core or not any(i.prefill for i in work):
            return
        tokens, slots, _ = self.get_decode_reserved_batch_limits(work, required_work)
        budget = min(
            prefill_capacity, tokens - (total_tokens(work) if work_tokens is None else work_tokens)
        )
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
        return self._pack_batch(
            candidates, cross=cross, reserve=reserve, required_work=required_work
        ).work

    def _pack_batch(
        self,
        candidates: Iterable[ReadyWork],
        *,
        cross: bool = False,
        reserve: bool = False,
        required_work: ReadyWork | None = None,
        limits: tuple[int, int, int] | None = None,
    ) -> _PackedBatch:
        items = candidates if isinstance(candidates, list) else list(candidates)
        if not items:
            return _PackedBatch([], 0, False, False)
        s = self.scheduler
        if limits is not None:
            budget, slots, local = limits
        elif reserve:
            budget, slots, local = self.get_decode_reserved_batch_limits(items, required_work)
        else:
            budget, slots, local = self.max_num_tokens, self.max_num_spans, 0
        prefill_tokens, prefill_slots = budget - local, slots - local
        entry_capacity = self.prefill_capacity
        chosen: list[ReadyWork] = []
        chosen_tokens = 0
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
                    break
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
                            self.packed_decode.enabled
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
                    if (
                        self.packed_decode.enabled
                        and (different or mixed_depth)
                        and not self._eligible_packed_decode(item)
                    ):
                        continue
                    if (
                        (different or mixed_depth)
                        and not s.decode_pipeline
                        and not (
                            contains_prefill
                            or item.prefill
                            or (
                                self.packed_decode.enabled
                                and not anchor.prefill
                                and not item.prefill
                            )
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
                chosen_tokens += count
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
            if not budget or len(chosen) == slots:
                break
        return _PackedBatch(
            chosen,
            chosen_tokens,
            is_full(chosen_tokens, len(chosen), self.max_num_tokens, self.max_num_spans),
            mixed_depth,
        )

    def _eligible_packed_decode(self, item: ReadyWork) -> bool:
        max_prio = self.packed_decode.max_decode_priority
        return not item.prefill and (max_prio is None or item.priority_key <= max_prio)

    def _ordered_core_groups(
        self, groups: list[_CoreGroup], *, cross: bool, full_only: bool
    ) -> list[_CoreGroup]:
        if not full_only:
            if self.scheduler._core_fcfs:
                # Drain admitted mid-pass work before starting depth-0 work or admitting waiters.
                return sorted(groups, key=lambda g: (not g.has_running, -g.depth))
            return sorted(
                groups,
                key=lambda g: (
                    g.work[0].priority_key,
                    -min(len(g.work), self.max_num_spans),
                    -g.depth,
                    g.work[0].ready_since_dispatch,
                ),
            )
        if cross:
            return sorted(
                groups,
                key=lambda g: (
                    g.work[0].priority_key,
                    -min(g.token_count, self.max_num_tokens),
                    -min(len(g.work), self.max_num_spans),
                    g.work[0].ready_since_dispatch,
                    g.work[0].request_sort_key(),
                ),
            )
        return groups

    def _pack_core_group(
        self,
        group: _CoreGroup,
        *,
        cross: bool,
        packed: bool = False,
        needs_filter: bool = False,
        preferred: set[int] | None = None,
        required_work: ReadyWork | None = None,
        require_multiple_depths: bool = False,
    ) -> _PackedBatch:
        q = self.queues
        ordered = group.work
        if needs_filter and required_work is None:
            ordered = [i for i in ordered if self._eligible_packed_decode(i)]
            if not ordered:
                return _PackedBatch([], 0, False, False)
        if cross and len(group.work) < len(q.ready_core_work):
            ordered = [
                *ordered,
                *(
                    i
                    for i in q.ready_core_work
                    if i.depth != group.depth
                    and (not needs_filter or self._eligible_packed_decode(i))
                ),
            ]
        if packed and self.scheduler._priority_policy:
            ordered.sort(key=lambda i: i.priority_key)
        if preferred:
            ordered = sorted(ordered, key=lambda i: id(i) not in preferred)
        if required_work is not None:
            ordered = [required_work, *(i for i in ordered if i is not required_work)]
        if packed and required_work is None:
            # Each packed decode has one single-token row per request.
            limit = min(self.max_num_tokens, self.max_num_spans)
            work = ordered[:limit]
            return _PackedBatch(
                work,
                len(work),
                len(work) == limit,
                has_multiple_depths(work) if require_multiple_depths else False,
            )
        if required_work is None and ordered is group.work:
            return self._pack_in_order(ordered)
        return self._pack_batch(
            ordered,
            cross=cross,
            reserve=required_work is not None,
            required_work=required_work,
        )

    def _core_packs(
        self,
        *,
        cross: bool,
        full_only: bool = False,
        prefer: Iterable[ReadyWork] = (),
        required_work: ReadyWork | None = None,
        require_prefill: bool = False,
        require_multiple_depths: bool = False,
    ) -> Iterator[list[ReadyWork]]:
        q = self.queues
        packed = cross and self.packed_decode.enabled
        if full_only:
            if packed:
                tokens = spans = self.packed_decode.eligible_decode_count
            else:
                tokens, spans = q.core_stats.num_ready_tokens, q.core_stats.num_ready_spans
            if not is_full(tokens, spans, self.max_num_tokens, self.max_num_spans):
                return
        preferred = {id(i) for i in prefer} if prefer else None
        groups = self.core_groups
        if len(groups) > 1 and not preferred and required_work is None:
            groups = self._ordered_core_groups(groups, cross=cross, full_only=full_only)
        needs_filter = packed and self.packed_decode.eligible_decode_count < len(q.ready_core_work)
        cacheable = not preferred and required_work is None and not packed
        for group in groups:
            if require_prefill and not group.has_prefill:
                continue
            if require_multiple_depths and group.block_key is not None:
                continue
            if (
                not cross
                and full_only
                and not is_full(
                    group.token_count, len(group.work), self.max_num_tokens, self.max_num_spans
                )
            ):
                continue
            if required_work is not None and not any(i is required_work for i in group.work):
                continue
            if preferred and not any(id(i) in preferred for i in group.work):
                continue
            group_cross = cross and group.block_key is None
            if cacheable:
                cache_key = id(group), group_cross
                batch = self._core_pack_cache.get(cache_key)
                if batch is None:
                    batch = self._pack_core_group(group, cross=group_cross)
                    self._core_pack_cache[cache_key] = batch
            else:
                batch = self._pack_core_group(
                    group,
                    cross=group_cross,
                    packed=packed and group_cross,
                    needs_filter=needs_filter,
                    preferred=preferred,
                    required_work=required_work,
                    require_multiple_depths=require_multiple_depths,
                )
            if not batch.work:
                continue
            if full_only and not batch.is_full:
                continue
            if require_multiple_depths and not batch.has_multiple_depths:
                continue
            yield batch.work

    @cached_property
    def best_core_pack(self) -> list[ReadyWork]:
        return next(self._core_packs(cross=self.allow_cross_depth_best_effort), [])

    def fallback_order(self) -> tuple[ScheduleOp, ...]:
        q = self.queues
        layout = self.scheduler.layout
        default = self.scheduler._fallback_ops
        prelude_first = (
            (ScheduleOp.CODA_SUBMIT, ScheduleOp.PRELUDE_SUBMIT, ScheduleOp.CORE_BEST_EFFORT)
            if layout.has_coda
            else (ScheduleOp.PRELUDE_SUBMIT, ScheduleOp.CORE_BEST_EFFORT)
        )
        if self.scheduler.decode_pipeline:
            # A requested one-token pipeline prepares its own draft input
            # before validating the parent. It does not require a CORE refill.
            if (
                layout.has_prelude
                and q.ready_core_work
                and not q.coda.ordered_work
                and any(
                    i.state.spans
                    and i.priority_key <= q.ready_core_work[0].priority_key
                    and self.scheduler._get_lookahead_draft_token(i.state) is not None
                    for i in self.prelude_pack
                )
            ):
                return prelude_first
        elif self.scheduler.speculative_tokens > 1:
            if (
                layout.has_prelude
                and not q.coda.ordered_work
                and q.prelude.prefill
                and self.is_batch_full(self.prelude_pack)
                and any(item.prefill for item in self.prelude_pack)
                and (
                    not (core := self.best_core_pack)
                    or not self.is_batch_full(core)
                    and self.prelude_pack[0].priority_key <= core[0].priority_key
                )
            ):
                return prelude_first
            has_coda_work = layout.has_coda and bool(q.coda.ordered_work)
            has_core_work = bool(q.ready_core_work)
            has_prelude_work = layout.has_prelude and bool(q.prelude.ordered_work)
            if has_coda_work + has_core_work + has_prelude_work > 1:
                stage_packs: list[tuple[ScheduleOp, list[ReadyWork]]] = []
                if has_coda_work:
                    stage_packs.append((ScheduleOp.CODA_SUBMIT, self.coda_pack))
                if has_core_work:
                    stage_packs.append((ScheduleOp.CORE_BEST_EFFORT, self.best_core_pack))
                if has_prelude_work:
                    stage_packs.append((ScheduleOp.PRELUDE_SUBMIT, self.prelude_pack))
                priority_key = min(work[0].priority_key for _, work in stage_packs if work)
                peers = [
                    (op, work)
                    for op, work in stage_packs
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
                    return (winner, *(op for op in default if op is not winner))
        return default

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

    @cached_property
    def _predicted_core_by_id(self) -> dict[int, ReadyWork | None]:
        return {id(i): self._predict_first_core_work(i) for i in self.queues.prelude.ordered_work}

    @staticmethod
    def _prelude_continuation(item: ReadyWork) -> ReadyWork:
        return ReadyWork(
            item.state,
            None,
            LoopOp.PRELUDE,
            0,
            1,
            False,
            item.priority_key,
            item.ready_since_dispatch,
        )

    def _prelude_target_extent(self, target: list[ReadyWork], ready_rows: int) -> tuple[int, int]:
        rows, slots = ready_rows, len(target)
        capacity = self.prefill_capacity - sum(
            i.token_count for i in target if i.prefill and i.progress is None
        )
        for _, count in self.prelude_extensions(target, capacity, work_tokens=ready_rows):
            rows += count
            slots += 1
        return rows, slots

    @staticmethod
    def _contains_required_work(work: Sequence[ReadyWork], required_work: ReadyWork) -> bool:
        return any(
            i.state is required_work.state
            and i.depth == required_work.depth
            and (required_work.progress is None or i.progress is required_work.progress)
            for i in work
        )

    def _merge_saves_and_fits(
        self,
        op: ScheduleOp,
        target: list[ReadyWork],
        incoming: list[ReadyWork],
        *,
        ready_rows: int,
        incoming_rows: int,
        target_extent: tuple[int, int] | None = None,
    ) -> bool:
        target_rows, target_slots = (
            (ready_rows, len(target)) if target_extent is None else target_extent
        )
        if (
            not incoming
            or estimate_dispatches_saved(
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
        combined = [*target, *incoming]
        if op is ScheduleOp.CORE_FOR_CODA_MERGE:
            # One compatible CODA class may already span several dispatches.
            # Prove the estimate by packing whole spans in queue order.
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
        is_coda_merge = op is ScheduleOp.CODA_FOR_PRELUDE_MERGE
        limits = self.get_decode_reserved_batch_limits(combined) if is_coda_merge else None
        packed = self._pack_batch(combined, cross=False, reserve=is_coda_merge, limits=limits)
        if len(packed.work) != len(combined) or packed.token_count != ready_rows + incoming_rows:
            return False
        if limits is not None:
            tokens, slots, _ = limits
            return target_rows + incoming_rows <= tokens and target_slots + len(incoming) <= slots
        return True

    def _is_merge_candidate_valid(
        self,
        op: ScheduleOp,
        candidate: BatchCandidate,
        work: list[ReadyWork],
        *,
        ready_rows: int | None = None,
    ) -> bool:
        target = candidate.merge_target
        if not work or not target:
            return False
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
            predicted = self._predicted_core_by_id
            incoming = []
            for i in work:
                next_i = (
                    predicted[id(i)] if id(i) in predicted else self._predict_first_core_work(i)
                )
                if next_i is not None and block_batch_key(next_i) == key:
                    incoming.append(next_i)
        else:
            incoming = [
                self._prelude_continuation(i) for i in work if self._continues_to_prelude(i)
            ]
        if not incoming:
            return False
        if ready_rows is None:
            ready_rows = total_tokens(target)
        is_coda_merge = op is ScheduleOp.CODA_FOR_PRELUDE_MERGE
        return self._merge_saves_and_fits(
            op,
            target,
            incoming,
            ready_rows=ready_rows,
            incoming_rows=len(incoming) if is_coda_merge else total_tokens(incoming),
            target_extent=self._prelude_target_extent(target, ready_rows)
            if is_coda_merge
            else None,
        )

    def _core_for_coda_merge_candidates(self) -> Iterator[BatchCandidate]:
        q = self.queues
        op = ScheduleOp.CORE_FOR_CODA_MERGE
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
                if not exits:
                    continue
                for work in self._core_packs(cross=self.allow_cross_depth, prefer=exits):
                    candidate = BatchCandidate(work, target)
                    if self._is_merge_candidate_valid(op, candidate, work):
                        yield candidate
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
                candidate = BatchCandidate(work, target, coda_step_limit=step_limit)
                if self._is_merge_candidate_valid(op, candidate, work):
                    yield candidate

    def _prelude_for_core_refill_candidates(self) -> Iterator[BatchCandidate]:
        q = self.queues
        op = ScheduleOp.PRELUDE_FOR_CORE_REFILL
        core0 = q.core_by_depth[0]
        if is_full(
            core0.num_ready_tokens,
            len(core0.ordered_work),
            self.max_num_tokens,
            self.max_num_spans,
        ):
            return
        predicted = self._predicted_core_by_id
        groups = (
            (core0.ordered_work,)
            if self.scheduler.speculative_tokens == 1
            else (g.work for g in self.core_groups if g.depth == 0)
        )
        for group in groups:
            target_batch = self._pack_batch(group, cross=False)
            target = target_batch.work
            if not target:
                continue
            candidate = BatchCandidate(self.prelude_pack, target)
            if self._is_merge_candidate_valid(
                op, candidate, candidate.batch_work, ready_rows=target_batch.token_count
            ):
                yield candidate
            # A blocked later chunk or a different verification width at
            # the head need not hide a ready producer.
            block = block_batch_key(target[0])
            eligible = [
                i
                for i in q.prelude.ordered_work
                if (succ := predicted[id(i)]) is not None and block_batch_key(succ) == block
            ]
            if eligible and len(eligible) != len(q.prelude.ordered_work):
                ids = {id(i) for i in eligible}
                ordered = chain(eligible, (i for i in q.prelude.ordered_work if id(i) not in ids))
                work = self.pack(ordered, reserve=True)
                alt_candidate = BatchCandidate(work, target)
                if self._is_merge_candidate_valid(
                    op, alt_candidate, work, ready_rows=target_batch.token_count
                ):
                    yield alt_candidate

    def _coda_for_prelude_merge_candidates(self) -> Iterator[BatchCandidate]:
        q = self.queues
        op = ScheduleOp.CODA_FOR_PRELUDE_MERGE
        if not q.prelude.prefill and q.prelude.decode_stats.num_ready_spans >= min(
            self.max_num_tokens, self.max_num_spans
        ):
            return  # Ready one-token decode entries already fill the next PRELUDE.
        target_batch = self._prelude_pack_batch
        target = target_batch.work
        if not target or target_batch.is_full:
            return
        ready_rows = target_batch.token_count
        target_extent = self._prelude_target_extent(target, ready_rows)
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
                continuing = work
            else:
                ids = {id(i) for i in producers}
                work = self.pack(chain(producers, (i for i in group if id(i) not in ids)))
                continuing = [i for i in work if id(i) in ids]
            incoming = [self._prelude_continuation(i) for i in continuing]
            if self._merge_saves_and_fits(
                op,
                target,
                incoming,
                ready_rows=ready_rows,
                incoming_rows=len(incoming),
                target_extent=target_extent,
            ):
                yield BatchCandidate(work, target)

    def is_candidate_valid(
        self, op: ScheduleOp, candidate: BatchCandidate, work: list[ReadyWork]
    ) -> bool:
        """Revalidate a candidate after KV reservation shortened or dropped entries."""
        if not work:
            return False
        if op is ScheduleOp.AGING_SUBMIT:
            required_work = candidate.required_work
            assert required_work is not None
            return self._contains_required_work(work, required_work)
        if op is ScheduleOp.SAME_DEPTH_CORE_FULL:
            return self.is_batch_full(work)
        if op is ScheduleOp.CROSS_DEPTH_CORE_FULL:
            return self.is_batch_full(work) and has_multiple_depths(work)
        if not candidate.merge_target:
            return True
        return self._is_merge_candidate_valid(op, candidate, work)

    def candidates(self, op: ScheduleOp) -> Iterator[BatchCandidate]:
        """Yield pre-reservation valid candidates for ``op`` in priority order."""
        q = self.queues
        if op is ScheduleOp.AGING_SUBMIT:
            packed = self.packed_decode
            for aged in q.aging_candidates(promote_waiter=packed.aged_waiter is not None):
                if aged.op is LoopOp.CORE:
                    cross = self.allow_cross_depth_best_effort and not (
                        packed.enabled and aged.prefill
                    )
                    for work in self._core_packs(cross=cross, required_work=aged):
                        if self._contains_required_work(work, aged):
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
                    work = self.pack(ordered, reserve=True, required_work=aged)
                    if self._contains_required_work(work, aged):
                        yield BatchCandidate(work, required_work=aged)
        elif op is ScheduleOp.SAME_DEPTH_CORE_FULL:
            packed = self.packed_decode
            has_deeper_core = len(q.nonempty_core_queues) > 1
            for work in self._core_packs(cross=False, full_only=True):
                if (
                    packed.enabled
                    and not packed.prefer_prefill
                    and q.core_by_depth[work[0].depth].prefill
                    and any(i.prefill for i in work)
                ):
                    continue
                if packed.min_priority is not None and any(
                    item.priority_key > peer.priority_key and item is not packed.aged_waiter
                    for item, peer in zip(work, q.ready_core_work, strict=False)
                ):
                    continue
                # Do not admit waiters at depth 0 ahead of mid-pass admitted work.
                if (
                    self.scheduler._core_fcfs
                    and work[0].depth == 0
                    and has_deeper_core
                    and work[-1].state.request.status != RequestStatus.RUNNING
                ):
                    continue
                yield BatchCandidate(work)
        elif op is ScheduleOp.CORE_BEST_EFFORT:
            packed = self.packed_decode
            # AGING_SUBMIT already tried the same KV-blocked FCFS head.
            if (
                packed.enabled
                and packed.prefer_prefill
                and not (self.scheduler._core_fcfs and packed.aged_waiter is not None)
            ):
                for work in self._core_packs(
                    cross=False, required_work=packed.aged_waiter, require_prefill=True
                ):
                    if any(
                        item.prefill
                        and (
                            packed.min_priority is None
                            or item.priority_key <= packed.min_priority
                            or item is packed.aged_waiter
                        )
                        for item in work
                    ):
                        yield BatchCandidate(work, required_work=packed.aged_waiter)
                        break
            if self.best_core_pack:
                yield BatchCandidate(self.best_core_pack)
        elif op is ScheduleOp.CROSS_DEPTH_CORE_FULL:
            packed = self.packed_decode
            if (
                not self.allow_cross_depth_best_effort
                or len(q.nonempty_core_queues) < 2
                or (packed.enabled and packed.prefer_prefill)
            ):
                return
            for work in self._core_packs(cross=True, full_only=True, require_multiple_depths=True):
                yield BatchCandidate(work)
        elif op is ScheduleOp.CORE_FOR_CODA_MERGE:
            if q.coda.ordered_work and q.ready_core_work:
                yield from self._core_for_coda_merge_candidates()
        elif op is ScheduleOp.PRELUDE_FOR_CORE_REFILL:
            if q.prelude.ordered_work and q.core_by_depth[0].ordered_work:
                yield from self._prelude_for_core_refill_candidates()
        elif op is ScheduleOp.CODA_FOR_PRELUDE_MERGE:
            if q.coda_may_continue and q.prelude.ordered_work:
                yield from self._coda_for_prelude_merge_candidates()
        elif op is ScheduleOp.CODA_SUBMIT:
            if q.coda.ordered_work and (work := self.coda_pack):
                yield BatchCandidate(work)
        elif op is ScheduleOp.PRELUDE_SUBMIT:
            if q.prelude.ordered_work and (work := self.prelude_pack):
                yield BatchCandidate(work)
