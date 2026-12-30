"""Build and validate loop batches without consuming work or reserving KV."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import chain

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.core.ready_queue import (
    CodaKey,
    DispatchContext,
    ReadyQueueView,
    ReadyWork,
    align_prefill_tokens,
    block_batch_key,
    coda_key,
    is_optimistic_adaptive_decode,
    is_ordinary_decode,
)
from vllm_rlt.core.scheduling_policy import (
    FALLBACK_OPS,
    PIGGYBACK_VERIFY_COALESCE_STEPS,
    ScheduleOp,
    estimate_batches,
    estimate_dispatches_saved,
    is_full,
)


@dataclass(slots=True)
class BatchCandidate:
    batch_work: list[ReadyWork]
    # For a merge, retain the ready side of the proposed successor dispatch.
    merge_target: list[ReadyWork] = field(default_factory=list)
    required_work: ReadyWork | None = None
    coda_step_limit: int = 1
    require_prefill: bool = False


@dataclass(frozen=True, slots=True)
class PackedDecodePlan:
    """Policy decisions for cross-depth packed decode on one ready-queue view."""

    enabled: bool = False
    interleave_prefill: bool = False
    prefer_prefill: bool = False
    guard_waiter_window: bool = False
    running_prefill_only: bool = False
    aged_waiter: ReadyWork | None = None
    max_decode_priority: tuple[int, int] | None = None
    min_priority: tuple[int, int] | None = None
    eligible_decode_count: int = 0


_EMPTY_PACKED_DECODE_PLAN = PackedDecodePlan()


@dataclass(frozen=True, slots=True)
class _CoreGroup:
    """One ready CORE execution group with precomputed token count."""

    work: list[ReadyWork]
    depth: int
    token_count: int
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

    def __init__(self, context: DispatchContext, queues: ReadyQueueView) -> None:
        self.context = context
        self.queues = queues
        self.max_num_tokens = context.max_num_tokens
        self.max_num_spans = context.max_num_spans
        self.prefill_capacity = context.prefill_capacity
        self.packed_decode = self._plan_packed_decode()
        self.allow_cross_depth = (
            context.mixed_prefill_core
            or self.packed_decode.enabled
            or self.packed_decode.interleave_prefill
        )
        self._has_ready_verify_cache: bool | None = None
        self._has_piggyback_candidates_cache: bool | None = None
        self._core_groups_cache: list[_CoreGroup] | None = None
        self._prelude_pack_cache: _PackedBatch | None = None
        self._coda_pack_cache: list[ReadyWork] | None = None
        self._best_core_pack_cache: list[ReadyWork] | None = None

    def _plan_packed_decode(self) -> PackedDecodePlan:
        summary = self.queues.packed_core_summary
        if summary is None or summary.has_multi_token_decode:
            return _EMPTY_PACKED_DECODE_PLAN
        c = self.context
        fixed_depth = not c.variable_depth
        # Admit new prompts alongside decoding requests without making pure
        # prefill queues cross-depth or packing their rows into a decode graph.
        if fixed_depth and (
            summary.has_running_prefill
            or summary.waiting_prefill_tokens
            or summary.highest_prefill_priority is not None
        ):
            return PackedDecodePlan(
                interleave_prefill=(
                    summary.eligible_decode_count > 0 or summary.highest_decode_priority is not None
                )
            )
        highest_prefill_priority = summary.highest_prefill_priority
        max_decode_priority = highest_prefill_priority
        if summary.highest_block_priority is not None and (
            max_decode_priority is None or summary.highest_block_priority < max_decode_priority
        ):
            max_decode_priority = summary.highest_block_priority
        core = self.queues.ready_core_work
        highest_core_priority = core[0].priority_key if c.priority_policy and core else None
        has_inflight_prefill = c.has_inflight_prefill
        is_hetero = summary.eligible_decode_adaptive or len(summary.eligible_decode_limits) > 1
        packed_decode = len(summary.eligible_decode_depths) >= 2 and (fixed_depth or is_hetero)
        running_prefill_only = c.core_fcfs and summary.has_running_prefill
        aged_waiter = (
            self.queues.aged_waiting_prefill if is_hetero and not running_prefill_only else None
        )
        full_target = (
            self.max_num_tokens
            if has_inflight_prefill
            else min(self.max_num_tokens, self.prefill_capacity)
        )

        if not packed_decode:
            if max_decode_priority is None:
                return PackedDecodePlan(
                    guard_waiter_window=(
                        c.core_fcfs
                        and has_inflight_prefill
                        and is_hetero
                        and not summary.has_running_prefill
                        and summary.waiting_prefill_tokens > 0
                    ),
                    aged_waiter=aged_waiter,
                )
            has_mixed_decodes = len(summary.all_decode_depths) >= 2 and (
                summary.all_decode_adaptive or len(summary.all_decode_limits) > 1
            )
            return PackedDecodePlan(
                aged_waiter=aged_waiter,
                min_priority=highest_core_priority if has_mixed_decodes else None,
            )
        prefer_prefill = (
            summary.has_running_prefill
            or aged_waiter is not None
            or (
                summary.waiting_prefill_tokens > 0
                and min(summary.waiting_prefill_tokens, self.prefill_capacity) >= full_target
            )
        )
        return PackedDecodePlan(
            enabled=True,
            prefer_prefill=prefer_prefill,
            running_prefill_only=running_prefill_only,
            aged_waiter=aged_waiter,
            max_decode_priority=max_decode_priority,
            min_priority=highest_core_priority,
            eligible_decode_count=summary.eligible_decode_count,
        )

    def is_batch_full(self, work: Sequence[ReadyWork]) -> bool:
        return len(work) >= self.max_num_spans or total_tokens(work) >= self.max_num_tokens

    def _block_key(self, item: ReadyWork) -> tuple[int, bool] | None:
        return block_batch_key(item, merge_core=self.context.piggyback_draft_coda)

    @staticmethod
    def _in_speculative_block(item: ReadyWork) -> bool:
        return item.reserved and item.in_speculative_block

    @classmethod
    def _is_verify_work(cls, item: ReadyWork) -> bool:
        return cls._in_speculative_block(item) and item.token_count > 1

    @classmethod
    def _is_lagging_speculative_peer(cls, peer: ReadyWork, item: ReadyWork) -> bool:
        if peer.request_id == item.request_id or not cls._in_speculative_block(peer):
            return False
        if item.op is LoopOp.CORE and peer.depth_limit <= item.depth:
            return False
        return peer.op is LoopOp.PRELUDE or (
            item.op is LoopOp.CODA or peer.token_count == 1 or peer.depth < item.depth
        )

    def _is_deferrable_solo_verify(self, work: Sequence[ReadyWork]) -> bool:
        if not self.context.piggyback_draft_coda or len(work) != 1:
            return False
        item = work[0]
        if (
            not self._is_verify_work(item)
            or self.context.num_dispatches - item.ready_since_dispatch
            >= PIGGYBACK_VERIFY_COALESCE_STEPS
        ):
            return False
        return any(
            self._is_lagging_speculative_peer(peer, item)
            for peer in chain(self.queues.prelude.decode, self.queues.ready_core_work)
        )

    @property
    def _has_ready_verify(self) -> bool:
        if self._has_ready_verify_cache is None:
            self._has_ready_verify_cache = any(
                self._is_verify_work(i)
                for i in chain(self.queues.ready_core_work, self.queues.coda.ordered_work)
            )
        return self._has_ready_verify_cache

    @property
    def _has_piggyback_candidates(self) -> bool:
        if self._has_piggyback_candidates_cache is None:
            self._has_piggyback_candidates_cache = (
                self.context.piggyback_bus_available
                and len(self.queues.core_by_depth) > 1
                and any(
                    i.reserved and i.draft_eligible for i in self.queues.core_by_depth[1].decode
                )
            )
        return self._has_piggyback_candidates_cache

    def _is_deferrable_target_coda_for_verify(self, work: Sequence[ReadyWork]) -> bool:
        return (
            self.context.piggyback_draft_coda
            and self._has_ready_verify
            and all(
                i.op is LoopOp.CODA
                and not i.prefill
                and i.token_count == 1
                and i.reserved
                and not i.in_speculative_block
                and not i.draft_coda
                for i in work
            )
        )

    def _piggyback_defer_rank(self, work: Sequence[ReadyWork]) -> tuple[bool, bool]:
        return (
            self._is_deferrable_solo_verify(work),
            self._is_deferrable_target_coda_for_verify(work),
        )

    @staticmethod
    def _produces_ordinary_target_coda(item: ReadyWork) -> bool:
        return (
            item.reserved
            and not item.prefill
            and item.token_count == 1
            and not item.in_speculative_block
            and not item.adaptive
            and not item.draft_eligible
            and item.depth + 1 == item.depth_limit
        )

    @property
    def core_groups(self) -> list[_CoreGroup]:
        if self._core_groups_cache is not None:
            return self._core_groups_cache
        if not self.context.block_verification_enabled:
            groups = [
                _CoreGroup(d.ordered_work, d.ordered_work[0].depth, d.num_ready_tokens)
                for d in self.queues.nonempty_core_queues
            ]
        else:
            by_key: dict[tuple[int, tuple[int, bool] | None], tuple[list[ReadyWork], int]] = {}
            for item in self.queues.ready_core_work:
                key = item.depth, self._block_key(item)
                entry = by_key.get(key)
                if entry is None:
                    by_key[key] = ([item], item.token_count)
                else:
                    items, tokens = entry
                    items.append(item)
                    by_key[key] = (items, tokens + item.token_count)
            groups = [
                _CoreGroup(items, depth, tokens, bkey)
                for (depth, bkey), (items, tokens) in by_key.items()
            ]
        if len(groups) > 1 and not self.context.core_fcfs:
            # Among equally entitled heads, choose the one waiting longest.
            groups.sort(
                key=lambda group: (
                    group.work[0].priority_key,
                    group.work[0].ready_since_dispatch,
                    group.work[0].request_sort_key(),
                )
            )
        self._core_groups_cache = groups
        return groups

    @property
    def _prelude_pack_batch(self) -> _PackedBatch:
        if self._prelude_pack_cache is None:
            queue = self.queues.prelude
            if not queue.prefill:
                self._prelude_pack_cache = self._pack_in_order(queue.decode)
            else:
                self._prelude_pack_cache = self._pack_batch(queue.ordered_work, reserve=True)
        return self._prelude_pack_cache

    @property
    def prelude_pack(self) -> list[ReadyWork]:
        return self._prelude_pack_batch.work

    def _pack_in_order(
        self, candidates: Iterable[ReadyWork], *, guard_waiter_window: bool = False
    ) -> _PackedBatch:
        chosen: list[ReadyWork] = []
        prefill_capacity = self.prefill_capacity
        budget = self.max_num_tokens
        keys: set[tuple[str, int]] | None = (
            None if isinstance(candidates, list) and len(candidates) <= 1 else set()
        )
        for item in candidates:
            if not budget or len(chosen) == self.max_num_spans:
                break
            if keys is not None:
                key = item.request_id, item.depth
                if key in keys:
                    continue
            if (
                guard_waiter_window
                and not item.reserved
                and item.prefill
                and not item.running
                and prefill_capacity < item.waiter_chunk
            ):
                break
            num_tokens = item.token_count
            if not item.reserved:
                num_tokens = (
                    self._clip_entry_tokens(item, min(num_tokens, budget, prefill_capacity))
                    if item.prefill
                    else min(num_tokens, budget)
                )
            if not 0 < num_tokens <= budget:
                continue
            if keys is not None:
                keys.add(key)
            chosen.append(
                item if num_tokens == item.token_count else item._replace(token_count=num_tokens)
            )
            budget -= num_tokens
            if not item.reserved and item.prefill:
                prefill_capacity -= num_tokens
        return _PackedBatch(
            chosen,
            self.max_num_tokens - budget,
            budget == 0 or len(chosen) == self.max_num_spans,
            False,
        )

    @property
    def coda_pack(self) -> list[ReadyWork]:
        if self._coda_pack_cache is not None:
            return self._coda_pack_cache
        groups = self.queues.coda_by_key
        group = self.queues.coda.ordered_work
        if len(groups) > 1:
            group = min(
                groups.values(),
                key=lambda group: (
                    group[0].priority_key,
                    *self._piggyback_defer_rank(group),
                    -min(len(group), self.max_num_spans),
                    -min(total_tokens(group), self.max_num_tokens),
                    group[0].ready_since_dispatch,
                    group[0].request_sort_key(),
                ),
            )
        # One sampler class and at most the oldest ready CODA per request.
        self._coda_pack_cache = self._pack_in_order(group).work
        return self._coda_pack_cache

    def _count_reserved_decode_slots(
        self, candidates: list[ReadyWork], required_work: ReadyWork | None
    ) -> tuple[int, int]:
        """Reserve both dimensions before slicing the first prefill entry."""
        first = required_work or candidates[0]
        stage = first.op
        minimum = first.token_count if first.prefill and first.reserved else 1
        room = max(0, min(self.max_num_tokens - minimum, self.max_num_spans - 1))
        if not room:
            return 0, 0
        mixed_prefill = self.context.mixed_prefill_core
        decodes = {
            i.request_id
            for i in candidates
            if not i.prefill
            and i.token_count == 1
            and (
                stage is not LoopOp.CORE  # CODA candidates already share one sampler class.
                or (
                    self._block_key(i) == self._block_key(first)
                    and (i.depth == first.depth or mixed_prefill)
                )
            )
        }
        local = min(room, len(decodes))
        downstream = 0
        if local < room and stage is LoopOp.PRELUDE and mixed_prefill:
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
        if any(i.prefill for i in work):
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
        c = self.context
        if not c.mixed_prefill_core or not any(i.prefill for i in work):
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
            if not item.prefill or item.prefill_tail is None:
                continue
            end, chunks, prompt_tokens, total_req_tokens = item.prefill_tail
            if not item.reserved:
                end += item.token_count
                chunks += 1
            owners.append((item, end, chunks, prompt_tokens, total_req_tokens))
        while owners:
            remaining = []
            for item, start, chunks, prompt_tokens, total_req_tokens in owners:
                if chunks >= c.num_loops or start >= prompt_tokens:
                    continue
                count = align_prefill_tokens(
                    start,
                    total_req_tokens,
                    budget,
                    c.prefill_chunk_size,
                    c.prefill_chunk_alignment,
                )
                if not count:
                    continue
                yield item, count
                budget -= count
                slots -= 1
                if not budget or not slots:
                    return
                remaining.append((item, start + count, chunks + 1, prompt_tokens, total_req_tokens))
            owners = remaining

    def _clip_entry_tokens(self, item: ReadyWork, budget: int) -> int:
        if item.prefill_clip is None:
            return budget
        start, num_tokens = item.prefill_clip
        return align_prefill_tokens(
            start,
            num_tokens,
            budget,
            self.context.prefill_chunk_size,
            self.context.prefill_chunk_alignment,
        )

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
        c = self.context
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
        blockwise = c.block_verification_enabled
        block = self._block_key(anchor) if blockwise else None
        coda = coda_key(anchor, anchor.draft_coda) if stage is LoopOp.CODA else None
        mixed_depth = contains_prefill = False
        mixed_prefill = c.mixed_prefill_core
        ordinary = stage is LoopOp.CORE and cross and mixed_prefill
        deferred: list[ReadyWork] = []
        # A prefill admitted later in the first pass can legalize cross-depth
        # decode num_tokens even when the worker has no pure cross-depth decode path.
        for source in (items, deferred):
            for item in source:
                if not budget or len(chosen) == slots:
                    break
                owner = item.request_id
                key = owner, item.depth
                if key in keys:
                    continue
                count = item.token_count
                if item.prefill:
                    if not prefill_slots:
                        continue
                    if not item.reserved:
                        count = self._clip_entry_tokens(
                            item, min(count, budget, prefill_tokens, entry_capacity)
                        )
                    if count > prefill_tokens:
                        continue
                if not 0 < count <= budget:
                    continue
                different = item.depth != anchor.depth
                if stage is LoopOp.CORE:
                    if blockwise and self._block_key(item) != block:
                        continue
                    if different:
                        if (
                            not cross
                            or self._in_speculative_block(item)
                            or self._in_speculative_block(anchor)
                        ):
                            continue
                        if (
                            self.packed_decode.enabled
                            and not anchor.prefill
                            and not item.prefill
                            and item.token_count == 1
                        ):
                            pass
                        elif not self.packed_decode.interleave_prefill and (
                            not mixed_prefill or not item.reserved or item.draft_coda
                        ):
                            continue
                    if (
                        self.packed_decode.enabled
                        and (cross or different or mixed_depth)
                        and not self._eligible_packed_decode(item)
                    ):
                        continue
                    if (
                        (different or mixed_depth)
                        and not self.packed_decode.interleave_prefill
                        and not (
                            contains_prefill
                            or item.prefill
                            or (
                                self.packed_decode.enabled
                                and not anchor.prefill
                                and not item.prefill
                            )
                            or mixed_prefill
                            and ordinary
                            and is_ordinary_decode(item)
                        )
                    ):
                        if source is items and mixed_prefill:
                            deferred.append(item)
                        continue
                    if owner in owners and not (
                        different and mixed_prefill and owners[owner].prefill and item.prefill
                    ):
                        continue
                elif owner in owners or (
                    stage is LoopOp.CODA and coda_key(item, item.draft_coda) != coda
                ):
                    continue
                taken = item if count == item.token_count else item._replace(token_count=count)
                chosen.append(taken)
                chosen_tokens += count
                keys.add(key)
                owners[owner] = item
                budget -= count
                if item.prefill:
                    contains_prefill = True
                    prefill_tokens -= count
                    prefill_slots -= 1
                    if not item.reserved:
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
        return (
            not item.prefill
            and item.token_count == 1
            and not (self.context.block_verification_enabled and item.in_speculative_block)
            and (max_prio is None or item.priority_key <= max_prio)
        )

    def _ordered_core_groups(
        self, groups: list[_CoreGroup], *, cross: bool, full_only: bool
    ) -> list[_CoreGroup]:
        if not full_only:
            if self.context.core_fcfs:
                # Drain admitted mid-pass work before starting depth-0 work or admitting waiters.
                return sorted(groups, key=lambda g: (not g.work[0].running, -g.depth))
            piggyback_coda_bus = self._has_piggyback_candidates
            return sorted(
                groups,
                key=lambda g: (
                    g.work[0].priority_key,
                    self._is_deferrable_solo_verify(g.work),
                    not (
                        piggyback_coda_bus
                        and any(self._produces_ordinary_target_coda(i) for i in g.work)
                    ),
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

    def _append_other_depths(
        self,
        ordered: list[ReadyWork],
        anchor_depth: int,
        *,
        filter_packed: bool,
        sort_by_priority: bool,
    ) -> list[ReadyWork]:
        preserve_draft = self._has_piggyback_candidates and any(
            self._produces_ordinary_target_coda(i) for i in ordered
        )
        merged = [
            *ordered,
            *(
                i
                for i in self.queues.ready_core_work
                if i.depth != anchor_depth
                and (not filter_packed or self._eligible_packed_decode(i))
                and not (preserve_draft and i.reserved and i.draft_eligible)
            ),
        ]
        if sort_by_priority:
            merged.sort(key=lambda i: i.priority_key)
        return merged

    def _pack_cross_depth_decode_group(
        self, group: _CoreGroup, *, needs_filter: bool, require_multiple_depths: bool
    ) -> _PackedBatch:
        q = self.queues
        ordered = (
            [i for i in group.work if self._eligible_packed_decode(i)]
            if needs_filter
            else group.work
        )
        if not ordered:
            return _PackedBatch([], 0, False, False)
        if len(group.work) < len(q.ready_core_work):
            ordered = self._append_other_depths(
                ordered,
                group.depth,
                filter_packed=needs_filter,
                sort_by_priority=self.context.priority_policy,
            )
        # Each packed decode has one single-token row per request.
        limit = min(self.max_num_tokens, self.max_num_spans)
        work = ordered[:limit]
        return _PackedBatch(
            work,
            len(work),
            len(work) == limit,
            has_multiple_depths(work) if require_multiple_depths else False,
        )

    def _pack_core_group(
        self,
        group: _CoreGroup,
        *,
        cross: bool,
        preferred: set[int] | None = None,
        required_work: ReadyWork | None = None,
        guard_waiter_window: bool = False,
    ) -> _PackedBatch:
        q = self.queues
        ordered = group.work
        if cross and len(group.work) < len(q.ready_core_work):
            ordered = self._append_other_depths(
                ordered,
                group.depth,
                filter_packed=False,
                sort_by_priority=(
                    self.context.priority_policy
                    and (self.packed_decode.enabled or self.packed_decode.interleave_prefill)
                ),
            )
        if preferred:
            ordered = sorted(ordered, key=lambda i: id(i) not in preferred)
        if required_work is not None:
            ordered = [required_work, *(i for i in ordered if i is not required_work)]
        if required_work is None and ordered is group.work:
            return self._pack_in_order(ordered, guard_waiter_window=guard_waiter_window)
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
                tokens, spans = q.core_tokens, q.core_spans
                summary = q.packed_core_summary
                if self.context.core_fcfs and summary is not None:
                    # Waiting prefill entries are each clipped against the same
                    # shared capacity. Remove the excess from the token upper
                    # bound before deciding whether a full pack is possible.
                    tokens -= max(0, summary.waiting_prefill_tokens - self.prefill_capacity)
            if not is_full(tokens, spans, self.max_num_tokens, self.max_num_spans):
                return
        preferred = {id(i) for i in prefer} if prefer else None
        groups = self.core_groups
        if len(groups) > 1 and not preferred and required_work is None:
            groups = self._ordered_core_groups(groups, cross=cross, full_only=full_only)
        needs_filter = packed and self.packed_decode.eligible_decode_count < len(q.ready_core_work)
        guard_waiters = (
            self.packed_decode.guard_waiter_window and required_work is None and not cross
        )
        isolate_optimistic = self.context.optimistic_adaptive_enabled and any(
            d.prefill or d.decode_tokens != d.decode_spans for d in q.nonempty_core_queues
        )
        for group in groups:
            if require_prefill and not q.core_by_depth[group.depth].prefill:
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
            if packed and group_cross and required_work is None and not preferred:
                batch = self._pack_cross_depth_decode_group(
                    group,
                    needs_filter=needs_filter,
                    require_multiple_depths=require_multiple_depths,
                )
            else:
                batch = self._pack_core_group(
                    group,
                    cross=group_cross,
                    preferred=preferred,
                    required_work=required_work,
                    guard_waiter_window=guard_waiters,
                )
            if not batch.work:
                continue
            if isolate_optimistic:
                work = self._isolate_optimistic_adaptive_decode(batch.work, required_work)
                if work is not batch.work:
                    if not work:
                        continue
                    tokens = total_tokens(work)
                    batch = _PackedBatch(
                        work,
                        tokens,
                        is_full(tokens, len(work), self.max_num_tokens, self.max_num_spans),
                        has_multiple_depths(work),
                    )
            if full_only and not batch.is_full:
                continue
            if require_multiple_depths and not batch.has_multiple_depths:
                continue
            yield batch.work

    def _isolate_optimistic_adaptive_decode(
        self, work: list[ReadyWork], required_work: ReadyWork | None
    ) -> list[ReadyWork]:
        """Keep unconfirmed optimistic adaptive decodes out of incompatible batches."""
        if not any(item.prefill or item.token_count != 1 for item in work) or not any(
            is_optimistic_adaptive_decode(item) for item in work
        ):
            return work
        if required_work is not None and is_optimistic_adaptive_decode(required_work):
            return [item for item in work if not item.prefill and item.token_count == 1]
        return [item for item in work if not is_optimistic_adaptive_decode(item)]

    @property
    def best_core_pack(self) -> list[ReadyWork]:
        if self._best_core_pack_cache is None:
            self._best_core_pack_cache = next(self._core_packs(cross=self.allow_cross_depth), [])
        return self._best_core_pack_cache

    def fallback_order(self) -> tuple[ScheduleOp, ...]:
        q = self.queues
        if self.context.piggyback_draft_coda:
            packs = (self.coda_pack, self.best_core_pack, self.prelude_pack)
            non_empty = [(op, work) for op, work in zip(FALLBACK_OPS, packs, strict=True) if work]
            if len(non_empty) > 1:
                min_prio = min(work[0].priority_key for _, work in non_empty)
                ordered = sorted(
                    non_empty,
                    key=lambda pair: (
                        pair[1][0].priority_key > min_prio,
                        *self._piggyback_defer_rank(pair[1]),
                    ),
                )
                return tuple(op for op, _ in ordered) + tuple(
                    op for op in FALLBACK_OPS if all(op is not o for o, _ in ordered)
                )
        elif self.context.block_verification_enabled:
            if (
                not q.coda.ordered_work
                and q.prelude.prefill
                and self._prelude_pack_batch.is_full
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
                if any(self._in_speculative_block(i) for _, work in peers for i in work):
                    winner, _ = max(peers, key=lambda p: len(p[1]))
                    return (winner, *(op for op in FALLBACK_OPS if op is not winner))
        return FALLBACK_OPS

    @staticmethod
    def _predict_first_core_work(item: ReadyWork) -> ReadyWork | None:
        if not item.can_enter_core0:
            return None
        return item._replace(op=LoopOp.CORE, depth=0, reserved=True)

    @staticmethod
    def _exits_to_coda(item: ReadyWork, target_key: CodaKey, step_limit: int) -> bool:
        if not (item.reserved and item.is_head_span) or item.draft_eligible:
            return False
        draft = item.proposes_standalone_draft
        if step_limit == 1:
            exits = draft or (not item.adaptive and item.depth + 1 == item.depth_limit)
        else:
            exits = (
                not draft
                and is_ordinary_decode(item)
                and 0 < item.depth_limit - item.depth <= step_limit
            )
        return exits and coda_key(item, draft) == target_key

    @staticmethod
    def _prelude_continuation(item: ReadyWork) -> ReadyWork:
        return ReadyWork(
            item.request_id,
            LoopOp.PRELUDE,
            0,
            1,
            False,
            item.priority_key,
            item.ready_since_dispatch,
            item.arrival_time,
            item.chunk_id + 1,
            item.token_start + item.token_count,
            True,
            False,
            item.depth_limit,
        )

    def _prelude_target_extent(self, target: list[ReadyWork], ready_rows: int) -> tuple[int, int]:
        rows, slots = ready_rows, len(target)
        capacity = self.prefill_capacity - sum(
            i.token_count for i in target if i.prefill and not i.reserved
        )
        for _, count in self.prelude_extensions(target, capacity, work_tokens=ready_rows):
            rows += count
            slots += 1
        return rows, slots

    @staticmethod
    def _contains_required_work(work: Sequence[ReadyWork], required_work: ReadyWork) -> bool:
        return any(
            i.request_id == required_work.request_id
            and i.depth == required_work.depth
            and (
                not required_work.reserved
                or (i.reserved and i.token_start == required_work.token_start)
            )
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

    def _is_core_coda_merge_valid(
        self,
        target: list[ReadyWork],
        work: list[ReadyWork],
        *,
        target_key: CodaKey | None = None,
        target_tokens: int | None = None,
        step_limit: int = 1,
    ) -> bool:
        if not work or not target:
            return False
        if self.context.priority_policy:
            coda_priority = self.queues.coda.ordered_work[0].priority_key
            if any(item.priority_key > coda_priority for item in work):
                return False
        if target_key is None:
            head = target[0]
            target_key = coda_key(head, head.draft_coda)
        incoming = [i for i in work if self._exits_to_coda(i, target_key, step_limit)]
        if not incoming or (step_limit > 1 and len(incoming) != len(work)):
            return False
        return self._merge_saves_and_fits(
            ScheduleOp.CORE_FOR_CODA_MERGE,
            target,
            incoming,
            ready_rows=total_tokens(target) if target_tokens is None else target_tokens,
            incoming_rows=total_tokens(incoming),
        )

    def _is_prelude_refill_valid(
        self,
        target: list[ReadyWork],
        work: list[ReadyWork],
        *,
        target_tokens: int | None = None,
        predicted: dict[int, ReadyWork | None] | None = None,
    ) -> bool:
        if not work or not target:
            return False
        key = self._block_key(target[0])
        incoming = []
        for item in work:
            next_item = (
                predicted[id(item)]
                if predicted is not None and id(item) in predicted
                else self._predict_first_core_work(item)
            )
            if next_item is not None and self._block_key(next_item) == key:
                incoming.append(next_item)
        if not incoming:
            return False
        return self._merge_saves_and_fits(
            ScheduleOp.PRELUDE_FOR_CORE_REFILL,
            target,
            incoming,
            ready_rows=total_tokens(target) if target_tokens is None else target_tokens,
            incoming_rows=total_tokens(incoming),
        )

    def _core_for_coda_merge_candidates(self) -> Iterator[BatchCandidate]:
        q = self.queues
        c = self.context
        known_exits = bool(q.exits_by_coda)
        # Keep refill and first-token delivery eligible without another CORE round.
        can_wait = not (q.prelude.ordered_work or q.coda.prefill)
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
                exits = [i for i in q.exits_by_coda.get(key, ()) if i.is_head_span]
                if not exits:
                    continue
                target_tokens = total_tokens(target)
                for work in self._core_packs(cross=self.allow_cross_depth, prefer=exits):
                    if self._is_core_coda_merge_valid(
                        target, work, target_key=key, target_tokens=target_tokens
                    ):
                        yield BatchCandidate(work, target)
        if not can_wait:
            return
        head = q.coda.ordered_work[0]
        if head.draft_coda or self._in_speculative_block(head):
            return
        # Leave a dispatch for CODA before the oldest waiter ages.
        assert stats.oldest_ready_dispatch is not None
        steps_left = stats.oldest_ready_dispatch + c.base_aging_steps - c.num_dispatches
        step_limit = min(c.num_loops, steps_left - 1)
        if step_limit > 1:
            key = coda_key(head, False)
            target = q.coda_by_key[key]
            target_tokens = total_tokens(target)
            for work in self._core_packs(cross=False):
                if self._is_core_coda_merge_valid(
                    target,
                    work,
                    target_key=key,
                    target_tokens=target_tokens,
                    step_limit=step_limit,
                ):
                    yield BatchCandidate(work, target, coda_step_limit=step_limit)

    def _prelude_for_core_refill_candidates(self) -> Iterator[BatchCandidate]:
        q = self.queues
        core0 = q.core_by_depth[0]
        if is_full(
            core0.num_ready_tokens,
            len(core0.ordered_work),
            self.max_num_tokens,
            self.max_num_spans,
        ):
            return
        predicted = {id(i): self._predict_first_core_work(i) for i in q.prelude.ordered_work}
        groups = (
            (core0.ordered_work,)
            if not self.context.block_verification_enabled
            else (g.work for g in self.core_groups if g.depth == 0)
        )
        for group in groups:
            target_batch = self._pack_in_order(group)
            target = target_batch.work
            if not target:
                continue
            if self._is_prelude_refill_valid(
                target,
                self.prelude_pack,
                target_tokens=target_batch.token_count,
                predicted=predicted,
            ):
                yield BatchCandidate(self.prelude_pack, target)
            # A blocked later chunk or a different verification width at
            # the head need not hide a ready producer.
            block = self._block_key(target[0])
            eligible = [
                i
                for i in q.prelude.ordered_work
                if (succ := predicted[id(i)]) is not None and self._block_key(succ) == block
            ]
            if eligible and len(eligible) != len(q.prelude.ordered_work):
                ids = {id(i) for i in eligible}
                ordered = chain(eligible, (i for i in q.prelude.ordered_work if id(i) not in ids))
                work = self.pack(ordered, reserve=True)
                if self._is_prelude_refill_valid(
                    target,
                    work,
                    target_tokens=target_batch.token_count,
                    predicted=predicted,
                ):
                    yield BatchCandidate(work, target)

    def _coda_for_prelude_merge_candidates(self) -> Iterator[BatchCandidate]:
        q = self.queues
        op = ScheduleOp.CODA_FOR_PRELUDE_MERGE
        if not q.prelude.prefill and q.prelude.decode_spans >= min(
            self.max_num_tokens, self.max_num_spans
        ):
            return  # Ready one-token decode entries already fill the next PRELUDE.
        target_batch = self._prelude_pack_batch
        target = target_batch.work
        if not target or target_batch.is_full:
            return
        ready_rows = target_batch.token_count
        target_extent = self._prelude_target_extent(target, ready_rows)
        for (width, draft), group in q.coda_by_key.items():
            if width is not None or draft:
                continue
            producers = [i for i in group if i.continues_to_prelude]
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
        if candidate.require_prefill and not any(i.prefill for i in work):
            return False
        if op is ScheduleOp.AGING_SUBMIT:
            required_work = candidate.required_work
            assert required_work is not None
            return self._contains_required_work(work, required_work)
        if op is ScheduleOp.SAME_DEPTH_CORE_FULL:
            return self.is_batch_full(work)
        if op is ScheduleOp.CROSS_DEPTH_CORE_FULL:
            return self.is_batch_full(work) and has_multiple_depths(work)
        if op is ScheduleOp.PRELUDE_FOR_CORE_REFILL:
            return self._is_prelude_refill_valid(candidate.merge_target, work)
        if op is ScheduleOp.CORE_FOR_CODA_MERGE:
            return self._is_core_coda_merge_valid(
                candidate.merge_target, work, step_limit=candidate.coda_step_limit
            )
        return True

    def _aging_candidates(self) -> Iterator[BatchCandidate]:
        q = self.queues
        packed = self.packed_decode
        for aged in q.aging_candidates(promote_waiter=packed.aged_waiter is not None):
            if aged.op is LoopOp.CORE:
                cross = self.allow_cross_depth and not (
                    packed.enabled and (aged.prefill or not self._eligible_packed_decode(aged))
                )
                for work in self._core_packs(cross=cross, required_work=aged):
                    if self._contains_required_work(work, aged):
                        yield BatchCandidate(work, required_work=aged)
            else:
                items = (
                    q.prelude.ordered_work
                    if aged.op is LoopOp.PRELUDE
                    else q.coda_by_key[coda_key(aged, aged.draft_coda)]
                )
                ordered = chain((aged,), (i for i in items if i is not aged))
                work = self.pack(ordered, reserve=True, required_work=aged)
                if self._contains_required_work(work, aged):
                    yield BatchCandidate(work, required_work=aged)

    def _same_depth_core_full_candidates(self) -> Iterator[BatchCandidate]:
        q = self.queues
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
                self.context.core_fcfs
                and work[0].depth == 0
                and has_deeper_core
                and not work[-1].running
            ):
                continue
            yield BatchCandidate(work)

    def _core_best_effort_candidates(self) -> Iterator[BatchCandidate]:
        packed = self.packed_decode
        for work in self._core_packs(
            cross=False, required_work=packed.aged_waiter, require_prefill=True
        ):
            if any(
                item.prefill
                and (not packed.running_prefill_only or item.running)
                and (
                    packed.min_priority is None
                    or item.priority_key <= packed.min_priority
                    or item is packed.aged_waiter
                )
                for item in work
            ):
                has_running_prefill = any(item.prefill and item.running for item in work)
                yield BatchCandidate(
                    work,
                    required_work=packed.aged_waiter,
                    require_prefill=not has_running_prefill,
                )
                break
        if self.best_core_pack:
            yield BatchCandidate(self.best_core_pack)

    def _cross_depth_core_full_candidates(self) -> Iterator[BatchCandidate]:
        for work in self._core_packs(cross=True, full_only=True, require_multiple_depths=True):
            yield BatchCandidate(work)

    def candidates(self, op: ScheduleOp) -> Iterable[BatchCandidate]:
        """Return pre-reservation valid candidates for ``op`` in priority order."""
        q = self.queues
        if op is ScheduleOp.AGING_SUBMIT:
            if q._overdue is None and self.packed_decode.aged_waiter is None:
                return ()
            return self._aging_candidates()
        if op is ScheduleOp.SAME_DEPTH_CORE_FULL:
            if not q.ready_core_work or not is_full(
                q.core_tokens, q.core_spans, self.max_num_tokens, self.max_num_spans
            ):
                return ()
            return self._same_depth_core_full_candidates()
        if op is ScheduleOp.CORE_BEST_EFFORT:
            if not q.ready_core_work:
                return ()
            packed = self.packed_decode
            # AGING_SUBMIT already tried the same KV-blocked FCFS head.
            if (
                packed.enabled
                and packed.prefer_prefill
                and not (self.context.core_fcfs and packed.aged_waiter is not None)
            ):
                return self._core_best_effort_candidates()
            return (BatchCandidate(work),) if (work := self.best_core_pack) else ()
        if op is ScheduleOp.CROSS_DEPTH_CORE_FULL:
            packed = self.packed_decode
            if (
                not self.allow_cross_depth
                or len(q.nonempty_core_queues) < 2
                or (packed.enabled and packed.prefer_prefill)
            ):
                return ()
            return self._cross_depth_core_full_candidates()
        if op is ScheduleOp.CORE_FOR_CODA_MERGE:
            if q.coda.ordered_work and q.ready_core_work:
                return self._core_for_coda_merge_candidates()
            return ()
        if op is ScheduleOp.PRELUDE_FOR_CORE_REFILL:
            if q.prelude.ordered_work and q.core_by_depth[0].ordered_work:
                return self._prelude_for_core_refill_candidates()
            return ()
        if op is ScheduleOp.CODA_FOR_PRELUDE_MERGE:
            if q.coda_may_continue and q.prelude.ordered_work:
                return self._coda_for_prelude_merge_candidates()
            return ()
        if op is ScheduleOp.CODA_SUBMIT:
            return (
                (BatchCandidate(work),) if q.coda.ordered_work and (work := self.coda_pack) else ()
            )
        if op is ScheduleOp.PRELUDE_SUBMIT:
            return (
                (BatchCandidate(work),)
                if q.prelude.ordered_work and (work := self.prelude_pack)
                else ()
            )
        return ()
