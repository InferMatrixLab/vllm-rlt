"""Build and validate V1 batches without consuming work or reserving KV."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import chain
from typing import TYPE_CHECKING

from vllm_rlt.core.loop import LoopOp
from vllm_rlt.core.ready_queue import (
    CodaKey,
    ReadyQueueView,
    ReadyWork,
    block_batch_key,
    coda_key,
    ordinary_decode,
)
from vllm_rlt.core.scheduling_policy import (
    FALLBACK_OPS,
    ScheduleOp,
    dispatch_saving,
    estimate_batches,
    is_full,
)

if TYPE_CHECKING:
    from vllm_rlt.core.scheduler import LoopScheduler
    from vllm_rlt.core.state import _SpanProgress


@dataclass(slots=True)
class Candidate:
    work: list[ReadyWork]
    # For a merge, retain the ready side of the proposed successor dispatch.
    target: list[ReadyWork] = field(default_factory=list)
    required: ReadyWork | None = None


def total_tokens(items: Iterable[ReadyWork]) -> int:
    return sum(item.token_count for item in items)


class V1BatchBuilder:
    """Propose ordered dispatches against one view of the ready queues."""

    def __init__(
        self, scheduler: LoopScheduler, queues: ReadyQueueView, prefill_capacity: int
    ) -> None:
        self.scheduler = scheduler
        self.queues = queues
        self.config = scheduler.options
        self.tokens = scheduler.max_num_scheduled_tokens
        self.slots = scheduler.max_num_seqs
        self.prefill_capacity = prefill_capacity
        self.can_cross = self.config.v1_enable_cross_depth and (
            scheduler._mixed_prefill_core or scheduler.decode_pipeline
        )
        self.best_cross = self.can_cross and self.config.v1_enable_full_core

    def full(self, work: Sequence[ReadyWork]) -> bool:
        return is_full(total_tokens(work), len(work), self.tokens, self.slots)

    @cached_property
    def core_groups(self) -> list[list[ReadyWork]]:
        groups: Iterable[list[ReadyWork]]
        if self.scheduler.speculative_tokens == 1:
            groups = [d.ordered for d in self.queues.active_core_depths]
        else:
            by_key: defaultdict[tuple[int, tuple[int, bool] | None], list[ReadyWork]] = defaultdict(
                list
            )
            for item in self.queues.core_work:
                by_key[item.depth, block_batch_key(item)].append(item)
            groups = by_key.values()
        # Among equally entitled heads, choose the one waiting longest.
        return sorted(
            groups,
            key=lambda group: (
                group[0].rank,
                group[0].since,
                group[0].request_order(),
            ),
        )

    @cached_property
    def prelude_pack(self) -> list[ReadyWork]:
        queue = self.queues.prelude
        if not queue.prefill:
            work, _ = self._take_work(queue.decode)
            return work
        return self.pack(queue.ordered, reserve=True)

    def _take_work(self, candidates: Iterable[ReadyWork]) -> tuple[list[ReadyWork], bool]:
        chosen: list[ReadyWork] = []
        prefill_capacity = self.prefill_capacity
        budget = self.tokens
        keys: set[tuple[str, int]] = set()
        for item in candidates:
            if not budget or len(chosen) == self.slots:
                break
            key = item.state.request.request_id, item.depth
            if key in keys:
                continue
            rows = item.token_count
            if item.progress is None:
                rows = min(rows, budget, prefill_capacity) if item.prefill else min(rows, budget)
            if not 0 < rows <= budget:
                continue
            keys.add(key)
            chosen.append(item if rows == item.token_count else replace(item, token_count=rows))
            budget -= rows
            if item.progress is None and item.prefill:
                prefill_capacity -= rows
        return chosen, budget == 0 or len(chosen) == self.slots

    @cached_property
    def coda_pack(self) -> list[ReadyWork]:
        groups = self.queues.coda_by_key
        if len(groups) <= 1:
            return self.pack(self.queues.coda.ordered)
        group = min(
            groups.values(),
            key=lambda group: (
                group[0].rank,
                -min(len(group), self.slots),
                -min(total_tokens(group), self.tokens),
                group[0].since,
                group[0].request_order(),
            ),
        )
        return self.pack(group)

    def _decode_room(
        self, candidates: list[ReadyWork], required: ReadyWork | None
    ) -> tuple[int, int]:
        """Reserve both dimensions before slicing the first prefill entry."""
        first = required or candidates[0]
        stage = first.op
        minimum = first.token_count if first.prefill and first.progress is not None else 1
        room = max(0, min(self.tokens - minimum, self.slots - 1))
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
                        or (self.config.v1_enable_cross_depth and s._mixed_prefill_core)
                    )
                )
            )
        }
        local = min(room, len(decodes))
        downstream = 0
        if local < room and stage is LoopOp.PRELUDE and s._mixed_prefill_core:
            owners = {i.request_id for i in candidates}
            downstream = sum(
                ordinary_decode(i) and i.request_id not in owners
                for i in self.queues.core[0].decode
            )
        return local, min(room - local, downstream)

    def reservation_room(
        self, work: list[ReadyWork], required: ReadyWork | None = None
    ) -> tuple[int, int, int]:
        local = downstream = 0
        if self.config.v1_enable_decode_reservation and any(i.prefill for i in work):
            local, downstream = self._decode_room(work, required)
        return self.tokens - downstream, self.slots - downstream, local

    def prelude_extensions(
        self, work: list[ReadyWork], prefill_capacity: int, required: ReadyWork | None = None
    ) -> Iterator[tuple[ReadyWork, int]]:
        """Plan consecutive prompt chunks in spare PRELUDE space, in owner order."""
        s = self.scheduler
        if not s._mixed_prefill_core or not any(i.prefill for i in work):
            return
        tokens, slots, _ = self.reservation_room(work, required)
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
            end = last.start + last.token_count if last else state.request.num_computed_tokens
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
        required: ReadyWork | None = None,
    ) -> list[ReadyWork]:
        """Greedy same-stage packing. Only unreserved entries can change size."""
        items = candidates if isinstance(candidates, list) else list(candidates)
        if not items:
            return []
        s = self.scheduler
        budget, slots, local = (
            self.reservation_room(items, required) if reserve else (self.tokens, self.slots, 0)
        )
        prefill_tokens, prefill_slots = budget - local, slots - local
        entry_capacity = self.prefill_capacity
        chosen: list[ReadyWork] = []
        owners: dict[str, ReadyWork] = {}
        keys = set()
        anchor = items[0]
        stage = anchor.op
        block = block_batch_key(anchor)
        coda = None
        if stage is LoopOp.CODA:
            assert anchor.progress is not None
            coda = coda_key(anchor, anchor.progress.draft_coda, unified=s._unified_coda)
        mixed_depth = contains_prefill = False
        ordinary = True
        deferred: list[ReadyWork] = []
        # A prefill admitted later in the first pass can legalize cross-depth
        # decode rows even when the worker has no pure cross-depth decode path.
        for source in (items, deferred):
            for item in source:
                if not budget or len(chosen) == slots:
                    return chosen
                owner = item.request_id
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
                    if block_batch_key(item) != block:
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
                                or parent.progress.start >= item.progress.start  # type: ignore[union-attr]
                            ):
                                continue
                        elif (
                            not s._mixed_prefill_core
                            or item.progress is None
                            or item.progress.draft_coda
                        ):
                            continue
                    if (
                        (different or mixed_depth)
                        and not s.decode_pipeline
                        and not (
                            contains_prefill
                            or item.prefill
                            or s._cross_depth_decode
                            and ordinary
                            and ordinary_decode(item)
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
                ordinary = ordinary and ordinary_decode(item)
        return chosen

    def _core_packs(
        self,
        *,
        cross: bool,
        full_only: bool = False,
        prefer: Iterable[ReadyWork] = (),
        required: ReadyWork | None = None,
    ) -> Iterator[list[ReadyWork]]:
        q = self.queues
        if full_only and not is_full(
            q.core_stats.ready_tokens, q.core_stats.ready_slots, self.tokens, self.slots
        ):
            return
        preferred = {id(i) for i in prefer}
        groups = self.core_groups
        if len(groups) > 1 and not full_only and not preferred and required is None:
            groups = sorted(
                groups,
                key=lambda g: (g[0].rank, -min(len(g), self.slots), -g[0].depth, g[0].since),
            )
        elif len(groups) > 1 and cross and not preferred and required is None:
            groups = sorted(
                groups,
                key=lambda g: (
                    g[0].rank,
                    -min(total_tokens(g), self.tokens),
                    -min(len(g), self.slots),
                    g[0].since,
                    g[0].request_order(),
                ),
            )
        for group in groups:
            if not cross and full_only and not self.full(group):
                continue
            if required is not None and not any(i is required for i in group):
                continue
            if preferred and not any(id(i) in preferred for i in group):
                continue
            ordered = group
            if cross and len(group) < len(q.core_work):
                ordered = [*group, *(i for i in q.core_work if i.depth != group[0].depth)]
            if preferred:
                ordered = sorted(ordered, key=lambda i: id(i) not in preferred)
            if required is not None:
                ordered = [required, *(i for i in ordered if i is not required)]
            if required is None and len(ordered) == len(group):
                # A single execution class at one depth needs just the shared budget/owner packer.
                work, full = self._take_work(ordered)
            else:
                work = self.pack(
                    ordered, cross=cross, reserve=required is not None, required=required
                )
                full = full_only and self.full(work)
            if work and (not full_only or full):
                yield work

    @cached_property
    def best_core_pack(self) -> list[ReadyWork]:
        return next(self._core_packs(cross=self.best_cross), [])

    def fallback_order(self) -> tuple[ScheduleOp, ...]:
        q = self.queues
        if self.scheduler.decode_pipeline:
            # A requested one-token pipeline prepares its own draft input
            # before validating the parent. It does not require a CORE refill.
            if (
                q.core_work
                and not q.coda.ordered
                and any(
                    i.state.spans
                    and i.rank <= q.core_work[0].rank
                    and self.scheduler._lookahead_token(i.state) is not None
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
                not q.coda.ordered
                and q.prelude.prefill
                and self.full(self.prelude_pack)
                and any(item.prefill for item in self.prelude_pack)
                and (
                    not (core := self.best_core_pack)
                    or not self.full(core)
                    and self.prelude_pack[0].rank <= core[0].rank
                )
            ):
                return (
                    ScheduleOp.CODA_SUBMIT,
                    ScheduleOp.PRELUDE_SUBMIT,
                    ScheduleOp.CORE_BEST_EFFORT,
                )
            if sum(map(bool, (q.coda.ordered, q.core_work, q.prelude.ordered))) > 1:
                packs = (self.coda_pack, self.best_core_pack, self.prelude_pack)
                rank = min(work[0].rank for work in packs if work)
                peers = [
                    (op, work)
                    for op, work in zip(FALLBACK_OPS, packs, strict=True)
                    if work and work[0].rank == rank and not any(i.prefill for i in work)
                ]
                if any(
                    i.progress is not None and i.progress.block is not None
                    for _, work in peers
                    for i in work
                ):
                    winner, _ = max(peers, key=lambda p: len(p[1]))
                    return (winner, *(op for op in FALLBACK_OPS if op is not winner))
        return FALLBACK_OPS

    def _new_progress(self, item: ReadyWork) -> _SpanProgress | None:
        if item.progress is not None:
            return item.progress
        state = item.state
        last = next(reversed(state.spans.values()), None)
        start = last.start + last.token_count if last else state.request.num_computed_tokens
        return self.scheduler._entry_progress(
            state,
            item.token_count,
            start,
            self.scheduler._pending_coda(state),
        )

    def _core0(self, item: ReadyWork) -> ReadyWork | None:
        work = self._new_progress(item)
        if work is None or work.awaiting_coda_at is not None:
            return None
        previous = None
        for previous_work in item.state.spans.values():
            if previous_work is work or previous_work.start == work.start:
                break
            previous = previous_work
        if previous is not None and previous.completed_depth < 0:
            return None
        return ReadyWork(
            item.state, work, LoopOp.CORE, 0, work.token_count, work.prefill, item.rank, item.since
        )

    def _exits_to_coda(self, item: ReadyWork, target_key: CodaKey) -> bool:
        w = item.progress
        if w is None or next(iter(item.state.spans.values())) is not w:
            return False  # An earlier chunk owns the next commit position.
        draft = self.scheduler._proposes_draft(w)
        return (draft or (not w.adaptive and item.depth + 1 == w.depth_limit)) and (
            coda_key(item, draft, unified=self.scheduler._unified_coda) == target_key
        )

    def _continues_to_prelude(self, item: ReadyWork) -> bool:
        w, req = item.progress, item.state.request
        params = req.sampling_params
        assert w is not None and params is not None
        next_depth = req.loop_params.target_loops or self.scheduler.layout.num_loops
        return not (
            not w.produces_token
            or w.draft_coda
            or w.tentative
            or w.block is not None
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

    def valid(self, op: ScheduleOp, candidate: Candidate, work: list[ReadyWork]) -> bool:
        if not work:
            return False
        if op is ScheduleOp.AGING_SUBMIT:
            required = candidate.required
            assert required is not None
            return any(
                i.state is required.state
                and i.depth == required.depth
                and (required.progress is None or i.progress is required.progress)
                for i in work
            )
        if op in (ScheduleOp.SAME_DEPTH_CORE_FULL, ScheduleOp.CROSS_DEPTH_CORE_FULL):
            return self.full(work) and (
                op is ScheduleOp.SAME_DEPTH_CORE_FULL or len({i.depth for i in work}) > 1
            )
        target = candidate.target
        if not target:
            return True
        head = target[0]
        if op is ScheduleOp.CORE_FOR_CODA_MERGE:
            assert head.progress is not None
            coda = coda_key(head, head.progress.draft_coda, unified=self.scheduler._unified_coda)
            incoming = [i for i in work if self._exits_to_coda(i, coda)]
        elif op is ScheduleOp.PRELUDE_FOR_CORE_REFILL:
            key = block_batch_key(head)
            incoming = [
                next_i
                for i in work
                if (next_i := self._core0(i)) is not None and block_batch_key(next_i) == key
            ]
        else:
            incoming = [
                ReadyWork(i.state, None, LoopOp.PRELUDE, 0, 1, False, i.rank, i.since)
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
            dispatch_saving(
                target_rows, target_slots, incoming_rows, len(incoming), self.tokens, self.slots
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
            limit = estimate_batches(target_rows, target_slots, self.tokens, self.slots)
            if limit == 1:
                return True  # Saving, uniform CODA class and distinct owners prove the fit.
            # In FCFS order each whole span goes in the earliest batch with room.
            budgets = [[self.tokens, self.slots] for _ in range(limit)]
            for item in sorted(combined, key=ReadyWork.request_order):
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
            tokens, slots, _ = self.reservation_room(combined)
            return target_rows + incoming_rows <= tokens and target_slots + len(incoming) <= slots
        return True

    def candidates(self, op: ScheduleOp) -> Iterator[Candidate]:
        q = self.queues
        if op is ScheduleOp.AGING_SUBMIT:
            aged = q.oldest_overdue_work()
            if aged is None:
                return
            if aged.op is LoopOp.CORE:
                for work in self._core_packs(cross=self.best_cross, required=aged):
                    yield Candidate(work, required=aged)
            else:
                items = (
                    q.prelude.ordered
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
                yield Candidate(self.pack(ordered, reserve=True, required=aged), required=aged)
        elif op is ScheduleOp.SAME_DEPTH_CORE_FULL:
            for work in self._core_packs(cross=False, full_only=True):
                yield Candidate(work)
        elif op is ScheduleOp.CORE_BEST_EFFORT:
            if self.best_core_pack:
                yield Candidate(self.best_core_pack)
        elif op is ScheduleOp.CROSS_DEPTH_CORE_FULL:
            if (
                not self.best_cross
                or not is_full(
                    q.core_stats.ready_tokens, q.core_stats.ready_slots, self.tokens, self.slots
                )
                or len(q.active_core_depths) < 2
            ):
                return
            for work in self._core_packs(cross=True, full_only=True):
                yield Candidate(work)
        elif op is ScheduleOp.CORE_FOR_CODA_MERGE:
            stats = q.coda.stats
            if not stats.ready_slots or not q.core_stats.known_exit_slots:
                return
            if len(q.coda_by_key) == 1 and not dispatch_saving(
                stats.ready_tokens, stats.ready_slots, 1, 1, self.tokens, self.slots
            ):
                return  # Even one exit would add a dispatch to this sampler class.
            for key, target in q.coda_by_key.items():
                exits = [
                    i
                    for i in q.exits_by_coda.get(key, ())
                    if next(iter(i.state.spans.values())) is i.progress
                ]
                if exits:
                    for work in self._core_packs(cross=self.can_cross, prefer=exits):
                        yield Candidate(work, target)
        elif op is ScheduleOp.PRELUDE_FOR_CORE_REFILL:
            core0 = q.core[0]
            if not q.prelude.ordered or not core0.ordered:
                return
            stats = core0.stats
            if is_full(stats.ready_tokens, stats.ready_slots, self.tokens, self.slots):
                return
            groups = (
                (core0.ordered,)
                if self.scheduler.speculative_tokens == 1
                else (g for g in self.core_groups if g[0].depth == 0)
            )
            for group in groups:
                target = self.pack(group, cross=False)
                if not target:
                    continue
                yield Candidate(self.prelude_pack, target)
                # A blocked later chunk or a different verification width at
                # the head need not hide a ready producer.
                block = block_batch_key(target[0])
                eligible = [
                    i
                    for i in q.prelude.ordered
                    if (succ := self._core0(i)) is not None and block_batch_key(succ) == block
                ]
                if eligible and len(eligible) != len(q.prelude.ordered):
                    ids = {id(i) for i in eligible}
                    ordered = chain(eligible, (i for i in q.prelude.ordered if id(i) not in ids))
                    yield Candidate(self.pack(ordered, reserve=True), target)
        elif op is ScheduleOp.CODA_FOR_PRELUDE_MERGE:
            if not q.coda_may_continue or not q.prelude.ordered:
                return
            if not q.prelude.prefill and q.prelude.decode_stats.ready_slots >= min(
                self.tokens, self.slots
            ):
                return  # Ready one-token decode entries already fill the next PRELUDE.
            target = self.prelude_pack
            if not target or self.full(target):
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
                yield Candidate(work, target)
        elif op is ScheduleOp.CODA_SUBMIT:
            if q.coda.ordered:
                yield Candidate(self.coda_pack)
        elif op is ScheduleOp.PRELUDE_SUBMIT:
            if q.prelude.ordered:
                yield Candidate(self.prelude_pack)
