"""Build and validate V1 batches without consuming work or reserving KV."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import chain
from typing import TYPE_CHECKING

from vllm_rlt.core.loop import LoopOp
from vllm_rlt.core.policy import (
    ScheduleOp,
    dispatch_saving,
    estimate_batches,
    graph_decode_gain,
    is_full,
)
from vllm_rlt.core.queue import ReadyQueueView, ReadyWork

if TYPE_CHECKING:
    from vllm_rlt.core.scheduler import LoopScheduler


@dataclass(slots=True)
class Candidate:
    work: list[ReadyWork]
    # For a merge, retain the ready side of the proposed successor dispatch.
    target: list[ReadyWork] = field(default_factory=list)
    required: ReadyWork | None = None


def rows(items):
    return sum(item.rows for item in items)


class BatchBuilder:
    def __init__(self, scheduler: LoopScheduler, queues: ReadyQueueView, prefill_capacity: int):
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

    def full(self, work):
        return is_full(rows(work), len(work), self.tokens, self.slots)

    @cached_property
    def core_groups(self):
        groups = defaultdict(list)
        for item in self.queues.core_work:
            groups[item.depth, self.scheduler._block_batch_key(item)].append(item)
        # Among equally entitled heads, choose the one waiting longest.
        return sorted(
            groups.values(),
            key=lambda group: (
                group[0].rank,
                group[0].since,
                group[0].request_order(),
            ),
        )

    def _decode_room(self, candidates, required):
        """Reserve both dimensions before slicing the first prefill entry."""
        first = required or candidates[0]
        stage = first.op
        minimum = first.rows if first.prefill and first.progress is not None else 1
        room = max(0, min(self.tokens - minimum, self.slots - 1))
        if not room:
            return 0, 0
        s = self.scheduler
        decodes = {
            i.request_id
            for i in candidates
            if not i.prefill
            and i.rows == 1
            and (
                stage is not LoopOp.CORE  # CODA candidates already share one sampler class.
                or (
                    s._block_batch_key(i) == s._block_batch_key(first)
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
                s._ordinary_decode(i) and i.request_id not in owners
                for i in self.queues.core[0].decode
            )
        return local, min(room - local, downstream)

    def reservation_room(self, work, required=None):
        local = downstream = 0
        if self.config.v1_enable_decode_reservation and any(i.prefill for i in work):
            local, downstream = self._decode_room(work, required)
        return self.tokens - downstream, self.slots - downstream, local

    def prelude_extensions(self, work, prefill_capacity, required=None):
        """Plan consecutive prompt chunks in spare PRELUDE space, in owner order."""
        s = self.scheduler
        if not s._mixed_prefill_core or not any(i.prefill for i in work):
            return
        tokens, slots, _ = self.reservation_room(work, required)
        budget = min(prefill_capacity, tokens - rows(work))
        slots -= len(work)
        if budget <= 0 or slots <= 0:
            return
        owners = []
        for item in work:
            if not item.prefill:
                continue
            state = item.state
            last = next(reversed(state.spans.values()), None)
            end = last.start + last.count if last else state.request.num_computed_tokens
            chunks = len(state.spans)
            if item.progress is None:
                end += item.rows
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

    def pack(self, candidates: Iterable[ReadyWork], *, cross=False, reserve=False, required=None):
        """Greedy same-stage packing. Only unreserved entries can change size."""
        items = list(candidates)
        if not items:
            return []
        s = self.scheduler
        budget, slots, local = (
            self.reservation_room(items, required) if reserve else (self.tokens, self.slots, 0)
        )
        prefill_tokens, prefill_slots = budget - local, slots - local
        entry_capacity = self.prefill_capacity
        chosen = []
        owners = {}
        keys = set()
        anchor = items[0]
        stage = anchor.op
        block = s._block_batch_key(anchor)
        coda = s._coda_key(anchor, anchor.progress.draft_coda) if stage is LoopOp.CODA else None
        mixed_depth = contains_prefill = False
        ordinary = True
        deferred = []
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
                count = item.rows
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
                    if s._block_batch_key(item) != block:
                        continue
                    if different:
                        if not cross or block is not None:
                            continue
                        if s.decode_pipeline:
                            parent = owners.get(owner)
                            if (
                                parent is None
                                or parent.progress.tentative
                                or not item.progress.tentative
                                or parent.progress.start >= item.progress.start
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
                            and s._ordinary_decode(item)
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
                    stage is LoopOp.CODA and s._coda_key(item, item.progress.draft_coda) != coda
                ):
                    continue
                taken = item if count == item.rows else replace(item, rows=count)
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
                ordinary = ordinary and s._ordinary_decode(item)
        return chosen

    def _core_packs(self, *, cross, full_only=False, prefer=(), required=None):
        q = self.queues
        if full_only and not is_full(
            q.core_stats.ready_tokens, q.core_stats.ready_slots, self.tokens, self.slots
        ):
            return
        if (
            full_only
            and not cross
            and not any(
                is_full(d.stats.ready_tokens, d.stats.ready_slots, self.tokens, self.slots)
                for d in q.core
            )
        ):
            return
        preferred = {id(i) for i in prefer}
        groups = self.core_groups
        if cross and not preferred and required is None:
            # Anchor the largest same-depth group. Use the head's request order
            # to resolve ties, without giving deeper loops a fixed priority.
            groups = sorted(
                groups,
                key=lambda g: (
                    g[0].rank,
                    -min(rows(g), self.tokens),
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
            others = (i for i in q.core_work if i.depth != group[0].depth) if cross else ()
            ordered = list(chain(group, others))
            if preferred:
                ordered.sort(key=lambda i: id(i) not in preferred)
            if required is not None:
                ordered = [required, *(i for i in ordered if i is not required)]
            work = self.pack(ordered, cross=cross, reserve=required is not None, required=required)
            if work and (not full_only or self.full(work)):
                yield work

    @cached_property
    def graph_decode(self):
        if self.config.v1_policy_order != "policy_d_graph":
            return []
        groups = (
            self.pack(i for i in group if self.scheduler._ordinary_decode(i))
            for group in self.core_groups
        )
        return max(groups, key=len, default=[])

    def _graph_pack(self):
        same = self.graph_decode
        if self.best_cross and self.scheduler._cross_depth_decode:
            other = (
                i
                for i in self.queues.core_work
                if i.depth != same[0].depth and self.scheduler._ordinary_decode(i)
            )
            combined = self.pack(chain(same, other), cross=True)
            # Pay the mixed-depth layout cost only if the other depths contribute
            # at least as many decode rows as the best single depth already has.
            if graph_decode_gain(len(combined), len(same)):
                return combined
        return same

    def _new_progress(self, item):
        if item.progress is not None:
            return item.progress
        state = item.state
        last = next(reversed(state.spans.values()), None)
        start = last.start + last.count if last else state.request.num_computed_tokens
        return self.scheduler._entry_progress(
            state,
            item.rows,
            start,
            self.scheduler._pending_coda(state),
        )

    def _core0(self, item):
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
        return replace(item, op=LoopOp.CORE, depth=0, progress=work, rows=work.count)

    def _coda_successor(self, item, target_key):
        w = item.progress
        if w is None or next(iter(item.state.spans.values())) is not w:
            return None  # An earlier chunk owns the next commit position.
        draft = self.scheduler._proposes_draft(w)
        if not draft and (w.adaptive or item.depth + 1 != w.depth_limit):
            return None
        if self.scheduler._coda_key(item, draft) != target_key:
            return None
        return replace(item, op=LoopOp.CODA, progress=replace(w, draft_coda=draft))

    def _decode_successor(self, item):
        w, req = item.progress, item.state.request
        params = req.sampling_params
        next_depth = req.loop_params.target_loops or self.scheduler.layout.num_loops
        if (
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
        ):
            return None
        return replace(item, op=LoopOp.PRELUDE, depth=0, rows=1, prefill=False, progress=None)

    def valid(self, op, candidate, work):
        if not work:
            return False
        if op is ScheduleOp.AGING_SUBMIT:
            return any(
                i.state is candidate.required.state
                and i.depth == candidate.required.depth
                and (
                    candidate.required.progress is None or i.progress is candidate.required.progress
                )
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
            key = self.scheduler._coda_key(head, head.progress.draft_coda)
            incoming = [next_i for i in work if (next_i := self._coda_successor(i, key))]
        elif op is ScheduleOp.PRELUDE_FOR_CORE_REFILL:
            key = self.scheduler._block_batch_key(head)
            incoming = [
                next_i
                for i in work
                if (next_i := self._core0(i)) is not None
                and self.scheduler._block_batch_key(next_i) == key
            ]
        else:
            incoming = [next_i for i in work if (next_i := self._decode_successor(i))]
        if not incoming:
            return False
        ready_rows, incoming_rows = rows(target), rows(incoming)
        target_rows, target_slots = ready_rows, len(target)
        if op is ScheduleOp.CODA_FOR_PRELUDE_MERGE:
            capacity = self.prefill_capacity - sum(
                i.rows for i in target if i.prefill and i.progress is None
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
            if limit > 1:
                combined.sort(key=ReadyWork.request_order)
            for _ in range(limit):
                taken = self.pack(combined)
                if len(taken) == len(combined):
                    return True
                used = {i.request_id for i in taken}
                combined = [i for i in combined if i.request_id not in used]
            return False
        combined = [*target, *incoming]
        packed = self.pack(
            combined, cross=self.best_cross, reserve=op is ScheduleOp.CODA_FOR_PRELUDE_MERGE
        )
        if len(packed) != len(combined) or rows(packed) != ready_rows + incoming_rows:
            return False
        if op is ScheduleOp.CODA_FOR_PRELUDE_MERGE:
            tokens, slots, _ = self.reservation_room(combined)
            return target_rows + incoming_rows <= tokens and target_slots + len(incoming) <= slots
        if (
            op is ScheduleOp.PRELUDE_FOR_CORE_REFILL
            and self.config.v1_policy_order == "policy_d_graph"
        ):
            # Apply the same graph protection to the proposed successor. A
            # full single depth is already served before the graph guard.
            depths = Counter(i.depth for i in packed)
            if len(depths) == 1 and self.config.v1_enable_full_core and self.full(packed):
                return True
            ordinary = sum(self.scheduler._ordinary_decode(i) for i in packed)
            if ordinary or (len(depths) > 1 and self.graph_decode):
                return ordinary == len(packed) and (
                    len(depths) == 1 or graph_decode_gain(ordinary, max(depths.values()))
                )
        return True

    def candidates(self, op: ScheduleOp):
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
                    else q.coda_by_key[self.scheduler._coda_key(aged, aged.progress.draft_coda)]
                )
                ordered = chain((aged,), (i for i in items if i is not aged))
                yield Candidate(self.pack(ordered, reserve=True, required=aged), required=aged)
        elif op is ScheduleOp.SAME_DEPTH_CORE_FULL:
            for work in self._core_packs(cross=False, full_only=True):
                yield Candidate(work)
        elif op in (ScheduleOp.CROSS_DEPTH_CORE_FULL, ScheduleOp.CORE_BEST_EFFORT):
            full = op is ScheduleOp.CROSS_DEPTH_CORE_FULL
            if full and (not self.best_cross or sum(bool(d.ordered) for d in q.core) < 2):
                return
            if self.graph_decode:
                # D has already tried both profitable CORE/refill merges. Let a
                # ready CODA retire before paying for a cross-depth decode.
                if not (full and q.coda.ordered):
                    yield Candidate(self._graph_pack())
            else:
                for work in self._core_packs(cross=self.best_cross, full_only=full):
                    yield Candidate(work)
        elif op is ScheduleOp.CORE_FOR_CODA_MERGE:
            if q.core_stats.known_exit_slots:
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
            if q.prelude.ordered and q.core_work:
                work = self.pack(q.prelude.ordered, reserve=True)
                for target in self._core_packs(cross=self.best_cross):
                    if not self.full(target):
                        yield Candidate(work, target)
                        # A blocked later chunk or a different verification
                        # width at the head need not hide a ready producer.
                        key = self.scheduler._block_batch_key(target[0])
                        eligible = [
                            i
                            for i in q.prelude.ordered
                            if (succ := self._core0(i)) is not None
                            and self.scheduler._block_batch_key(succ) == key
                        ]
                        if eligible and len(eligible) != len(q.prelude.ordered):
                            ids = {id(i) for i in eligible}
                            ordered = chain(
                                eligible, (i for i in q.prelude.ordered if id(i) not in ids)
                            )
                            yield Candidate(self.pack(ordered, reserve=True), target)
        elif op is ScheduleOp.CODA_FOR_PRELUDE_MERGE:
            if q.coda.ordered and q.prelude.ordered:
                target = self.pack(q.prelude.ordered, reserve=True)
                for group in q.coda_by_key.values():
                    producers = [i for i in group if self._decode_successor(i) is not None]
                    if producers and target:
                        ids = {id(i) for i in producers}
                        yield Candidate(
                            self.pack(chain(producers, (i for i in group if id(i) not in ids))),
                            target,
                        )
        elif op is ScheduleOp.CODA_SUBMIT:
            if q.coda.ordered:
                yield Candidate(self.pack(q.coda.ordered))
        elif op is ScheduleOp.PRELUDE_SUBMIT:
            if q.prelude.ordered:
                yield Candidate(self.pack(q.prelude.ordered, reserve=True))
