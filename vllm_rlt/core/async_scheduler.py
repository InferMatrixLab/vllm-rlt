"""Asynchronous loop scheduling for operations with known successors."""

from collections.abc import Callable

from vllm.v1.request import RequestStatus

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.core.request import LoopRequest
from vllm_rlt.core.scheduler import LoopScheduler
from vllm_rlt.core.scheduling_policy import estimate_dispatches_saved
from vllm_rlt.core.state import _RequestState, _SpanProgress


class LoopAsyncScheduler(LoopScheduler):
    def _get_pending_span_for_lookahead(self, state: _RequestState) -> _SpanProgress | None:
        request = state.request
        layout = self.layout
        if len(state.spans) != 1 or not (layout.async_core_lookahead or layout.has_coda):
            return None
        work = next(iter(state.spans.values()))
        if work.next_op is not None:
            return None
        can_lookahead_prefill = (
            work.prefill
            and self.async_prefill_lookahead
            and not work.produces_token
            and not request.num_output_tokens
            and work.token_start + work.token_count < request.num_prompt_tokens
        )
        if layout.async_core_lookahead:
            # The compute stream writes this chunk's Core KV before the next reads it.
            if can_lookahead_prefill:
                return work
            _, adaptive = self._decode_limits(request)
            if not adaptive and self._can_lookahead_decode(request, work):
                return work
            return None
        if (
            self.self_speculation
            and not work.prefill
            and (self.speculative_tokens == 1 or work.depth_limit > 1)
        ):
            return None
        if work.prefill:
            if can_lookahead_prefill and not self.decode_pipeline:
                return work
        elif self._can_lookahead_decode(request, work):
            return work
        return None

    def _can_lookahead_decode(self, request: LoopRequest, work: _SpanProgress) -> bool:
        return (
            work.produces_token
            and request.num_output_placeholders == 1
            and request.num_output_tokens + request.num_output_placeholders < request.max_tokens
            and request.num_tokens + 1 < self.max_model_len
        )

    def _update_span_after_schedule(
        self, state: _RequestState, work: _SpanProgress, op: LoopOp, span: LoopSpan
    ) -> bool:
        if span.sample:
            state.request.num_output_placeholders += 1
        if self.decode_pipeline:
            return super()._update_span_after_schedule(state, work, op, span)
        if span.block_start is not None:
            if op is LoopOp.CODA and not span.draft_coda:
                return super()._update_span_after_schedule(state, work, op, span)
            self._advance_span_progress(state, work, op, span, exited=False)
            return True
        if op is LoopOp.PRELUDE or (
            op is LoopOp.CORE
            and not span.check_exit
            and not span.last_core
            and not span.propose_draft
        ):
            self._advance_span_progress(state, work, op, span, exited=False)
            return True
        if op is LoopOp.CORE and span.last_core and not span.check_exit and self.layout.has_coda:
            self._advance_span_progress(state, work, op, span, exited=False)
            return True
        return super()._update_span_after_schedule(state, work, op, span)

    def _resolve_output_placeholder(self, request: LoopRequest) -> None:
        if request.num_output_placeholders:
            request.num_output_placeholders -= 1

    def _in_flight_adaptive_context(self) -> tuple[bool, int | None, bool]:
        if not (self._coalesce_adaptive_batches and self._submissions_by_output_id):
            return False, None, False
        has_adaptive = False
        min_prio: int | None = None
        decode_depths: set[int] = set()
        for subs in self._submissions_by_output_id.values():
            for sub in subs:
                if sub.span.check_exit:
                    has_adaptive = True
                    if self._priority_policy:
                        prio = sub.state.request.priority
                        if min_prio is None or prio < min_prio:
                            min_prio = prio
                if not sub.span.prefill:
                    decode_depths.add(sub.span.depth)
        if not has_adaptive:
            return False, None, False
        return True, min_prio, len(decode_depths) >= 2

    def _is_held_adaptive(
        self,
        state: _RequestState,
        work: _SpanProgress | None,
        prefill: bool,
        in_flight_prio: int | None,
        mixed_depth_decode: bool,
        prefill_capacity: int,
    ) -> bool:
        req = state.request
        if prefill and req.status == RequestStatus.RUNNING:
            return False
        if work is None or prefill:
            _, adaptive = self._decode_limits(req)
        else:
            adaptive = work.adaptive
        if not adaptive:
            return False
        if in_flight_prio is not None and req.priority < in_flight_prio:
            return False
        if prefill and mixed_depth_decode:
            # In-flight batch is already cross-depth packed decode, so releasing
            # non-mergeable prefill work overlaps GPU execution without breaking
            # same-depth lockstep.
            desired_chunk = min(
                max(1, req.num_tokens - req.num_computed_tokens), self.prefill_chunk_size
            )
            if prefill_capacity <= 0 or (
                self._num_active_prefill_spans > 0 and prefill_capacity < desired_chunk
            ):
                return True
            prompt_tokens = min(desired_chunk, prefill_capacity)
            aging_cutoff = self._num_dispatches - self.options.scheduler_aging_steps
            if prompt_tokens >= min(self.max_num_scheduled_tokens, prefill_capacity) or (
                state.ready_since_dispatch is not None
                and state.ready_since_dispatch <= aging_cutoff
            ):
                return False
            max_waiter_prio = req.priority if self._priority_policy else None
            inc_slots, next_waiter_tokens = self.predict_incoming_waiter_work(
                prompt_tokens, self.layout.num_loops, max_priority=max_waiter_prio
            )
            if (
                inc_slots <= 0
                or estimate_dispatches_saved(
                    prompt_tokens,
                    1,
                    next_waiter_tokens,
                    1,
                    self.max_num_scheduled_tokens,
                    self.max_num_seqs,
                )
                <= 0
            ):
                return False
        return True

    def _ready_work_hold_filter(
        self, prefill_capacity: int = 0
    ) -> Callable[[_RequestState, _SpanProgress | None, bool], bool] | None:
        in_flight, min_prio, mixed_depth_decode = self._in_flight_adaptive_context()
        if not in_flight:
            return None
        return lambda state, work, prefill: self._is_held_adaptive(
            state, work, prefill, min_prio, mixed_depth_decode, prefill_capacity
        )

    def should_schedule(self) -> bool:
        if not self.has_requests():
            return False
        # Hold peer adaptive decode work while an adaptive pass is in flight so
        # requests stay in one full batch instead of splitting into half-batches.
        prefill_cap = (
            0
            if self._prefill_window_blocked and self._num_active_prefill_spans
            else self._available_prefill_capacity()
        )
        is_held = self._ready_work_hold_filter(prefill_cap)
        if is_held is None:
            return True
        return (
            next(
                self._iter_ready_work(
                    False,
                    prefill_cap,
                    (),
                    update_ready_since=False,
                    is_held=is_held,
                ),
                None,
            )
            is not None
        )
