"""Asynchronous loop scheduling for operations with known successors."""

from collections.abc import Callable

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.request import RequestStatus

from vllm_rlt.core.batch_builder import uniform_stage_op
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.core.request import LoopRequest
from vllm_rlt.core.scheduler import LoopScheduler
from vllm_rlt.core.state import _RequestState, _SpanProgress


class LoopAsyncScheduler(LoopScheduler):
    def _schedule_step(self, throttle_prefills: bool, capacity: int) -> LoopSchedulerOutput:
        # A solitary, reserved decode Core has no competing admission, merge
        # or KV decision. Its Prelude receipt can still be in the batch queue.
        if (
            len(self._request_states) == 1
            and self.layout.has_prelude
            and self.layout.has_coda
            and not self.self_speculation
            and self._pause_state != PauseState.PAUSED_ALL
        ):
            state = next(iter(self._request_states.values()))
            if state.request.status == RequestStatus.RUNNING and len(state.spans) == 1:
                work = next(iter(state.spans.values()))
                if (
                    work.next_op is LoopOp.CORE
                    and work.awaiting_commit_at is None
                    and not work.prefill
                    and not work.adaptive
                    and work.token_count == 1
                    and work.ready_since_dispatch is None
                ):
                    self._last_selected_op = uniform_stage_op(self, LoopOp.CORE, 1, 1)
                    span = self._make_span(state.request, work, LoopOp.CORE)
                    return self._finalize_schedule_output([(state, span)], LoopOp.CORE, set())
        return super()._schedule_step(throttle_prefills, capacity)

    @property
    def _optimistic_adaptive_enabled(self) -> bool:
        return self._packed_cross_depth_decode and not self.trace_steps

    def _get_pending_span_for_lookahead(self, state: _RequestState) -> _SpanProgress | None:
        request = state.request
        layout = self.layout
        if len(state.spans) != 1 or not (layout.async_core_lookahead or layout.has_coda):
            return None
        work = next(iter(state.spans.values()))
        if work.next_op is not None:
            return None
        if work.prefill:
            if (
                self.async_prefill_lookahead
                and not self.decode_pipeline
                and not work.produces_token
                and not request.num_output_tokens
                and work.token_start + work.token_count < request.num_prompt_tokens
            ):
                return work
            if not layout.async_core_lookahead:
                return None
        if not self._can_lookahead_decode(request, work):
            return None
        depth_limit, adaptive = self._decode_limits(request)
        if adaptive:
            if (
                layout.async_core_lookahead
                and self._optimistic_adaptive_enabled
                and state.num_in_flight_spans == 1
                and work.completed_depth == work.depth_limit - 2
            ):
                return work
            return None
        if self.self_speculation and (
            work.speculative_block is not None
            or (not self.piggyback_draft_coda and (self.speculative_tokens == 1 or depth_limit > 1))
        ):
            return None
        return work

    def _can_lookahead_decode(self, request: LoopRequest, work: _SpanProgress) -> bool:
        return (
            work.produces_token
            and request.num_output_placeholders == 1
            and request.num_output_tokens + request.num_output_placeholders < request.max_tokens
            and request.num_tokens + 1 < self.max_model_len
        )

    def _update_span_after_schedule(
        self,
        state: _RequestState,
        work: _SpanProgress,
        op: LoopOp,
        span: LoopSpan,
        *,
        allow_optimistic_adaptive: bool = False,
    ) -> bool:
        work.draft_eligible = False
        if span.sample:
            state.request.num_output_placeholders += 1
        if self.decode_pipeline:
            return super()._update_span_after_schedule(state, work, op, span)
        if span.block_start is not None:
            if span.sample:
                return super()._update_span_after_schedule(state, work, op, span)
            self._advance_span_progress(state, work, op, span, exited=False)
            return True
        if op is LoopOp.PRELUDE or (
            op is LoopOp.CORE
            and (not span.check_exit or allow_optimistic_adaptive)
            and not span.last_core
            and (not span.propose_draft or self.piggyback_draft_coda)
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

    def _in_flight_adaptive_priority(self) -> tuple[bool, int | None]:
        if not (self._coalesce_adaptive_batches and self._submissions_by_output_id):
            return False, None
        min_prio: int | None = None
        for subs in self._submissions_by_output_id.values():
            for sub in subs:
                if sub.superseded:
                    continue
                if not sub.span.check_exit or sub.span.last_core or sub.advanced_after_schedule:
                    continue
                if not self._priority_policy:
                    return True, None
                prio = sub.state.request.priority
                if min_prio is None or prio < min_prio:
                    min_prio = prio
        if min_prio is None:
            return False, None
        return True, min_prio

    def _is_held_adaptive(
        self,
        state: _RequestState,
        work: _SpanProgress | None,
        prefill: bool,
        in_flight_prio: int | None,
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
        return in_flight_prio is None or req.priority >= in_flight_prio

    def _ready_work_hold_filter(
        self,
    ) -> Callable[[_RequestState, _SpanProgress | None, bool], bool] | None:
        in_flight, min_prio = self._in_flight_adaptive_priority()
        if not in_flight:
            return None
        return lambda state, work, prefill: self._is_held_adaptive(state, work, prefill, min_prio)

    def should_schedule(self) -> bool:
        if not self.has_requests():
            return False
        # Hold peer adaptive work while an adaptive pass is in flight so
        # requests stay in one full batch instead of splitting into half-batches.
        is_held = self._ready_work_hold_filter()
        if is_held is None:
            return True
        prefill_cap = (
            0
            if self._prefill_window_blocked and self._num_active_prefill_spans
            else self.prefill_chunk_size
        )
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
