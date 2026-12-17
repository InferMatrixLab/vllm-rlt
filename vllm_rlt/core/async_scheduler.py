"""Asynchronous loop scheduling for operations with known successors."""

from vllm.v1.request import RequestStatus

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.core.request import LoopRequest
from vllm_rlt.core.scheduler import LoopScheduler, _HoldFilter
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
            if self._can_lookahead_decode(request, work) and (
                not adaptive
                or (
                    self._packed_cross_depth_decode
                    and not self.trace_steps
                    and state.num_in_flight_spans == 1
                    and work.completed_depth == work.depth_limit - 2
                )
            ):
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
        self,
        state: _RequestState,
        work: _SpanProgress,
        op: LoopOp,
        span: LoopSpan,
        *,
        allow_optimistic_adaptive: bool = False,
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
        can_optimistic_adaptive = (
            allow_optimistic_adaptive
            and self._packed_cross_depth_decode
            and not self.trace_steps
            and span.check_exit
            and not span.prefill
            and span.token_count == 1
            and not span.last_core
        )
        if op is LoopOp.PRELUDE or (
            op is LoopOp.CORE
            and (not span.check_exit or can_optimistic_adaptive)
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
                if (
                    sub.span.check_exit
                    and not sub.span.last_core
                    and not sub.advanced_after_schedule
                    and not sub.superseded
                ):
                    has_adaptive = True
                    if self._priority_policy:
                        prio = sub.state.request.priority
                        if min_prio is None or prio < min_prio:
                            min_prio = prio
                if not sub.span.prefill and not sub.superseded:
                    decode_depths.add(sub.span.depth)
        if not has_adaptive:
            return False, None, False
        return True, min_prio, len(decode_depths) >= 2

    def _ready_work_hold_filter(self, prefill_capacity: int = 0) -> _HoldFilter | None:
        in_flight, min_prio, mixed_depth_decode = self._in_flight_adaptive_context()
        if not in_flight:
            return None
        slot_free_soon = None

        def is_held(
            state: _RequestState,
            work: _SpanProgress | None,
            prefill: bool,
            next_waiter: LoopRequest | None,
        ) -> bool:
            nonlocal slot_free_soon
            req = state.request
            if prefill and req.status == RequestStatus.RUNNING:
                return False
            if min_prio is not None and req.priority < min_prio:
                return False
            adaptive = self._decode_limits(req)[1] if work is None else work.adaptive
            if not adaptive or not (prefill and mixed_depth_decode):
                return adaptive

            desired_chunk = self._waiter_chunk(req)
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
            # Only one incoming prompt matters. The first overflow waiter has the
            # best priority in the sorted backlog. Without a backlog, use this prompt's size.
            if (
                next_waiter is not None
                and self._priority_policy
                and next_waiter.priority > req.priority
            ):
                return False
            if slot_free_soon is None:
                slot_free_soon = any(
                    self._free_within_horizon(other, self.layout.num_loops)
                    for other in self._request_states.values()
                )
            return (
                slot_free_soon
                and estimate_dispatches_saved(
                    prompt_tokens,
                    1,
                    self._waiter_chunk(next_waiter) if next_waiter is not None else prompt_tokens,
                    1,
                    self.max_num_scheduled_tokens,
                    self.max_num_seqs,
                )
                > 0
            )

        return is_held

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
