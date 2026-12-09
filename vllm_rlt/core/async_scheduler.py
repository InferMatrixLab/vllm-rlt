"""Asynchronous loop scheduling for operations with known successors."""

from collections.abc import Collection

from vllm.v1.request import RequestStatus

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.core.ready_queue import ReadyWork
from vllm_rlt.core.request import LoopRequest
from vllm_rlt.core.scheduler import LoopScheduler
from vllm_rlt.core.state import _RequestState, _SpanProgress


class LoopAsyncScheduler(LoopScheduler):
    def _get_pending_coda_for_lookahead(self, state: _RequestState) -> _SpanProgress | None:
        request = state.request
        if not self.layout.has_coda or len(state.spans) != 1:
            return None
        work = next(iter(state.spans.values()))
        if work.next_op is not None:
            return None
        if (
            self.self_speculation
            and not work.prefill
            and (self.speculative_tokens == 1 or work.depth_limit > 1)
        ):
            return None
        if work.prefill:
            # A fixed prompt can supply its next input while CODA is in flight.
            if (
                self.async_prefill_lookahead
                and not self.decode_pipeline
                and not work.produces_token
                and not request.num_output_tokens
                and work.token_start + work.token_count < request.num_prompt_tokens
            ):
                return work
        elif (
            work.produces_token
            and request.num_output_placeholders == 1
            and request.num_output_tokens + request.num_output_placeholders < request.max_tokens
            and request.num_tokens + 1 < self.max_model_len
        ):
            return work
        return None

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

    def _in_flight_adaptive_priority(self) -> tuple[bool, int | None]:
        if not (self._ouro_packed_decode_enabled and self._submissions_by_output_id):
            return False, None
        prios = [
            sub.state.request.priority
            for subs in self._submissions_by_output_id.values()
            for sub in subs
            if sub.span.check_exit
        ]
        if not prios:
            return False, None
        return True, min(prios) if self._priority_policy else None

    def _is_held_adaptive(
        self,
        state: _RequestState,
        work: _SpanProgress | None,
        prefill: bool,
        in_flight_prio: int | None,
    ) -> bool:
        req = state.request
        if work is None and prefill and req.status == RequestStatus.RUNNING:
            return False
        if work is None or prefill:
            _, adaptive = self._decode_limits(req)
        else:
            adaptive = work.adaptive
        if not adaptive:
            return False
        return in_flight_prio is None or req.priority >= in_flight_prio

    def should_schedule(self) -> bool:
        if not self.has_requests():
            return False
        # Hold peer adaptive work while an adaptive Ouro pass is in flight so
        # requests stay in one full batch instead of splitting into half-batches.
        in_flight, min_prio = self._in_flight_adaptive_priority()
        if not in_flight:
            return True
        prefill_cap = 0 if self._prefill_window_blocked else self.prefill_chunk_size
        for state in self._iter_schedulable_requests(False, ()):
            for work in self._ready_spans(state):
                if work is None:
                    entry = self._get_ready_entry_work(state, prefill_cap)
                    if entry is not None and not self._is_held_adaptive(
                        state, None, entry.prefill, min_prio
                    ):
                        return True
                elif not self._is_held_adaptive(state, work, work.prefill, min_prio):
                    return True
        return False

    def _collect_ready_work(
        self, throttle_prefills: bool, prefill_capacity: int, failed_entries: Collection[str] = ()
    ) -> list[ReadyWork]:
        ready = super()._collect_ready_work(throttle_prefills, prefill_capacity, failed_entries)
        in_flight, min_prio = self._in_flight_adaptive_priority()
        if not in_flight:
            return ready
        return [
            item
            for item in ready
            if not self._is_held_adaptive(item.state, item.progress, item.prefill, min_prio)
        ]
