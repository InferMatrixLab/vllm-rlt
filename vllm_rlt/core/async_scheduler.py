"""Asynchronous loop scheduling for operations with known successors."""

from collections.abc import Callable

from vllm.v1.request import RequestStatus

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.core.request import LoopRequest
from vllm_rlt.core.scheduler import LoopScheduler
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
            # Only the sampling Coda of the last chunk can supply a token
            # for Decode. awaiting_commit_at still fences the first Core.
            if not (
                work.first_decode_eligible
                and not request.num_preemptions
                and not request.num_output_tokens
                and work.token_start == request.num_computed_tokens
                and work.token_start + work.token_count == request.num_prompt_tokens
            ):
                return None
            kv = self._kv_cache_manager
            if kv.block_pool.get_num_free_blocks() - kv.watermark_blocks < len(
                kv.empty_kv_cache_blocks.blocks
            ):
                return None
        if self._can_lookahead_decode(request, work):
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

    def _in_flight_adaptive_priority(self) -> tuple[bool, int | None]:
        if not (self._coalesce_adaptive_batches and self._submissions_by_output_id):
            return False, None
        min_prio: int | None = None
        for subs in self._submissions_by_output_id.values():
            for sub in subs:
                if not sub.span.check_exit:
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
