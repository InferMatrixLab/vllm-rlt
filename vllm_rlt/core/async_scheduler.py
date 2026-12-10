"""Asynchronous loop scheduling for operations with known successors."""

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.core.request import LoopRequest
from vllm_rlt.core.scheduler import LoopScheduler
from vllm_rlt.core.state import _RequestState, _SpanProgress


class LoopAsyncScheduler(LoopScheduler):
    def _get_pending_coda_for_lookahead(self, state: _RequestState) -> _SpanProgress | None:
        request = state.request
        can_core_lookahead = (
            not self.layout.has_coda
            and not self.layout.early_exit
            and not self.layout.variable_depth
            and self.layout.num_loops > 1
        )
        if (not self.layout.has_coda and not can_core_lookahead) or len(state.spans) != 1:
            return None
        work = next(iter(state.spans.values()))
        if work.next_op is not None:
            return None
        if not self.layout.has_coda and work.depth_limit <= 1:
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
                self.layout.has_coda
                and self.async_prefill_lookahead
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
