"""Asynchronous loop scheduling for operations with known successors."""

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
        if self.npu_fused_ouro:
            if can_lookahead_prefill and self.fuse_ouro_prefill and work.depth_limit > 1:
                return work
            if (
                (not work.prefill or self.fuse_ouro_prefill)
                and work.depth_limit > 1
                and (
                    not work.adaptive
                    or (
                        self.async_adaptive_lookahead
                        and not self.trace_steps
                        and request.loop_params.exit_threshold is not None
                    )
                )
                and self._can_lookahead_decode(request, work)
            ):
                return work
            return None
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
