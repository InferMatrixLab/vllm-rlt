"""Shared geometry checks for single-token extensions of transferred prefixes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_rlt.core.loop_types import LoopOp

if TYPE_CHECKING:
    from vllm_rlt.core.output import LoopSchedulerOutput


def valid_decode_installation(output: LoopSchedulerOutput) -> bool:
    """Match each newly installed row to exactly one final prompt token."""
    # The loop scheduler also uses finished_req_ids to retire preempted slots.
    # An unrelated slot can be retired alongside a valid decode batch.
    if output.preempted_req_ids or not output.finished_req_ids.isdisjoint(
        output.num_scheduled_tokens
    ):
        return False
    if not output.scheduled_new_reqs:
        return output.op is not LoopOp.PRELUDE or not any(s.prefill for s in output.spans)
    if (
        output.op is not LoopOp.PRELUDE
        or output.scheduled_spec_decode_tokens
        or len(output.num_scheduled_tokens) != len(output.spans)
    ):
        return False
    new = {r.req_id: r for r in output.scheduled_new_reqs}
    if len(new) != len(output.scheduled_new_reqs):
        return False
    for span in output.spans:
        if (
            span.depth
            or span.sample
            or span.explicit_position
            or span.token_count != 1
            or output.num_scheduled_tokens.get(span.request_id) != 1
        ):
            return False
        if not span.prefill:
            continue
        row = new.pop(span.request_id, None)
        if (
            row is None
            or span.chunk_id
            or not 0 < span.token_start == row.num_computed_tokens
            or row.prompt_token_ids is None
            or row.prompt_len != span.token_end
            or len(row.prefill_token_ids) != span.token_end
            or row.prefill_token_ids[-1] != row.prompt_token_ids[-1]
            or not row.block_ids
            or not all(row.block_ids)
        ):
            return False
    return not new
