"""Operation priority, dispatch metrics, and layout-filtered policy order."""

from enum import StrEnum

from vllm_rlt.core.loop_types import LoopLayout

DEFAULT_AGING_STEPS = 16
SPECULATIVE_AGING_STEPS = 4
# Above 8 active sequences H20e decode bandwidth saturates; cap piggyback overhead.
PIGGYBACK_MAX_ACTIVE_SEQS = 8
# Kept below SPECULATIVE_AGING_STEPS so solo verify coalesces safely.
PIGGYBACK_VERIFY_COALESCE_STEPS = 3


class ScheduleOp(StrEnum):
    AGING_SUBMIT = "aging_submit"
    SAME_DEPTH_CORE_FULL = "same_depth_core_full"
    CROSS_DEPTH_CORE_FULL = "cross_depth_core_full"
    CORE_FOR_CODA_MERGE = "core_for_coda_merge"
    PRELUDE_FOR_CORE_REFILL = "prelude_for_core_refill"
    CODA_FOR_PRELUDE_MERGE = "coda_for_prelude_merge"
    CODA_SUBMIT = "coda_submit"
    CORE_BEST_EFFORT = "core_best_effort"
    PRELUDE_SUBMIT = "prelude_submit"


FALLBACK_OPS = (ScheduleOp.CODA_SUBMIT, ScheduleOp.CORE_BEST_EFFORT, ScheduleOp.PRELUDE_SUBMIT)


def is_full(tokens: int, slots: int, max_tokens: int, max_slots: int) -> bool:
    return tokens >= max_tokens or slots >= max_slots


def estimate_batches(tokens: int, slots: int, max_tokens: int, max_slots: int) -> int:
    return max((tokens + max_tokens - 1) // max_tokens, (slots + max_slots - 1) // max_slots)


def estimate_dispatches_saved(
    ready_tok: int, ready_slots: int, inc_tok: int, inc_slots: int, max_tokens: int, max_slots: int
) -> int:
    return (
        estimate_batches(ready_tok, ready_slots, max_tokens, max_slots)
        + estimate_batches(inc_tok, inc_slots, max_tokens, max_slots)
        - estimate_batches(ready_tok + inc_tok, ready_slots + inc_slots, max_tokens, max_slots)
    )


def policy_order(layout: LoopLayout | None = None) -> tuple[ScheduleOp, ...]:
    op = ScheduleOp
    has_prelude = True if layout is None else layout.has_prelude
    has_coda = True if layout is None else layout.has_coda
    return (
        op.AGING_SUBMIT,
        op.SAME_DEPTH_CORE_FULL,
        op.CROSS_DEPTH_CORE_FULL,
        *((op.CORE_FOR_CODA_MERGE,) if has_coda else ()),
        *((op.PRELUDE_FOR_CORE_REFILL,) if has_prelude else ()),
        *((op.CODA_FOR_PRELUDE_MERGE,) if (has_prelude and has_coda) else ()),
        *((op.CODA_SUBMIT,) if has_coda else ()),
        op.CORE_BEST_EFFORT,
        *((op.PRELUDE_SUBMIT,) if has_prelude else ()),
    )
