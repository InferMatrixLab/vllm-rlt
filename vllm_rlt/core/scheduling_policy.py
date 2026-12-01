"""Operation priority is independent of request priority and worker layout."""

from enum import StrEnum

from vllm_rlt.config import LoopRuntimeConfig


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


def policy_order(config: LoopRuntimeConfig) -> tuple[ScheduleOp, ...]:
    op = ScheduleOp
    same = (op.SAME_DEPTH_CORE_FULL,) if config.scheduler_enable_full_core else ()
    cross = (op.CROSS_DEPTH_CORE_FULL,) if same and config.scheduler_enable_cross_depth else ()
    refill = (
        (op.CORE_FOR_CODA_MERGE, op.PRELUDE_FOR_CORE_REFILL)
        if config.scheduler_enable_merge
        else ()
    )
    continuation = (
        (op.CODA_FOR_PRELUDE_MERGE,)
        if (refill and config.scheduler_enable_coda_for_prelude_merge)
        else ()
    )
    merge = refill + continuation
    match config.scheduler_policy_order:
        case "policy_a":
            middle = same + cross + merge
        case "policy_b":
            middle = same + merge + cross
        case "policy_c":
            middle = merge + same + cross
        case "policy_d":
            middle = same + refill + cross + continuation
        case _:
            raise ValueError(f"Unknown scheduler policy order {config.scheduler_policy_order!r}")
    return (op.AGING_SUBMIT, *middle, *FALLBACK_OPS)
