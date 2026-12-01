"""Operation-driven scheduler regressions with real KV reservations."""

import pytest

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.core.scheduling_policy import ScheduleOp as Op
from vllm_rlt.core.scheduling_policy import (
    estimate_batches,
    estimate_dispatches_saved,
    is_full,
    policy_order,
)


def test_integer_metrics_and_slot_limit():
    assert is_full(3, 3, 64, 3)
    assert not is_full(63, 2, 64, 3)
    assert estimate_batches(0, 0, 64, 3) == 0
    assert estimate_batches(4, 4, 64, 3) == 2
    assert estimate_dispatches_saved(40, 1, 40, 1, 64, 8) == 0
    assert estimate_dispatches_saved(16, 1, 48, 1, 64, 8) == 1
    assert estimate_dispatches_saved(2, 2, 2, 2, 64, 3) == 0


@pytest.mark.parametrize(
    ("merge", "full", "reservation"),
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (True, True, True),
    ],
)
def test_ablation_switches(merge, full, reservation):
    config = LoopRuntimeConfig(
        scheduler_enable_merge=merge,
        scheduler_enable_full_core=full,
        scheduler_enable_decode_reservation=reservation,
    )
    order = policy_order(config)
    assert order[0] is Op.AGING_SUBMIT
    assert order[-3:] == (Op.CODA_SUBMIT, Op.CORE_BEST_EFFORT, Op.PRELUDE_SUBMIT)
    assert (Op.SAME_DEPTH_CORE_FULL in order) == (Op.CROSS_DEPTH_CORE_FULL in order) == full
    assert (Op.CORE_FOR_CODA_MERGE in order) == (Op.PRELUDE_FOR_CORE_REFILL in order) == merge
    assert (Op.CODA_FOR_PRELUDE_MERGE in order) == merge
