"""Operation-driven scheduler regressions with real KV reservations."""

from types import SimpleNamespace

import pytest

from tests.plugin._scheduler_helpers import CODA, CORE, PRE, dispatch, seed, view
from vllm_rlt.config import POLICY_ORDERS, LoopRuntimeConfig
from vllm_rlt.core.batch_builder import LoopBatchBuilder
from vllm_rlt.core.loop_types import LoopLayout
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


@pytest.mark.parametrize("policy_name", POLICY_ORDERS)
@pytest.mark.parametrize(
    ("has_prelude", "has_coda"), [(False, False), (True, False), (False, True), (True, True)]
)
def test_policy_order_filters_unsupported_stage_ops_while_preserving_order(
    policy_name, has_prelude, has_coda
):
    config = LoopRuntimeConfig(scheduler_policy_order=policy_name)
    layout = LoopLayout(4, has_prelude=has_prelude, has_coda=has_coda, variable_depth=False)
    full_order = policy_order(config)
    filtered = policy_order(config, layout)
    assert [full_order.index(op) for op in filtered] == sorted(
        full_order.index(op) for op in filtered
    )
    assert (Op.PRELUDE_FOR_CORE_REFILL in filtered) is has_prelude
    assert (Op.PRELUDE_SUBMIT in filtered) is has_prelude
    assert (Op.CORE_FOR_CODA_MERGE in filtered) is has_coda
    assert (Op.CODA_SUBMIT in filtered) is has_coda
    assert (Op.CODA_FOR_PRELUDE_MERGE in filtered) is (has_prelude and has_coda)


@pytest.mark.parametrize(
    ("pre", "coda", "work", "expected", "merge_op"),
    [
        (0, 0, ((CORE, 0), (CORE, 1)), Op.CORE_BEST_EFFORT, None),
        (1, 0, ((PRE, 0), (CORE, 1)), Op.CORE_BEST_EFFORT, Op.PRELUDE_FOR_CORE_REFILL),
        (0, 1, ((CORE, 0), (CODA, 2)), Op.CODA_SUBMIT, Op.CORE_FOR_CODA_MERGE),
    ],
    ids=("core-only", "prelude-core", "core-coda"),
)
def test_core_only_and_two_stage_schedulers_visit_only_applicable_policies(
    batch_scheduler_factory, monkeypatch, pre, coda, work, expected, merge_op
):
    decode = not (pre or coda)
    dory = SimpleNamespace(
        model_type="dory", n_recurrent_loops=3, n_input_layers=pre, n_output_layers=coda
    )
    s = batch_scheduler_factory(
        tokens=16,
        slots=4,
        ouro=decode,
        text_config=None if decode else dory,
        architecture=None if decode else "DoryForCausalLM",
    )
    for idx, (stage, depth) in enumerate(work):
        seed(s, f"r{idx}", stage, 1 if decode else 2, depth=depth, decode=decode)
    visited: list[Op] = []
    orig = LoopBatchBuilder.candidates
    monkeypatch.setattr(
        LoopBatchBuilder, "candidates", lambda self, op: (visited.append(op), orig(self, op))[1]
    )
    dispatch(s, expected)
    head = (Op.AGING_SUBMIT, Op.SAME_DEPTH_CORE_FULL, Op.CROSS_DEPTH_CORE_FULL)
    assert visited == [*head, *((merge_op,) if merge_op else ()), expected]


def test_block_spec_decode_fast_path_uses_block_aging_cutoff(batch_scheduler_factory, monkeypatch):
    from vllm_rlt.core import scheduler as scheduler_module

    s = batch_scheduler_factory(
        tokens=16, slots=4, speculate=True, additional_config={"rlt_speculative_tokens": 4}
    )
    st = seed(s, "blk", CORE, 1, depth=1, decode=True, loops=3)
    next(iter(st.spans.values())).ready_since_dispatch = 0
    s._num_dispatches = 6  # >= base_age (4) but < block_age (15)

    def unexpected_build(*args, **kwargs):
        pytest.fail("fast path should bypass ReadyQueueView and LoopBatchBuilder")

    monkeypatch.setattr(scheduler_module, "ReadyQueueView", unexpected_build)
    monkeypatch.setattr(scheduler_module, "LoopBatchBuilder", unexpected_build)
    plan = dispatch(s, Op.CORE_BEST_EFFORT)
    assert plan.op is CORE and plan.num_scheduled_tokens == {"blk": 1}


@pytest.mark.parametrize("ouro", [True, False], ids=["no-coda-layout", "merge-disabled"])
def test_ready_queue_skips_coda_exit_work_when_merge_cannot_use_it(
    batch_scheduler_factory, monkeypatch, ouro
):
    s = batch_scheduler_factory(
        tokens=64,
        slots=8,
        ouro=ouro,
        speculate=not ouro,
        runtime_overrides=None if ouro else {"scheduler_enable_merge": False},
    )
    depth = s.layout.num_loops - 1
    for idx in range(4):
        seed(s, f"core-{idx}", CORE, 1, depth=depth, decode=True)
    if not ouro:
        seed(s, "ready-coda", CODA, 1, depth=depth, decode=True)

    def unexpected_draft_check(*args, **kwargs):
        pytest.fail("_proposes_draft should be skipped when CODA exit indexing is disabled")

    monkeypatch.setattr(s, "_proposes_draft", unexpected_draft_check)
    q = view(s)
    assert not q.exits_by_coda
    assert q.core_stats.num_ready_spans == 4
    if ouro:
        assert not q.coda_by_key
    else:
        assert len(q.coda_by_key) == 1
        plan = dispatch(s, Op.CODA_SUBMIT)
        assert plan.op is CODA and plan.num_scheduled_tokens == {"ready-coda": 1}
