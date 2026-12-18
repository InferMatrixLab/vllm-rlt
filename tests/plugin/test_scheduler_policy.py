"""Operation-driven scheduler regressions with real KV reservations."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.plugin._scheduler_helpers import CODA, CORE, PRE, complete, dispatch, request, seed, view
from vllm_rlt.config import POLICY_ORDERS, LoopRuntimeConfig
from vllm_rlt.core.batch_builder import LoopBatchBuilder
from vllm_rlt.core.loop_types import LoopLayout
from vllm_rlt.core.scheduling_policy import ScheduleOp as Op
from vllm_rlt.core.scheduling_policy import (
    estimate_batches,
    estimate_dispatches_saved,
    fallback_ops,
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
    ("has_prelude", "has_coda", "expected_fallback"),
    [
        (False, False, (Op.CORE_BEST_EFFORT,)),
        (True, False, (Op.CORE_BEST_EFFORT, Op.PRELUDE_SUBMIT)),
        (False, True, (Op.CODA_SUBMIT, Op.CORE_BEST_EFFORT)),
        (True, True, (Op.CODA_SUBMIT, Op.CORE_BEST_EFFORT, Op.PRELUDE_SUBMIT)),
    ],
    ids=("core-only", "prelude-core", "core-coda", "three-stage"),
)
def test_policy_order_filters_unsupported_stage_ops_while_preserving_order(
    policy_name, has_prelude, has_coda, expected_fallback
):
    config = LoopRuntimeConfig(scheduler_policy_order=policy_name)
    layout = LoopLayout(
        num_loops=4, has_prelude=has_prelude, has_coda=has_coda, variable_depth=False
    )
    full_order = policy_order(config)
    filtered = policy_order(config, layout)

    assert fallback_ops(layout) == expected_fallback
    assert filtered[-len(expected_fallback) :] == expected_fallback
    # Remaining ops must preserve the exact relative order from the full policy.
    indices = [full_order.index(op) for op in filtered]
    assert indices == sorted(indices)
    assert (Op.PRELUDE_FOR_CORE_REFILL in filtered) is has_prelude
    assert (Op.PRELUDE_SUBMIT in filtered) is has_prelude
    assert (Op.CORE_FOR_CODA_MERGE in filtered) is has_coda
    assert (Op.CODA_SUBMIT in filtered) is has_coda
    assert (Op.CODA_FOR_PRELUDE_MERGE in filtered) is (has_prelude and has_coda)

    if not has_prelude and not has_coda and policy_name == "policy_a":
        assert filtered == (
            Op.AGING_SUBMIT,
            Op.SAME_DEPTH_CORE_FULL,
            Op.CROSS_DEPTH_CORE_FULL,
            Op.CORE_BEST_EFFORT,
        )


def test_core_only_and_two_stage_schedulers_visit_only_applicable_policies(
    batch_scheduler_factory, monkeypatch
):
    # CORE-only (Ouro): partial multi-depth work falls through to CORE_BEST_EFFORT
    # without visiting any PRELUDE or CODA policy.
    ouro = batch_scheduler_factory(ouro=True, tokens=16, slots=4)
    seed(ouro, "r0", CORE, 1, depth=0, decode=True, loops=4)
    seed(ouro, "r1", CORE, 1, depth=1, decode=True, loops=4)
    visited: list[Op] = []
    orig_candidates = LoopBatchBuilder.candidates

    def trace_candidates(self, op):
        visited.append(op)
        return orig_candidates(self, op)

    monkeypatch.setattr(LoopBatchBuilder, "candidates", trace_candidates)
    plan = dispatch(ouro, Op.CORE_BEST_EFFORT)
    assert plan.op is CORE
    assert visited == [
        Op.AGING_SUBMIT,
        Op.SAME_DEPTH_CORE_FULL,
        Op.CROSS_DEPTH_CORE_FULL,
        Op.CORE_BEST_EFFORT,
    ]

    # Two-stage PRELUDE+CORE: visits PRELUDE_FOR_CORE_REFILL and CORE_BEST_EFFORT,
    # never any CODA policy.
    pre_core = batch_scheduler_factory(
        tokens=16,
        slots=4,
        text_config=SimpleNamespace(
            model_type="dory", n_recurrent_loops=3, n_input_layers=1, n_output_layers=0
        ),
    )
    seed(pre_core, "p0", PRE, 2)
    seed(pre_core, "c1", CORE, 2, depth=1)
    visited.clear()
    dispatch(pre_core, Op.CORE_BEST_EFFORT)
    assert visited == [
        Op.AGING_SUBMIT,
        Op.SAME_DEPTH_CORE_FULL,
        Op.CROSS_DEPTH_CORE_FULL,
        Op.PRELUDE_FOR_CORE_REFILL,
        Op.CORE_BEST_EFFORT,
    ]

    # Two-stage CORE+CODA: visits CORE_FOR_CODA_MERGE and CODA_SUBMIT,
    # never any PRELUDE policy.
    core_coda = batch_scheduler_factory(
        tokens=16,
        slots=4,
        text_config=SimpleNamespace(
            model_type="dory", n_recurrent_loops=3, n_input_layers=0, n_output_layers=1
        ),
    )
    seed(core_coda, "c0", CORE, 2, depth=0)
    seed(core_coda, "d0", CODA, 2, depth=2)
    visited.clear()
    dispatch(core_coda, Op.CODA_SUBMIT)
    assert visited == [
        Op.AGING_SUBMIT,
        Op.SAME_DEPTH_CORE_FULL,
        Op.CROSS_DEPTH_CORE_FULL,
        Op.CORE_FOR_CODA_MERGE,
        Op.CODA_SUBMIT,
    ]


def test_fallback_order_excludes_missing_stages_under_speculation(
    batch_scheduler_factory, monkeypatch
):
    from vllm_rlt.core import scheduling_policy as policy_module

    # A hypothetical two-stage CORE+CODA speculative layout must not emit PRELUDE_SUBMIT
    # or drop CORE_BEST_EFFORT from fallback_order(), and must reuse precomputed _fallback_ops.
    s = batch_scheduler_factory(
        tokens=8,
        slots=4,
        speculate=True,
        additional_config={"rlt_speculative_tokens": 4},
    )
    s.layout = replace(s.layout, has_prelude=False)
    s._schedule_ops = policy_order(s.options, s.layout)
    s._fallback_ops = fallback_ops(s.layout)

    seed(s, "c0", CORE, 1, depth=1, decode=True)
    seed(s, "d0", CODA, 1, depth=2, decode=True)

    def unexpected_fallback_ops(*args, **kwargs):
        pytest.fail("fallback_order() should reuse scheduler._fallback_ops")

    monkeypatch.setattr(policy_module, "fallback_ops", unexpected_fallback_ops)
    order = LoopBatchBuilder(s, view(s), s._prefill_capacity()).fallback_order()
    assert order == (Op.CODA_SUBMIT, Op.CORE_BEST_EFFORT)
    assert Op.PRELUDE_SUBMIT not in order


def test_ready_queue_skips_coda_indexes_when_no_coda_or_merge_disabled(
    batch_scheduler_factory, monkeypatch
):
    from vllm_rlt.core import ready_queue as ready_queue_module

    ouro = batch_scheduler_factory(ouro=True, tokens=16, slots=4)
    seed(ouro, "term", CORE, 2, depth=3, loops=4)

    def unexpected_coda_key(*args, **kwargs):
        pytest.fail("coda_key should not run for CORE items without CODA merges")

    monkeypatch.setattr(ready_queue_module, "coda_key", unexpected_coda_key)
    q = view(ouro)
    assert q.exits_by_coda == {}
    assert q.coda_by_key == {}
    assert q.core_stats.num_known_exit_spans == 1

    # Three-stage model with merge disabled also skips exits_by_coda on terminal CORE spans.
    no_merge = batch_scheduler_factory(
        tokens=16, slots=4, runtime_overrides={"scheduler_enable_merge": False}
    )
    seed(no_merge, "term3", CORE, 2, depth=2, loops=3)
    q_nm = view(no_merge)
    assert q_nm.exits_by_coda == {}
    assert q_nm.core_stats.num_known_exit_spans == 1


def test_fast_paths_avoid_view_and_builder_and_preserve_kv_fallback(
    batch_scheduler_factory, monkeypatch
):
    from vllm_rlt.core import scheduler as scheduler_module

    # 1. Single-request prefill PRELUDE fast path bypasses ReadyQueueView & LoopBatchBuilder.
    s = batch_scheduler_factory(tokens=8, slots=4)
    s.add_request(request("p1", prompt=[1, 2, 3, 4], max_tokens=2))

    def unexpected_build(*args, **kwargs):
        pytest.fail("fast path should bypass ReadyQueueView and LoopBatchBuilder construction")

    monkeypatch.setattr(scheduler_module, "ReadyQueueView", unexpected_build)
    monkeypatch.setattr(scheduler_module.LoopBatchBuilder, "__init__", unexpected_build)
    plan = dispatch(s, Op.PRELUDE_SUBMIT)
    assert plan.op is PRE and plan.num_scheduled_tokens == {"p1": 4}
    complete(s, plan)

    # 2. Single-request Ouro reserved CORE takes uniform fast path without building queue view.
    ouro = batch_scheduler_factory(ouro=True, tokens=8, slots=4)
    seed(ouro, "o1", CORE, 1, depth=1, decode=True, loops=4)
    plan_o = dispatch(ouro, Op.CORE_BEST_EFFORT)
    assert plan_o.op is CORE and plan_o.num_scheduled_tokens == {"o1": 1}

    # 3. Block-spec decode waiting between base aging (4) and block decode aging (15)
    #    still takes the uniform fast path without constructing ReadyQueueView / LoopBatchBuilder.
    sb = batch_scheduler_factory(
        tokens=16,
        slots=4,
        speculate=True,
        additional_config={"rlt_speculative_tokens": 4},
    )
    st = seed(sb, "blk", CORE, 1, depth=1, decode=True, loops=3)
    next(iter(st.spans.values())).ready_since_dispatch = 0
    sb._num_dispatches = 6  # >= base_age (4) but < block_age (15)
    plan_b = dispatch(sb, Op.CORE_BEST_EFFORT)
    assert plan_b.op is CORE and plan_b.num_scheduled_tokens == {"blk": 1}

    # 4. Single-request PRELUDE KV failure falls back cleanly through _retry_blocked_entries
    #    to a 1-token entry without constructing ReadyQueueView / LoopBatchBuilder.
    tight = batch_scheduler_factory(tokens=16, slots=4, num_kv_blocks=2, block_size=4)
    tight.add_request(request("big", prompt=list(range(12)), max_tokens=2))
    plan_retry = dispatch(tight, Op.PRELUDE_SUBMIT)
    assert plan_retry.op is PRE and plan_retry.num_scheduled_tokens == {"big": 1}
