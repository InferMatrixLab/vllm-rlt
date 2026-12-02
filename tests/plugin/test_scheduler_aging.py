"""Operation-driven scheduler regressions with real KV reservations."""

import pytest

from tests.plugin._scheduler_helpers import CODA, CORE, PRE, complete, dispatch, seed, view
from vllm_rlt.core.ready_queue import QueueStats
from vllm_rlt.core.scheduling_policy import ScheduleOp as Op


@pytest.mark.parametrize("aged", [False, True])
@pytest.mark.parametrize("reserve", [False, True])
def test_c10_prelude_decode_reservation_and_aging(batch_scheduler_factory, aged, reserve):
    s = batch_scheduler_factory(
        runtime_overrides={
            "scheduler_enable_decode_reservation": reserve,
            "scheduler_aging_steps": 8,
        }
    )
    prompt = seed(s, "prompt", PRE, 64)
    seed(s, "d1", PRE, decode=True)
    seed(s, "d2", PRE, decode=True)
    if aged:
        s._num_dispatches, prompt.ready_since_dispatch = 8, 0
    plan = dispatch(s, Op.AGING_SUBMIT if aged else Op.PRELUDE_SUBMIT)
    expected = {"prompt": 62, "d1": 1, "d2": 1} if reserve else {"prompt": 64}
    assert plan.num_scheduled_tokens == expected


def test_c11_aging_under_sustained_full_core_counts_only_dispatches(batch_scheduler_factory):
    from vllm.v1.core.sched.interface import PauseState

    s = batch_scheduler_factory(tokens=8, runtime_overrides={"scheduler_aging_steps": 2})
    seed(s, "old-coda", CODA, 1, depth=2, max_tokens=1)
    seed(s, "old-entry", PRE, 1)
    seed(s, "full", CORE, 8)
    complete(s, dispatch(s, Op.SAME_DEPTH_CORE_FULL))
    s.set_pause_state(PauseState.PAUSED_ALL)
    for _ in range(4):
        assert not dispatch(s, None).spans
    assert s._num_dispatches == 1
    s.set_pause_state(PauseState.UNPAUSED)
    complete(s, dispatch(s, Op.SAME_DEPTH_CORE_FULL))
    assert dispatch(s, Op.AGING_SUBMIT).num_scheduled_tokens == {"old-coda": 1}
    assert dispatch(s, Op.AGING_SUBMIT).num_scheduled_tokens == {"old-entry": 1}
    assert s._num_dispatches == 4


def test_aging_core_entry_shares_with_same_stage_decode(batch_scheduler_factory):
    s = batch_scheduler_factory(ouro=True, tokens=8, runtime_overrides={"scheduler_aging_steps": 8})
    prompt = seed(s, "prompt", PRE, 8)  # An unreserved Ouro entry starts at CORE.
    seed(s, "d1", CORE, decode=True)
    seed(s, "d2", CORE, decode=True)
    s._num_dispatches, prompt.ready_since_dispatch = 8, 0
    assert dispatch(s, Op.AGING_SUBMIT).num_scheduled_tokens == {"prompt": 6, "d1": 1, "d2": 1}


@pytest.mark.parametrize(
    ("spec_tokens", "prefill", "age"), [(4, False, 15), (4, True, 4), (1, False, 4), (1, True, 4)]
)
def test_aging_threshold_for_prefill_and_speculative_decode(
    batch_scheduler_factory, spec_tokens, prefill, age
):
    s = batch_scheduler_factory(
        speculate=True, additional_config={"rlt_speculative_tokens": spec_tokens}
    )
    state = seed(s, "waiting", CODA, depth=2, decode=not prefill, max_tokens=12)
    work = next(iter(state.spans.values()))
    if work.speculative_block:
        work.token_count = work.speculative_block.token_count
    work.ready_since_dispatch = 0
    s._num_dispatches = age - 1
    assert view(s).oldest_overdue_work() is None
    s._num_dispatches = age
    assert dispatch(s, Op.AGING_SUBMIT).num_scheduled_tokens == {"waiting": work.token_count}


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_pd_queues_stats_request_order_and_aging_are_independent(batch_scheduler_factory, policy):
    s = batch_scheduler_factory(policy=policy, runtime_overrides={"scheduler_aging_steps": 8})
    a = seed(s, "older", CORE, 3, depth=2, priority=5)
    b = seed(s, "higher-priority", CORE, 2, depth=2, priority=1)
    c = seed(s, "decode", CORE, decode=True, depth=1, loops=2)
    seed(s, "prelude", PRE, 4)
    s._num_dispatches = 9
    next(iter(a.spans.values())).ready_since_dispatch = 3
    next(iter(b.spans.values())).ready_since_dispatch = 0
    next(iter(c.spans.values())).ready_since_dispatch = 2
    q = view(s)
    assert q.stats == QueueStats(10, 4, 6, 3, 0)
    assert q.core_stats == QueueStats(6, 3, 6, 3, 0)
    assert q.core_by_depth[2].prefill_stats == QueueStats(5, 2, 5, 2, 0)
    assert q.core_by_depth[1].decode_stats == QueueStats(1, 1, 1, 1, 2)
    assert q.prelude.stats == QueueStats(4, 1, 0, 0, 9)
    names = [i.request_id for i in q.core_by_depth[2].prefill]
    assert names == (
        ["higher-priority", "older"] if policy == "priority" else ["older", "higher-priority"]
    )
    assert q.oldest_overdue_work().request_id == "higher-priority"


def test_throttled_waiter_does_not_age_while_other_dispatches_run(batch_scheduler_factory):
    s = batch_scheduler_factory(tokens=4, runtime_overrides={"scheduler_aging_steps": 2})
    waiting = seed(s, "waiting", PRE)
    seed(s, "busy", CORE, 4, max_tokens=1)
    complete(s, dispatch(s, Op.SAME_DEPTH_CORE_FULL))
    assert waiting.ready_since_dispatch == 0
    for _ in range(2):
        plan = s.schedule(throttle_prefills=True)
        assert s.last_selected_op is Op.SAME_DEPTH_CORE_FULL
        complete(s, plan)
    assert dispatch(s, Op.CODA_SUBMIT).op is CODA
    assert waiting.ready_since_dispatch == 3


def test_aging_coda_shares_spare_slots_without_splitting_a_reserved_prompt(batch_scheduler_factory):
    s = batch_scheduler_factory(tokens=8, runtime_overrides={"scheduler_aging_steps": 8})
    aged = seed(s, "aged", CODA, 2, depth=2)
    other = seed(s, "prefill", CODA, 6, depth=2)
    seed(s, "decode", CODA, depth=0, decode=True, loops=1)
    s._num_dispatches = 8
    next(iter(aged.spans.values())).ready_since_dispatch = 0
    step = dispatch(s, Op.AGING_SUBMIT)
    assert step.num_scheduled_tokens == {"aged": 2, "decode": 1}
    assert next(iter(other.spans.values())).token_count == 6


@pytest.mark.parametrize("aging", (None, 4), ids=("default16", "explicit4"))
@pytest.mark.parametrize("overdue", (False, True))
def test_single_core_preserves_full_and_aging_selection(
    batch_scheduler_factory, monkeypatch, aging, overdue
):
    from vllm_rlt.core import scheduler as scheduler_module

    settings = {} if aging is None else {"scheduler_aging_steps": aging}
    s = batch_scheduler_factory(slots=1, runtime_overrides=settings)
    state = seed(s, "decode", CORE, decode=True)
    next(iter(state.spans.values())).ready_since_dispatch = 0
    s._num_dispatches = (16 if aging is None else aging) - int(not overdue)
    if not overdue:

        def unexpected_builder(*args):
            pytest.fail("a sole non-overdue CORE should bypass batch construction")

        monkeypatch.setattr(scheduler_module, "LoopBatchBuilder", unexpected_builder)
    op = Op.AGING_SUBMIT if overdue else Op.SAME_DEPTH_CORE_FULL
    assert dispatch(s, op).num_scheduled_tokens == {"decode": 1}


@pytest.mark.parametrize(
    ("age", "full_core", "selected_op", "end_depth"),
    (
        (1, True, Op.SAME_DEPTH_CORE_FULL, 2),
        (2, True, Op.SAME_DEPTH_CORE_FULL, None),
        (4, True, Op.AGING_SUBMIT, None),
        (1, False, Op.CORE_BEST_EFFORT, None),
    ),
)
def test_core_chain_respects_unselected_work_aging_and_policy(
    batch_scheduler_factory, age, full_core, selected_op, end_depth
):
    s = batch_scheduler_factory(
        tokens=1,
        runtime_overrides={"scheduler_aging_steps": 4, "scheduler_enable_full_core": full_core},
    )
    seed(s, "decode", CORE, decode=True, loops=3)
    waiting = seed(s, "waiting", PRE, decode=True)
    s._num_dispatches = 4
    waiting.ready_since_dispatch = s._num_dispatches - age

    plan = dispatch(s, selected_op)
    assert plan.op is (PRE if selected_op is Op.AGING_SUBMIT else CORE)
    assert plan.core_end_depth == end_depth
    assert s._num_dispatches == (5 if end_depth is None else 7)


@pytest.mark.parametrize("stage", (PRE, CORE, CODA, "prefill"))
def test_fused_token_yields_to_other_ready_work(batch_scheduler_factory, stage):
    s = batch_scheduler_factory(tokens=1)
    first = seed(s, "first", PRE, decode=True)
    seed(s, "other", PRE if stage == "prefill" else stage, decode=stage != "prefill")
    s._num_dispatches = s.options.scheduler_aging_steps
    first.ready_since_dispatch = 0
    plan = dispatch(s, Op.AGING_SUBMIT)
    assert plan.op is PRE and plan.num_scheduled_tokens == {"first": 1}
    assert not plan.fused_token
