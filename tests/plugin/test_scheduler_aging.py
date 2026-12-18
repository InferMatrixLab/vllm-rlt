"""Operation-driven scheduler regressions with real KV reservations."""

from collections import deque

import pytest

from tests.plugin._scheduler_helpers import CODA, CORE, PRE, complete, dispatch, request, seed, view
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
    s = batch_scheduler_factory(
        ouro=True, policy="priority", tokens=8, runtime_overrides={"scheduler_aging_steps": 8}
    )
    prompt = seed(s, "prompt", PRE, 8)  # An unreserved Ouro entry starts at CORE.
    seed(s, "d1", CORE, decode=True)
    seed(s, "d2", CORE, decode=True)
    s._num_dispatches, prompt.ready_since_dispatch = 8, 0
    assert dispatch(s, Op.AGING_SUBMIT).num_scheduled_tokens == {"prompt": 6, "d1": 1, "d2": 1}


def test_running_ouro_prompt_keeps_chunk_priority_over_waiting_entries(batch_scheduler_factory):
    s = batch_scheduler_factory(ouro=True, tokens=4, runtime_overrides={"scheduler_aging_steps": 1})
    running = seed(s, "running", PRE, 12, max_tokens=1)
    for depth in range(4):
        first = s.schedule()
        assert first.num_scheduled_tokens == {"running": 4}
        assert first.spans[0].depth == depth
        complete(s, first)
    waiting = seed(s, "waiting", PRE, 4, max_tokens=1)
    waiting.request.arrival_time = running.request.arrival_time - 1

    second = s.schedule()
    assert second.num_scheduled_tokens == {"running": 4}
    (span,) = second.spans
    assert (span.token_start, span.token_end, span.depth) == (4, 8, 0)


def test_ouro_fcfs_preserves_request_order_across_full_core_groups(batch_scheduler_factory):
    scheduler = batch_scheduler_factory(ouro=True, tokens=4, async_scheduling=True)
    seed(scheduler, "older", PRE, 12, max_tokens=1)
    seed(scheduler, "younger", PRE, 12, max_tokens=1)

    first = scheduler.schedule()
    assert first.num_scheduled_tokens == {"older": 4}
    assert first.spans[0].depth == 0
    second = scheduler.schedule()

    assert second.num_scheduled_tokens == {"older": 4}
    assert second.spans[0].depth == 1


@pytest.mark.parametrize("budgets", [(4, 4, 4, 4), (2, 3, 4, 4)], ids=["fixed", "mixed"])
def test_ouro_fcfs_long_prefills_do_not_age_waiters(scheduler_factory, budgets):
    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(
        ouro=True,
        async_scheduling=False,
        max_num_seqs=4,
        max_num_batched_tokens=8,
    )
    requests = [
        request(
            f"prompt-{index}",
            loops=budgets[index % len(budgets)],
            prompt=[index + 1] * 32,
            max_tokens=6,
        )
        for index in range(8)
    ]
    for index, req in enumerate(requests):
        req.arrival_time = index
    for req in requests[:4]:
        scheduler.add_request(req)
    waiting = deque(requests[4:])

    for _ in range(512):
        if not scheduler.has_requests():
            break
        plan = scheduler.schedule()
        if any(span.prefill for span in plan.spans):
            assert scheduler.last_selected_op is not Op.AGING_SUBMIT
            assert (
                sum(
                    req.status == RequestStatus.RUNNING
                    and req.num_computed_tokens < req.num_prompt_tokens
                    for req in requests
                )
                <= 2
            )
        for output in complete(scheduler, plan).values():
            for result in output.outputs:
                if result.finish_reason is not None and waiting:
                    scheduler.add_request(waiting.popleft())
    assert all(req.is_finished() for req in requests)


def test_ouro_fcfs_still_ages_running_core_work(batch_scheduler_factory):
    scheduler = batch_scheduler_factory(
        ouro=True,
        tokens=4,
        runtime_overrides={"scheduler_aging_steps": 8},
    )
    running = seed(scheduler, "running", CORE, 2, depth=2)
    seed(scheduler, "waiting", PRE, 4)
    next(iter(running.spans.values())).ready_since_dispatch = 0
    scheduler._num_dispatches = 8

    assert dispatch(scheduler, Op.AGING_SUBMIT).num_scheduled_tokens == {"running": 2}


@pytest.mark.parametrize("mid_pass", ["decode", "prefill"])
def test_ouro_fcfs_keeps_mid_pass_running_work_ahead_of_new_prefills(
    batch_scheduler_factory, mid_pass
):
    scheduler = batch_scheduler_factory(ouro=True, tokens=8, slots=6)
    if mid_pass == "decode":
        seed(scheduler, "decode-0", CORE, depth=1, decode=True)
        seed(scheduler, "decode-1", CORE, depth=1, decode=True)
        expected = {"decode-0": 1, "decode-1": 1}
    else:
        seed(scheduler, "running-prefill", CORE, 2, depth=1)
        expected = {"running-prefill": 2}
    # More waiting requests than running rows also fill the token budget at depth 0.
    for index in range(4):
        seed(scheduler, f"new-{index}", PRE, 2)

    plan = dispatch(scheduler, Op.CORE_BEST_EFFORT)
    assert plan.num_scheduled_tokens == expected
    assert all(span.depth == 1 for span in plan.spans)


def test_ouro_fcfs_staggered_arrival_preserves_batch_order(scheduler_factory):
    scheduler = scheduler_factory(
        ouro=True,
        async_scheduling=False,
        max_num_seqs=8,
        max_num_batched_tokens=16,
    )
    first = request("r0", prompt=[1] * 4, max_tokens=2)
    first.arrival_time = 0.0
    scheduler.add_request(first)

    ttft_steps = {}
    added_later = False
    for step in range(1, 32):
        if step == 2 and not added_later:
            for index in range(1, 7):
                later = request(f"r{index}", prompt=[index + 1] * 4, max_tokens=2)
                later.arrival_time = float(index)
                scheduler.add_request(later)
            added_later = True
        if not scheduler.has_requests():
            break
        plan = scheduler.schedule()
        for output in complete(scheduler, plan).values():
            for result in output.outputs:
                if result.new_token_ids and result.request_id not in ttft_steps:
                    ttft_steps[result.request_id] = step

    # r0 finishes its 4 passes first, then joins r1..r3 (plus 3 tokens of r4) at step 5.
    assert ttft_steps["r0"] == 4
    assert [ttft_steps[f"r{index}"] for index in range(1, 4)] == [8, 8, 8]
    assert [ttft_steps[f"r{index}"] for index in range(4, 7)] == [12, 12, 12]


def test_ouro_fcfs_short_decode_plus_waiter_does_not_strand_mid_pass_prefill(
    batch_scheduler_factory,
):
    scheduler = batch_scheduler_factory(ouro=True, tokens=8, slots=4)
    # A short-budget decode back at depth 0 paired with a waiting prompt reaches the 8-token cap,
    # while an admitted prefill chunk sits at depth 3 one token short of full.
    seed(scheduler, "short-decode-0", CORE, depth=0, decode=True)
    seed(scheduler, "short-decode-1", CORE, depth=0, decode=True)
    seed(scheduler, "mid-prefill", CORE, 7, depth=3)
    seed(scheduler, "waiter", PRE, 6)

    plan = dispatch(scheduler, Op.CORE_BEST_EFFORT)
    assert plan.num_scheduled_tokens == {"mid-prefill": 7}
    assert plan.spans[0].depth == 3


def test_ouro_fcfs_best_effort_agrees_with_full_on_mixed_depth_decode_and_waiter(
    scheduler_factory,
):
    scheduler = scheduler_factory(
        ouro=True, async_scheduling=False, max_num_seqs=4, max_num_batched_tokens=8
    )
    for name, loops in (("short-a", 1), ("short-b", 1), ("deep", 4)):
        req = request(name, loops=loops, prompt=[1], max_tokens=3)
        scheduler.add_request(req)
    for _ in range(4):
        complete(scheduler, scheduler.schedule())
    # Depth 0 decode: short-a/b emit and return to depth 0, while deep advances to depth 1.
    first_decode = scheduler.schedule()
    assert first_decode.num_scheduled_tokens == {"short-a": 1, "short-b": 1, "deep": 1}
    complete(scheduler, first_decode)

    # A 6-token waiter fills depth 0 (1+1+6), rejected by SAME_DEPTH_CORE_FULL.
    # CORE_BEST_EFFORT must agree and finish deep at depth 1 instead of submitting 1+1+6.
    scheduler.add_request(request("waiter", prompt=[2] * 6, max_tokens=1))
    next_plan = scheduler.schedule()
    assert next_plan.num_scheduled_tokens == {"deep": 1}
    assert next_plan.spans[0].depth == 1


@pytest.mark.parametrize("asynchronous", [False, True])
def test_new_ouro_request_can_win_the_next_core_decision(batch_scheduler_factory, asynchronous):
    scheduler = batch_scheduler_factory(
        ouro=True, tokens=4, policy="priority", async_scheduling=asynchronous
    )
    seed(scheduler, "running", PRE, 12, max_tokens=1, priority=10)
    first = scheduler.schedule()
    assert first.num_scheduled_tokens == {"running": 4}
    assert first.spans[0].depth == 0 and not first.spans[0].last_core
    if not asynchronous:
        complete(scheduler, first)
    seed(scheduler, "higher", PRE, 4, max_tokens=1, priority=0)

    next_step = scheduler.schedule()
    assert next_step.num_scheduled_tokens == {"higher": 4}
    assert next_step.spans[0].depth == 0
    if asynchronous:
        complete(scheduler, first)
    complete(scheduler, next_step)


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
    assert view(s).aging_candidates() == ()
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
    assert [i.request_id for i in q.aging_candidates()] == ["higher-priority"]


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

        def unexpected_builder(*args, **kwargs):
            pytest.fail("a sole non-overdue CORE should bypass batch construction")

        monkeypatch.setattr(scheduler_module, "ReadyQueueView", unexpected_builder)
        monkeypatch.setattr(scheduler_module.LoopBatchBuilder, "__init__", unexpected_builder)
    op = Op.AGING_SUBMIT if overdue else Op.SAME_DEPTH_CORE_FULL
    assert dispatch(s, op).num_scheduled_tokens == {"decode": 1}
