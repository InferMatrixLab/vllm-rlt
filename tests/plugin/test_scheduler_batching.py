"""Operation-driven scheduler regressions with real KV reservations."""

import pytest

from tests.plugin._scheduler_helpers import (
    CODA,
    CORE,
    PRE,
    aborted,
    complete,
    dispatch,
    request,
    seed,
    view,
)
from vllm_rlt.config import POLICY_ORDERS
from vllm_rlt.core.ready_queue import QueueStats
from vllm_rlt.core.scheduling_policy import ScheduleOp as Op


@pytest.mark.parametrize(
    ("a", "b", "expected", "count"),
    [
        (64, 0, Op.SAME_DEPTH_CORE_FULL, 64),  # C1
        (32, 32, Op.CROSS_DEPTH_CORE_FULL, 64),  # C2
        (64, 32, Op.SAME_DEPTH_CORE_FULL, 64),  # C3
        (16, 8, Op.CORE_BEST_EFFORT, 24),  # C8
    ],
)
def test_core_decisions(batch_scheduler_factory, a, b, expected, count):
    s = batch_scheduler_factory()
    if b:  # Put the competing depth first to exercise anchor selection.
        seed(s, "d1", CORE, b, depth=1)
    seed(s, "d0", CORE, a)
    plan = dispatch(s, expected)
    assert plan.total_num_scheduled_tokens == count
    assert {i.depth for i in plan.spans} == ({0, 1} if 0 < a < 64 else {0})


def test_c7_indivisible_exits_cannot_save_a_dispatch(batch_scheduler_factory):
    s = batch_scheduler_factory()
    seed(s, "core", CORE, 40, depth=2)
    seed(s, "coda", CODA, 40, depth=2)
    assert dispatch(s, Op.CODA_SUBMIT).num_scheduled_tokens == {"coda": 40}


def test_c9_mixed_core_full_and_indivisible_gap(batch_scheduler_factory):
    s = batch_scheduler_factory()
    seed(s, "large", CORE, 62)
    seed(s, "cannot-fit", CORE, 4)
    seed(s, "a", CORE, decode=True)
    seed(s, "b", CORE, decode=True)
    step = dispatch(s, Op.SAME_DEPTH_CORE_FULL)
    assert step.num_scheduled_tokens == {"large": 62, "a": 1, "b": 1}
    assert next(iter(s._request_states["cannot-fit"].spans.values())).token_count == 4


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_reserve_for_decode_prelude_and_already_ready_core0(
    batch_scheduler_factory, async_scheduling
):
    s = batch_scheduler_factory(tokens=8, slots=4, async_scheduling=async_scheduling)
    seed(s, "prompt", PRE, 8)
    seed(s, "entry", PRE, decode=True)
    seed(s, "core", CORE, decode=True)
    plan = dispatch(s, Op.PRELUDE_FOR_CORE_REFILL)
    assert plan.num_scheduled_tokens == {"prompt": 6, "entry": 1}
    complete(s, plan)
    assert dispatch(s, Op.SAME_DEPTH_CORE_FULL).num_scheduled_tokens == {
        "prompt": 6,
        "entry": 1,
        "core": 1,
    }


def test_c12_basic_fallback_order_and_slot_full(batch_scheduler_factory):
    s = batch_scheduler_factory(
        tokens=64,
        slots=4,
        runtime_overrides={
            "scheduler_enable_full_core": False,
            "scheduler_enable_merge": False,
        },
    )
    seed(s, "core", CORE, decode=True)
    seed(s, "entry", PRE)
    seed(s, "coda", CODA, decode=True, depth=2)
    assert dispatch(s, Op.CODA_SUBMIT).op is CODA
    assert dispatch(s, Op.CORE_BEST_EFFORT).op is CORE
    assert dispatch(s, Op.PRELUDE_SUBMIT).op is PRE
    assert not dispatch(s, None).spans
    s = batch_scheduler_factory(tokens=64, slots=2)
    for name in "ab":
        seed(s, name, CORE, decode=True)
    step = dispatch(s, Op.SAME_DEPTH_CORE_FULL)
    assert len(step.spans) == step.total_num_scheduled_tokens == 2


@pytest.mark.parametrize(
    ("shallow", "deep", "priority", "expected_depth"),
    [(1, 3, 0, 1), (3, 1, 0, 0), (2, 2, 0, 1), (1, 3, -1, 0)],
)
def test_best_effort_core_wave_size_depth_and_request_priority(
    batch_scheduler_factory, shallow, deep, priority, expected_depth
):
    s = batch_scheduler_factory(policy="priority", runtime_overrides={"cross_depth_decode": False})
    for i in range(shallow):
        state = seed(s, f"shallow-{i}", CORE, decode=True, priority=priority)
        next(iter(state.spans.values())).ready_since_dispatch = 0
    s._num_dispatches = 1
    for i in range(deep):
        seed(s, f"deep-{i}", CORE, decode=True, depth=1)
    plan = dispatch(s, Op.CORE_BEST_EFFORT)
    assert {i.depth for i in plan.spans} == {expected_depth}
    assert len(plan.spans) == (deep if expected_depth else shallow)


@pytest.mark.parametrize("wide_priority", [0, -1])
def test_coda_submit_compares_compatible_cohorts_by_priority_then_slots(
    batch_scheduler_factory, wide_priority
):
    s = batch_scheduler_factory(
        speculate=True, policy="priority", additional_config={"rlt_speculative_tokens": 4}
    )
    cohorts = (("wide", 6, wide_priority), ("narrow-0", 3, 0), ("narrow-1", 3, 0))
    for name, limit, priority in cohorts:
        state = seed(s, name, CODA, depth=2, decode=True, max_tokens=limit, priority=priority)
        verify = next(iter(state.spans.values()))
        verify.token_count = verify.speculative_block.token_count
    for index in range(2):
        seed(s, f"core-{index}", CORE, decode=True, max_tokens=6)
    plan = dispatch(s, Op.CODA_SUBMIT)
    assert plan.num_scheduled_tokens == (
        {"wide": 5} if wide_priority < 0 else {"narrow-0": 2, "narrow-1": 2}
    )


@pytest.mark.parametrize(
    "runtime_overrides, shared_kv",
    [
        ({"cross_depth_decode": False}, False),
        ({"scheduler_enable_cross_depth": False}, False),
        ({"scheduler_enable_full_core": False}, False),
        ({}, True),
    ],
)
def test_c13_no_unsupported_or_disabled_cross_depth(
    batch_scheduler_factory, runtime_overrides, shared_kv
):
    s = batch_scheduler_factory(tokens=2, runtime_overrides=runtime_overrides, shared_kv=shared_kv)
    seed(s, "a", CORE, decode=True)
    seed(s, "b", CORE, depth=1, decode=True)
    step = dispatch(s, Op.CORE_BEST_EFFORT)
    assert len(step.spans) == 1


def test_c14_ouro_adaptive_receipt_controls_exit(batch_scheduler_factory):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    s = batch_scheduler_factory(ouro=True, async_scheduling=True)
    s.add_request(req := request("adaptive", threshold=0.5))
    for depth in range(s.layout.num_loops):
        plan = s.schedule()
        assert plan.op is CORE and plan.spans[0].depth == depth and not plan.spans[0].check_exit
        complete(s, plan)
    adaptive = s.schedule()
    assert adaptive.spans[0].check_exit
    assert not s.schedule().spans
    out = s.update_from_output(
        adaptive,
        LoopModelRunnerOutput(
            req_ids=["adaptive"],
            sampled_token_ids=[[43]],
            exit_depths=(0,),
        ),
    )
    assert out[0].outputs[0].new_token_ids == [43] and req.num_computed_tokens == 4
    state = s._request_states["adaptive"]
    work = s._reserve_span(state, 1, [])
    work.next_depth = work.depth_limit - 1
    assert view(s).core_stats.num_known_exit_spans == 0


def test_c17_async_submit_and_receipt_do_not_duplicate_work(batch_scheduler_factory):
    s = batch_scheduler_factory(async_scheduling=True)
    req = seed(s, "one", PRE, 3).request
    pre = s.schedule()
    assert view(s).core_stats == QueueStats(3, 1, 0, 0, 1)
    first = s.schedule()
    before = view(s).core_by_depth[1].stats
    assert before == QueueStats(3, 1, 0, 0, 2)
    complete(s, pre)
    assert view(s).core_by_depth[1].stats == before
    second, third = s.schedule(), s.schedule()
    assert view(s).coda.stats == QueueStats(3, 1, 0, 0, 4)
    coda = s.schedule()
    assert not s.schedule().spans
    for plan in (first, second, third, coda):
        complete(s, plan)
    assert list(req.output_token_ids) == [42] and not s._submissions_by_output_id


def test_c18_async_cancellation_removes_ready_work_and_waits_to_free_kv(batch_scheduler_factory):
    s = batch_scheduler_factory(async_scheduling=True)
    seed(s, "cancel", PRE)
    free = s._kv_cache_manager.block_pool.get_num_free_blocks()
    pre, core = s.schedule(), s.schedule()
    s.finish_requests("cancel", aborted())
    assert view(s).stats == QueueStats() and not s.schedule().spans
    complete(s, pre)
    assert s.has_request("cancel") and s._kv_cache_manager.block_pool.get_num_free_blocks() < free
    complete(s, core)
    assert (
        not s.has_request("cancel") and s._kv_cache_manager.block_pool.get_num_free_blocks() == free
    )


@pytest.mark.parametrize("order", POLICY_ORDERS)
def test_policy_cross_depth_full_vs_coda_continuation(batch_scheduler_factory, order):
    s = batch_scheduler_factory(tokens=8, runtime_overrides={"scheduler_policy_order": order})
    seed(s, "d0", CORE, 4)
    seed(s, "d1", CORE, 4, depth=1)
    seed(s, "coda", CODA, decode=True, depth=2, max_tokens=5)
    seed(s, "entry", PRE, 5)  # Fits the CODA continuation but cannot refill CORE[0].
    if order in ("policy_b", "policy_c"):
        assert dispatch(s, Op.CODA_FOR_PRELUDE_MERGE).op is CODA
    else:
        assert dispatch(s, Op.CROSS_DEPTH_CORE_FULL).total_num_scheduled_tokens == 8


def test_split_prefill_coda_respects_worker_depth(scheduler_factory):
    s = scheduler_factory(
        policy="priority",
        max_num_batched_tokens=8,
        split_prefill_coda=True,
        runtime_overrides={"unified_coda": False},
    )
    seed(s, "decode", CODA, decode=True, depth=0, loops=1, priority=-1)
    prompt = seed(s, "prompt", CODA, 8, depth=2)
    step = s.schedule()
    assert step.op is CODA and step.num_scheduled_tokens == {"decode": 1}
    assert prompt.spans[0].token_count == 8


def test_same_owner_dependency_and_contiguous_preludes(batch_scheduler_factory):
    s = batch_scheduler_factory(tokens=12, slots=3, long_prefill_token_threshold=4)
    seed(s, "request", PRE, 12)
    pre = dispatch(s, Op.PRELUDE_SUBMIT)
    assert [(i.token_start, i.token_count) for i in pre.spans] == [(0, 4), (4, 4), (8, 4)]
    complete(s, pre)
    first = dispatch(s, Op.CORE_BEST_EFFORT)
    assert [(i.chunk_id, i.depth) for i in first.spans] == [(0, 0)]
    complete(s, first)
    pair = dispatch(s, Op.CORE_BEST_EFFORT)
    assert {(i.chunk_id, i.depth) for i in pair.spans} == {(0, 1), (1, 0)}
    complete(s, pair)
    triple = dispatch(s, Op.CROSS_DEPTH_CORE_FULL)
    assert {(i.chunk_id, i.depth) for i in triple.spans} == {(0, 2), (1, 1), (2, 0)}


@pytest.mark.parametrize("async_scheduling", (False, True))
def test_single_prelude_reuses_failed_admission_recovery(
    batch_scheduler_factory, monkeypatch, async_scheduling
):
    s = batch_scheduler_factory(async_scheduling=async_scheduling)
    s.add_request(request("prompt", prompt=list(range(9))))
    allocate = s._kv_cache_manager.allocate_slots
    attempts = []

    def only_one(req, count, *args, **kwargs):
        attempts.append(count)
        return allocate(req, count, *args, **kwargs) if count == 1 else None

    monkeypatch.setattr(s._kv_cache_manager, "allocate_slots", only_one)
    plan = dispatch(s, Op.PRELUDE_SUBMIT)
    assert plan.num_scheduled_tokens == {"prompt": 1}
    assert attempts == [9, 1]


def test_single_prelude_retains_prompt_extensions(batch_scheduler_factory):
    s = batch_scheduler_factory(tokens=16, slots=4, long_prefill_token_threshold=4)
    s.add_request(request("prompt", prompt=list(range(20))))
    plan = dispatch(s, Op.PRELUDE_SUBMIT)
    assert [(span.token_start, span.token_count) for span in plan.spans] == [(0, 4), (4, 4), (8, 4)]


@pytest.mark.parametrize(
    ("chunk", "budget", "expected"),
    [
        (1, 2, {(2, 3): (), (4, 5): (True,)}),
        (2, 3, {(6, 8): (True,)}),
    ],
)
def test_cached_prelude_publishes_only_real_block_deltas(
    scheduler_factory, monkeypatch, chunk, budget, expected
):
    scheduler = scheduler_factory(
        long_prefill_token_threshold=chunk, max_num_seqs=2, max_num_batched_tokens=budget
    )
    scheduler.add_request(request("a", prompt=list(range(24))))
    allocate = scheduler._kv_cache_manager.allocate_slots
    allocations = []

    def record_allocation(*args, **kwargs):
        blocks = allocate(*args, **kwargs)
        assert blocks is not None
        allocations.append(any(blocks.blocks))
        return blocks

    monkeypatch.setattr(scheduler._kv_cache_manager, "allocate_slots", record_allocation)
    seen = {}
    for _ in range(20):
        allocations.clear()
        before = scheduler._kv_cache_manager.get_block_ids("a")
        plan = scheduler.schedule()
        after = scheduler._kv_cache_manager.get_block_ids("a")
        if plan.scheduled_new_reqs:
            (new,) = plan.scheduled_new_reqs
            assert new.block_ids == after
        if plan.op is PRE and plan.scheduled_cached_reqs.req_ids:
            starts = tuple(span.token_start for span in plan.spans)
            if starts in expected:
                seen[starts] = tuple(allocations)
                delta = tuple(new[len(old) :] for old, new in zip(before, after, strict=True))
                assert plan.scheduled_cached_reqs.new_block_ids == [delta if any(delta) else None]
        complete(scheduler, plan)
        if seen.keys() == expected.keys():
            break
    assert seen == expected


@pytest.mark.parametrize(
    ("stage", "tokens", "slots", "op"),
    [
        (PRE, 4, 4, Op.PRELUDE_SUBMIT),
        (CORE, 2, 4, Op.SAME_DEPTH_CORE_FULL),
        (CORE, 4, 2, Op.SAME_DEPTH_CORE_FULL),
        (CORE, 4, 4, Op.CORE_BEST_EFFORT),
        (CODA, 4, 4, Op.CODA_SUBMIT),
    ],
)
def test_uniform_batch_bypasses_builder_in_request_order(
    batch_scheduler_factory, monkeypatch, stage, tokens, slots, op
):
    from vllm_rlt.core import scheduler as scheduler_module

    s = batch_scheduler_factory(tokens=tokens, slots=slots, policy="priority")
    for name, priority in (("last", 1), ("first", 0)):
        state = seed(s, name, CODA if stage is PRE else stage, decode=True, priority=priority)
        state.request.arrival_time = 0
    if stage is PRE:
        complete(s, dispatch(s, Op.CODA_SUBMIT))

    def unexpected_builder(*args):
        pytest.fail("eligible uniform work should bypass batch construction")

    monkeypatch.setattr(scheduler_module, "LoopBatchBuilder", unexpected_builder)
    assert [span.request_id for span in dispatch(s, op).spans] == ["first", "last"]


@pytest.mark.parametrize("async_scheduling", (False, True), ids=("sync", "async"))
def test_uniform_decode_chains_all_core_depths(batch_scheduler_factory, async_scheduling):
    s = batch_scheduler_factory(async_scheduling=async_scheduling)
    states = [seed(s, name, CORE, decode=True, loops=3, max_tokens=2) for name in ("a", "b")]
    work = [next(iter(state.spans.values())) for state in states]

    chain = dispatch(s, Op.CORE_BEST_EFFORT)
    assert chain.op is CORE and chain.core_end_depth == 2
    assert chain.num_scheduled_tokens == {"a": 1, "b": 1}
    assert all(span.depth == 0 and span.last_core and not span.sample for span in chain.spans)
    assert s._num_dispatches == 3
    assert all(item.completed_depth == -1 for item in work)
    if async_scheduling:
        assert all(item.next_op is CODA and item.next_depth == 2 for item in work)
        coda = dispatch(s, Op.CODA_SUBMIT)
    else:
        assert all(item.next_op is None for item in work)
        assert not dispatch(s, None).spans

    assert not complete(s, chain)
    assert all(item.completed_depth == 2 and item.next_depth == 2 for item in work)
    if not async_scheduling:
        assert all(item.next_op is CODA for item in work)
        coda = dispatch(s, Op.CODA_SUBMIT)
    assert coda.op is CODA and all(span.depth == 2 for span in coda.spans)
    assert not dispatch(s, None).spans
    outputs = complete(s, coda)[0].outputs
    assert {out.request_id: out.new_token_ids for out in outputs} == {"a": [42], "b": [42]}
    assert not s._request_states and not s._submissions_by_output_id


@pytest.mark.parametrize(
    ("settings", "decode"),
    (
        pytest.param({}, False, id="prefill"),
        pytest.param({"speculate": True}, True, id="self-speculation"),
        pytest.param(
            {"async_scheduling": True, "speculate": True, "pipeline": True},
            True,
            id="decode-pipeline",
        ),
        pytest.param({"ouro": True}, True, id="ouro"),
        pytest.param({"data_parallel_size": 2}, True, id="data-parallel"),
    ),
)
@pytest.mark.parametrize("stage", (PRE, CORE))
def test_chaining_requires_ordinary_inkling_decode(
    batch_scheduler_factory, settings, decode, stage
):
    s = batch_scheduler_factory(**settings)
    seed(s, "row", stage, decode=decode, depth=1, loops=3)
    plan = s.schedule()
    assert not plan.fused_token and plan.core_end_depth is None
    assert plan.op is (CORE if stage is CORE else s.layout.first_op)
    assert plan.spans[0].depth == int(stage is CORE) and not plan.spans[0].last_core
    assert s._num_dispatches == 1


@pytest.mark.parametrize("loops", (1, 2, 3))
@pytest.mark.parametrize("batch_size", (1, 4))
@pytest.mark.parametrize("async_scheduling", (False, True), ids=("sync", "async"))
def test_uniform_decode_fuses_a_whole_token(
    batch_scheduler_factory, loops, batch_size, async_scheduling
):
    s = batch_scheduler_factory(async_scheduling=async_scheduling)
    free = s._kv_cache_manager.block_pool.get_num_free_blocks()
    requests = [request(str(i), loops=loops, max_tokens=3) for i in range(batch_size)]
    for req in requests:
        s.add_request(req)
    for op in (PRE, CORE, CORE, CORE, CODA):
        prefill = s.schedule()
        assert prefill.op is op and not prefill.fused_token
        assert len(prefill.spans) == batch_size and all(span.prefill for span in prefill.spans)
        complete(s, prefill)

    def submit(position):
        before = s._num_dispatches
        plan = dispatch(s, Op.PRELUDE_SUBMIT)
        assert plan.op is CODA and plan.fused_token and plan.core_end_depth == loops - 1
        assert s._num_dispatches - before == loops + 2
        assert plan.num_scheduled_tokens == {req.request_id: 1 for req in requests}
        assert all(
            span.token_start == position and span.depth == 0 and span.last_core and span.sample
            for span in plan.spans
        )
        work = [s._request_states[req.request_id].spans[position] for req in requests]
        assert all(item.next_op is None and item.completed_depth == -1 for item in work)
        return plan, work

    first, first_work = submit(3)
    if async_scheduling:
        last, last_work = submit(4)
        assert all(item.awaiting_coda_at == 3 for item in last_work)
        assert all(req.num_output_placeholders == 2 for req in requests)
    assert not s.schedule().spans
    assert all(req.num_computed_tokens == 3 and req.num_output_tokens == 1 for req in requests)

    assert len(complete(s, first, token=43)[0].outputs) == batch_size
    assert all(item.completed_depth == loops - 1 for item in first_work)
    if not async_scheduling:
        last, last_work = submit(4)
    assert all(item.awaiting_coda_at is None for item in last_work)
    assert not s.schedule().spans
    outputs = complete(s, last, token=44)[0].outputs
    assert len(outputs) == batch_size and all(str(out.finish_reason) == "length" for out in outputs)
    assert all(item.completed_depth == loops - 1 for item in last_work)
    for req in requests:
        assert list(req.output_token_ids) == [42, 43, 44]
        assert req.num_computed_tokens == 5 and not req.num_output_placeholders
    assert (
        not s._request_states
        and not s._submissions_by_output_id
        and s._kv_cache_manager.block_pool.get_num_free_blocks() == free
    )
    assert s.schedule().finished_req_ids == {req.request_id for req in requests}


@pytest.mark.parametrize("depths", ((1, 3) * 4, (1, 1, 2, 3) * 8), ids=("w6-c8", "mixed-c32"))
def test_mixed_depth_preludes_remain_one_unfused_cohort(batch_scheduler_factory, depths):
    s = batch_scheduler_factory()
    for index, depth in enumerate(depths):
        seed(s, str(index), PRE, decode=True, loops=depth)
    plan = s.schedule()
    assert plan.op is PRE and not plan.fused_token and plan.core_end_depth is None
    assert len(plan.spans) == len(depths) and not any(span.sample for span in plan.spans)
