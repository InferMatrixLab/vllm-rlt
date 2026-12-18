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

    def unexpected_builder(*args, **kwargs):
        pytest.fail("eligible uniform work should bypass batch construction")

    monkeypatch.setattr(scheduler_module, "ReadyQueueView", unexpected_builder)
    monkeypatch.setattr(scheduler_module.LoopBatchBuilder, "__init__", unexpected_builder)
    assert [span.request_id for span in dispatch(s, op).spans] == ["first", "last"]


def test_core_batch_building_avoids_redundant_token_scans_and_tracks_block_groups(
    batch_scheduler_factory, monkeypatch
):
    from vllm_rlt.core import batch_builder as builder_module
    from vllm_rlt.core.batch_builder import LoopBatchBuilder
    from vllm_rlt.core.state import _SpeculativeBlock

    # 1. Mixed-depth CORE where no single depth fills the batch, but combined depths do:
    #    SAME_DEPTH_CORE_FULL screening and CROSS_DEPTH_CORE_FULL sorting/packing must not
    #    rescan rows with total_tokens().
    s = batch_scheduler_factory(tokens=8, slots=4)
    seed(s, "p0", CORE, 5, depth=0)
    seed(s, "d1", CORE, 3, depth=1)

    def unexpected_total_tokens(*args, **kwargs):
        pytest.fail("CORE group screening and sorting should reuse precomputed token counts")

    monkeypatch.setattr(builder_module, "total_tokens", unexpected_total_tokens)
    plan = dispatch(s, Op.CROSS_DEPTH_CORE_FULL)
    assert plan.num_scheduled_tokens == {"p0": 5, "d1": 3}

    # 2. Under block speculation (speculative_tokens > 1), two groups at the same depth with
    #    different block_batch_key must retain exact per-group token counts instead of sharing
    #    the depth queue's combined token total.
    sb = batch_scheduler_factory(
        tokens=8,
        slots=4,
        speculate=True,
        additional_config={"rlt_speculative_tokens": 4},
    )
    a = seed(sb, "ordinary", CORE, 4, depth=1)
    b = seed(sb, "block", CORE, 4, depth=1)
    b_work = next(iter(b.spans.values()))
    b_work.speculative_block = _SpeculativeBlock(token_start=b_work.token_start, token_count=4)
    assert a.spans and b.spans

    builder = LoopBatchBuilder(sb, view(sb), sb._prefill_capacity())
    assert sorted(g.token_count for g in builder.core_groups) == [4, 4]
    # Depth 1 has 8 total tokens, but neither 4-token block-key group fills an 8-token batch.
    assert list(builder.candidates(Op.SAME_DEPTH_CORE_FULL)) == []


def test_fullness_and_cross_depth_predicates_short_circuit_and_skip_unchanged_revalidation(
    batch_scheduler_factory, monkeypatch
):
    from vllm_rlt.core import batch_builder as builder_module
    from vllm_rlt.core.batch_builder import LoopBatchBuilder, has_multiple_depths

    # 1. Slot-full batches short-circuit is_batch_full() without calling total_tokens().
    s = batch_scheduler_factory(tokens=64, slots=2)
    seed(s, "d0", CORE, 1, depth=0, decode=True)
    seed(s, "d1", CORE, 1, depth=1, decode=True)
    q = view(s)
    builder = LoopBatchBuilder(s, q, s._prefill_capacity())

    def unexpected_total_tokens(*args, **kwargs):
        pytest.fail("slot-full is_batch_full() should not scan row token counts")

    monkeypatch.setattr(builder_module, "total_tokens", unexpected_total_tokens)
    assert builder.is_batch_full(q.ready_core_work) is True

    # 2. has_multiple_depths() short-circuits on the first differing depth without reading tail.
    class _PrefixOnlySequence:
        def __init__(self, items):
            self._items = items

        def __len__(self):
            return 10

        def __iter__(self):
            yield from self._items
            raise AssertionError("has_multiple_depths() should stop at the first diff")

    assert has_multiple_depths(_PrefixOnlySequence(q.ready_core_work)) is True

    # 3. Unchanged reserved cross-depth candidate does not trigger post-KV is_candidate_valid().
    def unexpected_revalidate(*args, **kwargs):
        pytest.fail("unchanged reserved candidates should not invoke is_candidate_valid()")

    monkeypatch.setattr(LoopBatchBuilder, "is_candidate_valid", unexpected_revalidate)
    plan = dispatch(s, Op.CROSS_DEPTH_CORE_FULL)
    assert plan.num_scheduled_tokens == {"d0": 1, "d1": 1}

    # 4. Single-depth full groups are never yielded as CROSS_DEPTH_CORE_FULL candidates.
    s_same = batch_scheduler_factory(tokens=8, slots=2)
    seed(s_same, "a0", CORE, 4, depth=0)
    seed(s_same, "a1", CORE, 4, depth=0)
    seed(s_same, "b1", CORE, 1, depth=1, decode=True)
    b_same = LoopBatchBuilder(s_same, view(s_same), s_same._prefill_capacity())
    for candidate in b_same.candidates(Op.CROSS_DEPTH_CORE_FULL):
        assert has_multiple_depths(candidate.batch_work)


def test_post_reservation_revalidation_still_rolls_back_shortened_prefix_hit(
    batch_scheduler_factory, monkeypatch
):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    from vllm_rlt.core.batch_builder import LoopBatchBuilder

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    s = batch_scheduler_factory(ouro=True, prefix=True, tokens=8, slots=4, block_size=4)
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]
    s.add_request(request("warm", prompt=prompt, max_tokens=1, block_hasher=hasher))
    for _ in range(4):
        complete(s, s.schedule())

    revalidations: list[Op] = []
    orig_valid = LoopBatchBuilder.is_candidate_valid

    def trace_valid(self, op, candidate, work):
        revalidations.append(op)
        return orig_valid(self, op, candidate, work)

    monkeypatch.setattr(LoopBatchBuilder, "is_candidate_valid", trace_valid)
    s.add_request(
        request("hit", prompt=prompt[:4] + [9, 10, 11, 12], max_tokens=1, block_hasher=hasher)
    )
    plan = dispatch(s, Op.CORE_BEST_EFFORT)
    assert plan.num_scheduled_tokens == {"hit": 4}
    assert revalidations == [Op.SAME_DEPTH_CORE_FULL]

    # Exact-size new entries filling SAME_DEPTH_CORE_FULL without prefix hit skip revalidation.
    s_clean = batch_scheduler_factory(ouro=True, tokens=8, slots=4)
    for i in range(4):
        s_clean.add_request(request(f"n{i}", prompt=[1, 2], max_tokens=1))
    revalidations.clear()
    plan_clean = dispatch(s_clean, Op.SAME_DEPTH_CORE_FULL)
    assert sum(plan_clean.num_scheduled_tokens.values()) == 8
    assert revalidations == []


def test_block_groups_and_merge_refill_reuse_computed_summaries(
    batch_scheduler_factory, monkeypatch
):
    from vllm_rlt.core import batch_builder as builder_module
    from vllm_rlt.core.batch_builder import LoopBatchBuilder
    from vllm_rlt.core.state import _SpeculativeBlock

    # A1: Non-None block-key groups skip cross-depth expansion and redundant block_batch_key().
    sb = batch_scheduler_factory(
        tokens=16,
        slots=8,
        speculate=True,
        additional_config={"rlt_speculative_tokens": 4},
    )
    for idx, loops in enumerate((2, 2, 3, 3)):
        st = seed(sb, f"blk{idx}", CORE, 4, depth=1, loops=loops)
        work = next(iter(st.spans.values()))
        work.prefill = False
        work.depth_limit = loops
        work.speculative_block = _SpeculativeBlock(token_start=work.token_start, token_count=4)
    key_calls = 0
    orig_block_key = builder_module.block_batch_key

    def trace_block_key(item):
        nonlocal key_calls
        key_calls += 1
        return orig_block_key(item)

    monkeypatch.setattr(builder_module, "block_batch_key", trace_block_key)
    b_blk = LoopBatchBuilder(sb, view(sb), sb._prefill_capacity())
    assert len(b_blk.best_core_pack) == 2
    assert key_calls == 4

    # A2: CODA_FOR_PRELUDE_MERGE computes _continues_to_prelude and combined limits once.
    sc = batch_scheduler_factory(tokens=8, slots=4)
    seed(sc, "p", PRE, 3)
    seed(sc, "emit", CODA, 1, depth=2, decode=True, max_tokens=5)
    continues_calls = 0
    orig_continues = LoopBatchBuilder._continues_to_prelude

    def trace_continues(self, item):
        nonlocal continues_calls
        continues_calls += 1
        return orig_continues(self, item)

    limits_calls = 0
    orig_limits = LoopBatchBuilder.get_decode_reserved_batch_limits

    def trace_limits(self, work, required_work=None):
        nonlocal limits_calls
        limits_calls += 1
        return orig_limits(self, work, required_work)

    monkeypatch.setattr(LoopBatchBuilder, "_continues_to_prelude", trace_continues)
    monkeypatch.setattr(LoopBatchBuilder, "get_decode_reserved_batch_limits", trace_limits)
    bc = LoopBatchBuilder(sc, view(sc), sc._prefill_capacity())
    assert list(bc.candidates(Op.CODA_FOR_PRELUDE_MERGE))
    assert continues_calls == 1
    # 1 for _prelude_pack_batch, 1 for prelude_extensions, 1 for combined validation (not 2).
    assert limits_calls == 3

    # A3: Failed PRELUDE_FOR_CORE_REFILL does not re-predict successors for the same queue.
    sr = batch_scheduler_factory(tokens=8, slots=4)
    seed(sr, "core0", CORE, 7, depth=0)
    seed(sr, "pre", PRE, 2)
    predict_calls = 0
    orig_predict = LoopBatchBuilder._predict_first_core_work

    def trace_predict(self, item):
        nonlocal predict_calls
        predict_calls += 1
        return orig_predict(self, item)

    monkeypatch.setattr(LoopBatchBuilder, "_predict_first_core_work", trace_predict)
    br = LoopBatchBuilder(sr, view(sr), sr._prefill_capacity())
    assert list(br.candidates(Op.PRELUDE_FOR_CORE_REFILL)) == []
    assert predict_calls == 1

    # A4: Failed CROSS_DEPTH_CORE_FULL caches its pack for CORE_BEST_EFFORT in the same builder.
    sx = batch_scheduler_factory(tokens=8, slots=4)
    seed(sx, "c0", CORE, 5, depth=0)
    seed(sx, "c1", CORE, 4, depth=1)
    pack_calls = 0
    orig_pack_batch = LoopBatchBuilder._pack_batch

    def trace_pack_batch(self, *args, **kwargs):
        nonlocal pack_calls
        pack_calls += 1
        return orig_pack_batch(self, *args, **kwargs)

    monkeypatch.setattr(LoopBatchBuilder, "_pack_batch", trace_pack_batch)
    plan_x = dispatch(sx, Op.CORE_BEST_EFFORT)
    assert plan_x.num_scheduled_tokens == {"c1": 4}
    assert pack_calls == 2
