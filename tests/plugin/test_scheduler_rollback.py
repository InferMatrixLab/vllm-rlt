"""Operation-driven scheduler regressions with real KV reservations."""

from types import SimpleNamespace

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
)
from vllm_rlt.core.scheduling_policy import ScheduleOp as Op


@pytest.mark.parametrize("model", ["ouro", "inkling", "dory"])
@pytest.mark.parametrize("reserve_full_input", [False, True])
def test_full_input_admission_preserves_chunk_admission_by_layout(
    scheduler_factory, model, reserve_full_input
):
    text_config = (
        SimpleNamespace(model_type="dory", n_recurrent_loops=2, n_input_layers=0, n_output_layers=0)
        if model == "dory"
        else None
    )
    scheduler = scheduler_factory(
        ouro=model == "ouro",
        text_config=text_config,
        architecture="DoryForCausalLM" if model == "dory" else None,
        max_num_batched_tokens=4,
        block_size=4,
        num_kv_blocks=2,  # One usable page fits the first chunk only.
        reserve_full_input=reserve_full_input,
    )
    scheduler.add_request(request("long", prompt=list(range(8))))
    plan = scheduler.schedule()
    if model == "ouro" and reserve_full_input:
        assert not plan.spans and not plan.scheduled_new_reqs
    else:
        assert plan.num_scheduled_tokens == {"long": 4}
        assert [row.req_id for row in plan.scheduled_new_reqs] == ["long"]


@pytest.mark.parametrize("chunk", [2, 4], ids=["reuse-page", "grow-table"])
def test_c16_partial_refill_rollback_preserves_live_kv_and_falls_back(
    batch_scheduler_factory, monkeypatch, chunk
):
    s = batch_scheduler_factory(tokens=16, long_prefill_token_threshold=chunk)
    # The second chunk cannot enter CORE[0] before the first chunk completes CORE[0].
    state = seed(s, "live", CORE, chunk, prompt=[1] * (2 * chunk))
    blocked = seed(s, "witness", PRE, chunk)
    original = next(iter(state.spans.values()))
    initial_blocks = s._kv_cache_manager.get_block_ids("live")
    initial_free = s._kv_cache_manager.block_pool.get_num_free_blocks()
    allocate = s._kv_cache_manager.allocate_slots
    attempts = []

    def fail_witness(req, *args, **kwargs):
        attempts.append(req.request_id)
        if req.request_id != "witness":
            return allocate(req, *args, **kwargs)
        return None

    monkeypatch.setattr(s._kv_cache_manager, "allocate_slots", fail_witness)
    plan = dispatch(s, Op.CORE_BEST_EFFORT)
    assert attempts == (["witness"] if chunk == 2 else ["live", "witness"])
    assert plan.num_scheduled_tokens == {"live": chunk}
    assert list(state.spans.values()) == [original] and state.next_chunk_id == 1
    assert s._kv_cache_manager.get_block_ids("live") == initial_blocks
    assert not blocked.spans and blocked.next_chunk_id == 0
    assert s._kv_cache_manager.block_pool.get_num_free_blocks() == initial_free


def test_c16_slot_full_loses_admission_then_falls_back_without_double_charge(
    batch_scheduler_factory, monkeypatch
):
    from vllm.v1.engine import EngineCoreEventType

    s = batch_scheduler_factory(ouro=True, slots=2, collect_stats=True)
    for name in ("good", "blocked"):
        seed(s, name, PRE, 3)
    alloc = s._kv_cache_manager.allocate_slots
    calls = []

    def limit(req, *args, **kwargs):
        calls.append(req.request_id)
        return None if req.request_id == "blocked" else alloc(req, *args, **kwargs)

    monkeypatch.setattr(s._kv_cache_manager, "allocate_slots", limit)
    free = s._kv_cache_manager.block_pool.get_num_free_blocks()
    step = dispatch(s, Op.CORE_BEST_EFFORT)
    assert calls == ["good", "blocked", "good", "blocked"]
    assert step.num_scheduled_tokens == {"good": 3} and step.spans[0].chunk_id == 0
    assert [row.req_id for row in step.scheduled_new_reqs] == ["good"]
    assert not step.scheduled_cached_reqs.req_ids
    assert [event.type for event in s._request_states["good"].request.events] == [
        EngineCoreEventType.QUEUED,
        EngineCoreEventType.SCHEDULED,
    ]
    assert [event.type for event in s._request_states["blocked"].request.events] == [
        EngineCoreEventType.QUEUED,
    ]
    assert s._kv_cache_manager.block_pool.get_num_free_blocks() == free - 1
    s.finish_requests(None, aborted())
    complete(s, step)
    assert s._kv_cache_manager.block_pool.get_num_free_blocks() == free


def test_c16_all_kv_blocked_or_alternate_same_stage_entry(batch_scheduler_factory, monkeypatch):
    s = batch_scheduler_factory(tokens=8)
    s.max_num_active_seqs = 1
    seed(s, "large", PRE, 8)
    seed(s, "small", PRE, 3)
    alloc = s._kv_cache_manager.allocate_slots
    with monkeypatch.context() as patch:
        patch.setattr(s._kv_cache_manager, "allocate_slots", lambda *a, **kw: None)
        for _ in range(2):
            assert not dispatch(s, None).spans and s._num_dispatches == 0
    monkeypatch.setattr(
        s._kv_cache_manager,
        "allocate_slots",
        lambda req, *a, **kw: alloc(req, *a, **kw) if req.request_id == "small" else None,
    )
    assert dispatch(s, Op.PRELUDE_SUBMIT).num_scheduled_tokens == {"small": 3}
    assert s._request_states["large"].ready_since_dispatch == 0


@pytest.mark.parametrize(("budget", "victim_prompt"), [(None, 3), (2, 3), (2, 4)])
def test_ouro_fcfs_core_reclaims_kv_before_admitting_a_waiter(
    batch_scheduler_factory, budget, victim_prompt
):
    from vllm.v1.request import RequestStatus

    s = batch_scheduler_factory(ouro=True, tokens=8, slots=3)
    older = seed(s, "older", PRE, 4, loops=budget)
    victim = seed(s, "victim", PRE, victim_prompt, loops=4)
    for _ in range(4):
        complete(s, s.schedule())
    assert older.request.num_output_tokens == victim.request.num_output_tokens == 1

    late = seed(s, "late", PRE, 2)
    pool = s._kv_cache_manager.block_pool
    held = pool.get_new_blocks(pool.get_num_free_blocks())
    try:
        plan = dispatch(s, Op.CORE_BEST_EFFORT)
        assert plan.num_scheduled_tokens == {"older": 1}
        assert plan.finished_req_ids == {"victim"}
        assert victim.request.status == RequestStatus.PREEMPTED
        assert victim.request.num_preemptions == 1
        assert late.request.status == RequestStatus.WAITING
        complete(s, plan)
        s.finish_requests(None, aborted())
    finally:
        pool.free_blocks(held)


@pytest.mark.parametrize(
    ("asynchronous", "abort_first"),
    [(False, False), (True, False), (True, True)],
    ids=["sync", "async", "async-draining-abort"],
)
def test_ouro_fcfs_head_of_line_waiter_is_not_starved_by_later_small_waiters(
    scheduler_factory, asynchronous, abort_first
):
    from collections import deque

    scheduler = scheduler_factory(
        ouro=True,
        async_scheduling=asynchronous,
        max_num_seqs=3,
        max_num_batched_tokens=16,
        block_size=16,
        num_kv_blocks=3,
        max_model_len=32,
    )
    first = request("s0", prompt=[7], max_tokens=1)
    first.arrival_time = 0.0
    scheduler.add_request(first)

    pending = deque()
    admitted_order = []
    for step in range(48):
        if step == 1:
            long_req = request("long", prompt=[8] * 32, max_tokens=1)
            long_req.arrival_time = 1.0
            scheduler.add_request(long_req)
            for index in range(6):
                short = request(f"short-{index}", prompt=[20 + index], max_tokens=1)
                short.arrival_time = 2.0 + index
                scheduler.add_request(short)
        if not scheduler.has_requests() and not pending:
            break
        plan = scheduler.schedule()
        admitted_order.extend(row.req_id for row in plan.scheduled_new_reqs)
        if plan.spans:
            pending.append(plan)
            if abort_first and any(s.request_id == "s0" and s.depth == 1 for s in plan.spans):
                # s0 is finished but still holds KV pages until its in-flight receipts drain.
                scheduler.finish_requests("s0", aborted())
        if pending and (not asynchronous or len(pending) >= 2 or not plan.spans):
            complete(scheduler, pending.popleft())
    assert admitted_order[:2] == ["s0", "long"]


@pytest.mark.parametrize("rows", [3, 4], ids=["reuse-page", "preempt-for-page"])
def test_c16_real_exhaustion_allows_running_decode_to_preempt(batch_scheduler_factory, rows):
    from vllm.v1.engine import EngineCoreEventType
    from vllm.v1.request import RequestStatus

    s = batch_scheduler_factory(tokens=8, slots=2, collect_stats=True)
    pool = s._kv_cache_manager.block_pool
    initial_free = pool.get_num_free_blocks()
    for name in ("a", "b"):
        seed(s, name, CODA, rows, depth=2, max_tokens=4)
    complete(s, dispatch(s, Op.CODA_SUBMIT))
    # With the rest of the real pool pinned, only a decode crossing the page
    # boundary needs a victim.
    held = pool.get_new_blocks(pool.get_num_free_blocks())
    try:
        step = dispatch(s, Op.PRELUDE_SUBMIT)
        victim = s._request_states["b"]
        if rows == 4:
            assert step.num_scheduled_tokens == {"a": 1} and step.finished_req_ids == {"b"}
            assert victim.request.status == RequestStatus.PREEMPTED
            assert victim.request.num_preemptions == 1 and not victim.spans
            assert victim.request.events[-1].type is EngineCoreEventType.PREEMPTED
            assert not any(s._kv_cache_manager.get_block_ids("b"))
        else:
            assert step.num_scheduled_tokens == {"a": 1, "b": 1} and not step.finished_req_ids
            assert victim.request.status == RequestStatus.RUNNING
            assert victim.request.num_preemptions == 0
        assert complete(s, step)[0].scheduler_stats.num_preempted_reqs == (rows == 4)
        assert s.make_stats().num_preempted_reqs == 0
        s.finish_requests(None, aborted())
    finally:
        pool.free_blocks(held)
    assert pool.get_num_free_blocks() == initial_free


def test_c16_prefix_hit_changes_full_batch_without_leaking_cache_refs(batch_scheduler_factory):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.engine import EngineCoreEventType

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    s = batch_scheduler_factory(ouro=True, prefix=True, tokens=8, collect_stats=True)
    free = s._kv_cache_manager.block_pool.get_num_free_blocks()
    for name in ("warm", "repeat"):
        req = request(name, prompt=list(range(8)), max_tokens=1, block_hasher=hasher)
        s.add_request(req)
        for depth in range(4):
            step = dispatch(s, Op.SAME_DEPTH_CORE_FULL if name == "warm" else Op.CORE_BEST_EFFORT)
            (span,) = step.spans
            assert (span.token_start, span.token_count, span.depth, span.chunk_id) == (
                (0, 8, depth, 0) if name == "warm" else (4, 4, depth, 0)
            )
            results = complete(s, step)
        (out,) = results[0].outputs
        assert [event.type for event in out.events] == [
            EngineCoreEventType.QUEUED,
            EngineCoreEventType.SCHEDULED,
        ]
        assert out.events[0].timestamp <= out.events[1].timestamp
        assert not s.has_request(name)
        assert s._kv_cache_manager.block_pool.get_num_free_blocks() == free


def test_c16_one_available_page_can_advance_a_larger_entry(batch_scheduler_factory):
    s = batch_scheduler_factory(tokens=8)
    seed(s, "prompt", PRE, 8)
    pool = s._kv_cache_manager.block_pool
    free = pool.get_num_free_blocks()
    held = pool.get_new_blocks(free - 1)
    try:
        plan = dispatch(s, Op.PRELUDE_SUBMIT)
        assert plan.num_scheduled_tokens == {"prompt": 1}
        assert [row.req_id for row in plan.scheduled_new_reqs] == ["prompt"]
        complete(s, plan)
        s.finish_requests(None, aborted())
    finally:
        pool.free_blocks(held)
    assert pool.get_num_free_blocks() == free


@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("sliding_window", [None, 6], ids=["full", "hybrid"])
def test_slot_reuse_matches_upstream_with_prefix_hits_and_window_eviction(
    scheduler_factory, monkeypatch, prefix, sliding_window
):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256) if prefix else None
    reference = scheduler_factory(prefix=prefix, sliding_window=sliding_window)
    candidate = scheduler_factory(prefix=prefix, sliding_window=sliding_window)
    monkeypatch.setattr(reference._kv_cache_manager, "can_reuse_slots", lambda *_: False)
    allocate = candidate._kv_cache_manager.allocate_slots
    allocations = []

    def record_allocation(req, count, **kwargs):
        blocks = allocate(req, count, **kwargs)
        allocations.append((req.num_computed_tokens, kwargs["num_new_computed_tokens"], blocks))
        return blocks

    monkeypatch.setattr(candidate._kv_cache_manager, "allocate_slots", record_allocation)

    def kv_state(kv):
        pool = kv.block_pool
        return (
            kv.get_block_ids("a"),
            tuple((b.ref_cnt, b.block_hash, b.block_hash_num_tokens) for b in pool.blocks),
            [b.block_id for b in pool.free_block_queue.get_all_free_blocks()],
            [manager.num_cached_block.copy() for manager in kv.coordinator.single_type_managers],
        )

    for repeat in (False, True):
        for scheduler in (reference, candidate):
            scheduler.add_request(
                request("a", prompt=list(range(5)), block_hasher=hasher, max_tokens=9)
            )
        allocations.clear()
        while reference.has_request("a"):
            baseline = reference.schedule()
            plan = candidate.schedule()
            assert plan == baseline
            assert candidate.last_selected_op == reference.last_selected_op
            assert kv_state(candidate._kv_cache_manager) == kv_state(reference._kv_cache_manager)
            expected = complete(reference, baseline)
            actual = complete(candidate, plan)
            assert [o.outputs for o in actual.values()] == [o.outputs for o in expected.values()]
            assert kv_state(candidate._kv_cache_manager) == kv_state(reference._kv_cache_manager)
        assert not candidate.has_request("a")
        expected_hits = 4 if prefix and repeat else 0
        expected_allocations = [(0, expected_hits, True), (8, 0, True)]
        if sliding_window is not None:
            # The first window eviction falls inside an already allocated page.
            expected_allocations.append((9, 0, False))
        expected_allocations.append((12, 0, True))
        assert [
            (start, hit, blocks is not candidate._kv_cache_manager.empty_kv_cache_blocks)
            for start, hit, blocks in allocations
        ] == expected_allocations
