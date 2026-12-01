"""Operation-driven scheduler regressions with real KV reservations."""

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


def test_c16_partial_refill_rollback_preserves_live_kv_and_falls_back(
    batch_scheduler_factory, monkeypatch
):
    s = batch_scheduler_factory(tokens=16, long_prefill_token_threshold=4)
    # The second chunk cannot enter CORE[0] before the first chunk completes CORE[0].
    state = seed(s, "live", CORE, 4, prompt=[1] * 8)
    blocked = seed(s, "witness", PRE, 4)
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
    assert attempts == ["live", "witness"]
    assert plan.num_scheduled_tokens == {"live": 4}
    assert list(state.spans.values()) == [original] and state.next_chunk_id == 1
    assert s._kv_cache_manager.get_block_ids("live") == initial_blocks
    assert not blocked.spans and blocked.next_chunk_id == 0
    assert s._kv_cache_manager.block_pool.get_num_free_blocks() == initial_free


def test_c16_slot_full_loses_admission_then_falls_back_without_double_charge(
    batch_scheduler_factory, monkeypatch
):
    s = batch_scheduler_factory(ouro=True, slots=2)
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
    assert calls == ["good", "blocked", "good"]
    assert step.num_scheduled_tokens == {"good": 3} and step.spans[0].chunk_id == 0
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


def test_c16_real_exhaustion_allows_running_decode_to_preempt(batch_scheduler_factory):
    from vllm.v1.request import RequestStatus

    s = batch_scheduler_factory(tokens=8, slots=2)
    pool = s._kv_cache_manager.block_pool
    initial_free = pool.get_num_free_blocks()
    for name in ("a", "b"):
        seed(s, name, CODA, 4, depth=2, max_tokens=4)
    complete(s, dispatch(s, Op.CODA_SUBMIT))
    # Both requests are at a page boundary. Pin the rest of the real page
    # pool, so neither can issue another token until a request releases KV.
    held = pool.get_new_blocks(pool.get_num_free_blocks())
    try:
        step = dispatch(s, Op.PRELUDE_SUBMIT)
        assert step.num_scheduled_tokens == {"a": 1} and step.finished_req_ids == {"b"}
        victim = s._request_states["b"]
        assert victim.request.status == RequestStatus.PREEMPTED
        assert victim.request.num_preemptions == 1 and not victim.spans
        assert not any(s._kv_cache_manager.get_block_ids("b"))
        complete(s, step)
        s.finish_requests(None, aborted())
    finally:
        pool.free_blocks(held)
    assert pool.get_num_free_blocks() == initial_free


def test_c16_prefix_hit_changes_full_batch_without_leaking_cache_refs(batch_scheduler_factory):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    s = batch_scheduler_factory(ouro=True, prefix=True, tokens=8)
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
            complete(s, step)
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
        complete(s, plan)
        s.finish_requests(None, aborted())
    finally:
        pool.free_blocks(held)
    assert pool.get_num_free_blocks() == free
