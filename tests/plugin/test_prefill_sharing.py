"""Actual FCFS scheduling with real allocator and synthetic receipts."""

import pytest
from vllm.v1.request import RequestStatus

from tests.plugin._scheduler_helpers import PRE, aborted, complete, seed, view
from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
from vllm_rlt.core.batch_builder import LoopBatchBuilder


def make(factory, *, tp=2, blocks=128, slots=8, window=None, mode="shared_prefill"):
    config, kv = factory(
        async_scheduling=True,
        sliding_window=window,
        max_num_seqs=slots,
        max_num_batched_tokens=8,
        max_model_len=128,
        block_size=4,
        num_kv_blocks=blocks,
        additional_config={"rlt_inkling_scheduling": mode} if mode is not None else {},
    )
    config.parallel_config.tensor_parallel_size = tp
    config.max_concurrent_batches = 2
    config.max_in_flight_tokens = 16
    return LoopAsyncScheduler(config, kv, None, 4, None)


@pytest.mark.parametrize("mode", [None, "legacy", "lookahead", "running_first", "shared_prefill"])
def test_queue_order_does_not_enable_ouro_core_policy(scheduler_config_factory, mode):
    s = make(scheduler_config_factory, mode=mode)
    waiting = seed(s, "waiting", PRE, 8)
    seed(s, "running", PRE, 16).request.status = RequestStatus.RUNNING
    running_first = mode in (None, "running_first", "shared_prefill")
    assert not s._core_fcfs and not s._reserve_full_input
    assert s._first_decode_lookahead == (mode != "legacy")
    waiting.ready_since_dispatch = 0
    s._num_dispatches = 16
    assert (not view(s).aging_candidates(promote_waiter=False)) == running_first
    plan = s.schedule()
    assert plan.num_scheduled_tokens == {("running" if running_first else "waiting"): 8}


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "length,waiters,expected",
    [
        (9, [2, 1, 1], {"long": 5, "w0": 2, "w1": 1}),
        (9, [1, 4, 1], {"long": 7, "w0": 1}),
        (9, [9, 1], {"long": 8}),
        (16, [1, 1], {"long": 8}),
        (12, [1, 1], {"long": 6, "w0": 1, "w1": 1}),
        (13, [1, 1], {"long": 7, "w0": 1}),
        (5, [2, 1], {"long": 5, "w0": 2, "w1": 1}),
    ],
)
def test_contiguous_prefix(scheduler_config_factory, tp, length, waiters, expected):
    s = make(scheduler_config_factory, tp=tp)
    seed(s, "long", PRE, length).request.status = RequestStatus.RUNNING
    for i, rows in enumerate(waiters):
        seed(s, f"w{i}", PRE, rows)
    plan = s.schedule()
    assert plan.num_scheduled_tokens == expected
    assert [row.req_id for row in plan.scheduled_new_reqs] == list(expected)[1:]


def test_throttle_and_running_first_do_not_share(scheduler_config_factory):
    for mode, throttle in [("running_first", False), ("shared_prefill", True)]:
        s = make(scheduler_config_factory, mode=mode)
        seed(s, "long", PRE, 9).request.status = RequestStatus.RUNNING
        seed(s, "w", PRE, 1)
        assert s.schedule(throttle_prefills=throttle).num_scheduled_tokens == {"long": 8}


def test_sn_prefix_preserves_decode_and_every_running_owner(scheduler_config_factory):
    s = make(scheduler_config_factory)
    for name, rows in (("first", 4), ("last", 8)):
        seed(s, name, PRE, rows).request.status = RequestStatus.RUNNING
    seed(s, "decode", PRE, decode=True)
    seed(s, "w0", PRE, 2, max_tokens=1)
    seed(s, "w1", PRE, 1, max_tokens=1)
    assert s.schedule().num_scheduled_tokens == {"first": 4, "last": 1, "decode": 1, "w0": 2}


@pytest.mark.parametrize(
    "size,expected", [(1, {"long": 7, "a": 1}), (2, {"long": 4, "a": 2, "b": 2})]
)
def test_sn_prefix_prices_whole_hybrid_pages(scheduler_config_factory, size, expected):
    # Three usable page pairs. A 6-token slice still costs two pairs, a 4-token one costs one.
    s = make(scheduler_config_factory, blocks=7, window=16)
    seed(s, "long", PRE, 9).request.status = RequestStatus.RUNNING
    for name in ("a", "b"):
        seed(s, name, PRE, size)
    kv = s._kv_cache_manager
    for _ in range(2):
        pack = LoopBatchBuilder(s, view(s), s._prefill_capacity()).prelude_pack
        assert {w.request_id: w.token_count for w in pack} == expected
        assert kv.block_pool.get_num_free_blocks() == 6
        assert not any(m.req_to_blocks for m in kv.coordinator.single_type_managers)
    assert s.schedule().num_scheduled_tokens == expected
    assert kv.block_pool.get_num_free_blocks() == 0


@pytest.mark.parametrize("fail_at", ["long", "a", "b"])
def test_sn_prefix_rolls_back_before_ordinary_retry(scheduler_config_factory, monkeypatch, fail_at):
    s = make(scheduler_config_factory, window=16)
    active = seed(s, "long", PRE, 9)
    active.request.status = RequestStatus.RUNNING
    waiting = [seed(s, name, PRE, 1) for name in ("a", "b", "c")]
    kv = s._kv_cache_manager
    before = kv.block_pool.get_num_free_blocks()
    allocate = kv.allocate_slots
    attempts = []

    def refuse_once(req, *args, **kwargs):
        reject = req.request_id == fail_at and fail_at not in attempts
        attempts.append(req.request_id)
        return None if reject else allocate(req, *args, **kwargs)

    monkeypatch.setattr(kv, "allocate_slots", refuse_once)
    plan = s.schedule()
    assert attempts[-2:] == [fail_at, "long"] and "c" not in attempts
    assert plan.num_scheduled_tokens == {"long": 8} and not plan.scheduled_new_reqs
    assert s._num_active_prefill_spans == active.next_chunk_id == 1
    assert all(w.request.status == RequestStatus.WAITING and not w.spans for w in waiting)
    assert all(w.next_chunk_id == 0 and w.new_block_ids is None for w in waiting)
    assert kv.block_pool.get_num_free_blocks() == before - 4
    s.finish_requests(None, aborted())
    complete(s, plan)
    assert kv.block_pool.get_num_free_blocks() == before


@pytest.mark.parametrize("tp", [2, 4])
def test_sn_cancel_one_shared_prompt_then_reuse_slot(scheduler_config_factory, tp):
    s = make(
        scheduler_config_factory,
        tp=tp,
        window=8,
        slots=3,
    )
    pool = s._kv_cache_manager.block_pool
    free = pool.get_num_free_blocks()
    long = seed(s, "long", PRE, 17, max_tokens=1)
    first = s.schedule()
    assert first.num_scheduled_tokens == {"long": 8}
    complete(s, first)
    a = seed(s, "a", PRE, 2, max_tokens=1)
    b = seed(s, "b", PRE, 1, max_tokens=2)
    c = seed(s, "c", PRE, 1, max_tokens=1)
    for _ in range(10):
        shared = s.schedule()
        if shared.op is PRE:
            break
        complete(s, shared)
    assert shared.num_scheduled_tokens == {"long": 5, "a": 2, "b": 1}
    assert c.request.status == RequestStatus.WAITING
    s.finish_requests("a", aborted())
    assert s.has_request("a")
    complete(s, shared)
    assert not s.has_request("a") and not a.request.output_token_ids
    lengths = [8, 5]
    for _ in range(64):
        if not s.get_num_unfinished_requests():
            break
        step = s.schedule()
        if step.op is PRE and "long" in step.num_scheduled_tokens:
            lengths.append(step.num_scheduled_tokens["long"])
        complete(s, step)
    assert lengths == [8, 5, 4]
    assert [req.request.num_output_tokens for req in (long, b, c)] == [1, 2, 1]
    assert not s._request_states and not s._num_active_prefill_spans
    assert pool.get_num_free_blocks() == free
