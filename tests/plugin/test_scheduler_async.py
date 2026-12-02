import pytest

from tests.plugin._scheduler_helpers import CODA, CORE, PRE, complete, dispatch, request, seed
from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.core.scheduling_policy import ScheduleOp as Op


def test_async_cancel_waits_for_every_inflight_core_step(scheduler_factory):
    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(async_scheduling=True)
    scheduler.add_request(request("a"))
    prelude = scheduler.schedule()
    core = scheduler.schedule()
    assert prelude.op is LoopOp.PRELUDE and core.op is LoopOp.CORE
    scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    assert scheduler.has_request("a")
    assert not complete(scheduler, prelude)
    assert scheduler.has_request("a")
    assert not complete(scheduler, core)
    assert not scheduler.has_request("a")
    assert scheduler.schedule().finished_req_ids == {"a"}


def test_async_prior_result_does_not_enqueue_coda_twice(scheduler_factory):
    scheduler = scheduler_factory(async_scheduling=True)
    scheduler.add_request(request("a"))
    complete(scheduler, scheduler.schedule())
    complete(scheduler, scheduler.schedule())
    previous = scheduler.schedule()
    last = scheduler.schedule()
    assert last.spans[0].last_core
    complete(scheduler, previous)
    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA
    complete(scheduler, last)
    assert scheduler.schedule().op is None
    assert complete(scheduler, coda)[0].outputs[0].new_token_ids == [42]


@pytest.mark.parametrize("outcome", ["continue", "stop", "eos", "abort", "length"])
@pytest.mark.parametrize("path", ("data-parallel", "fused", "speculative"))
def test_async_decode_uses_coda_device_token_before_cpu_output(
    scheduler_factory,
    outcome,
    path,
):
    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(
        async_scheduling=True,
        speculate=path == "speculative",
        data_parallel_size=2 if path == "data-parallel" else 1,
        additional_config={"rlt_speculative_tokens": 8} if path == "speculative" else None,
    )
    fused = path == "fused"
    pool = scheduler._kv_cache_manager.block_pool
    initial_free = pool.get_num_free_blocks()
    requested = request(
        "a",
        loops=1,
        max_tokens=2 if outcome == "length" else 3,
        stop_token_ids=[43] if outcome == "stop" else None,
    )
    if outcome == "eos":
        requested.sampling_params.update_from_generation_config({}, eos_token_id=43)
    scheduler.add_request(requested)
    for _ in range(5):
        complete(scheduler, scheduler.schedule())
    assert list(requested.output_token_ids) == [42]
    if not fused:
        complete(scheduler, scheduler.schedule())  # Decode Prelude.
        complete(scheduler, scheduler.schedule())  # One request-level CORE.

    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA and coda.spans[0].token_start == 3
    assert coda.fused_token is fused
    assert requested.num_output_placeholders == 1
    lookahead = scheduler.schedule()
    if outcome == "length":
        assert lookahead.op is None
        assert complete(scheduler, coda)[0].outputs[0].new_token_ids == [42]
        assert not scheduler.has_request("a")
        assert not requested.num_output_placeholders and pool.get_num_free_blocks() == initial_free
        return

    assert lookahead.op is (LoopOp.CODA if fused else LoopOp.PRELUDE)
    assert lookahead.fused_token is fused
    assert lookahead.spans[0].token_start == 4 and lookahead.spans[0].input_token is None
    cached = lookahead.scheduled_cached_reqs
    assert cached.req_ids == ["a"] and cached.num_computed_tokens == [4]
    assert cached.num_output_tokens == [1] and cached.new_token_ids == []
    assert cached.new_block_ids == [([scheduler._kv_cache_manager.get_block_ids("a")[0][-1]],)]
    assert requested.num_computed_tokens == 3 and list(requested.output_token_ids) == [42]
    assert requested.num_output_placeholders == 1 + int(fused)
    assert scheduler.schedule().op is None
    allocated_free = pool.get_num_free_blocks()
    if outcome == "abort":
        scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    outputs = complete(scheduler, coda, token=43)
    assert scheduler.has_request("a") and pool.get_num_free_blocks() == allocated_free
    if outcome == "abort":
        assert not outputs
    else:
        out = outputs[0].outputs[0]
        assert out.new_token_ids == [43]
        if outcome in ("stop", "eos"):
            assert str(out.finish_reason) == "stop"
            assert out.stop_reason == (43 if outcome == "stop" else None)
        else:
            assert out.finish_reason is None
        assert requested.num_computed_tokens == 4 and requested.num_output_placeholders == int(
            fused
        )
    result = complete(scheduler, lookahead, token=44)

    if outcome == "continue":
        if fused:
            assert result[0].outputs[0].new_token_ids == [44] and not scheduler.has_request("a")
        else:
            assert not result
            core = scheduler.schedule()
            assert core.op is LoopOp.CORE and core.spans[0].last_core
            assert core.spans[0].token_start == 4
    else:
        assert (
            not result and not scheduler._request_states and not scheduler._submissions_by_output_id
        )
        assert list(requested.output_token_ids) == ([42] if outcome == "abort" else [42, 43])
        assert pool.get_num_free_blocks() == initial_free
        if fused:
            assert requested.num_output_placeholders == 0
        assert scheduler.schedule().finished_req_ids == {"a"}


@pytest.mark.parametrize("abort", [False, True], ids=["continue", "abort"])
def test_async_prefill_stages_next_chunk_without_committing_pending_kv(
    scheduler_factory, monkeypatch, abort
):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import RequestStatus

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    prompt = list(range(24))
    scheduler = scheduler_factory(
        async_scheduling=True,
        prefix=True,
        prefill_lookahead=True,
        shared_kv=True,
    )
    requested = request("a", prompt=prompt, block_hasher=hasher)
    probe = request("prefix_probe", prompt=prompt, block_hasher=hasher)
    scheduler.add_request(requested)

    for op in (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CORE, LoopOp.CORE):
        plan = scheduler.schedule()
        assert plan.op is op
        complete(scheduler, plan)
    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA and not coda.spans[0].sample

    def unexpected_preemption(*args):
        pytest.fail("a prefill lookahead must not preempt another request")

    with monkeypatch.context() as patch:
        patch.setattr(scheduler._kv_cache_manager, "allocate_slots", lambda *args, **kwargs: None)
        patch.setattr(scheduler, "_try_preempt_for_kv", unexpected_preemption)
        assert scheduler.schedule().op is None

    prelude = scheduler.schedule()
    assert prelude.op is LoopOp.PRELUDE
    assert [(s.token_start, s.token_count, s.sample) for s in prelude.spans] == [(16, 8, False)]
    assert prelude.scheduled_cached_reqs.num_computed_tokens == [16]
    assert prelude.scheduled_cached_reqs.new_block_ids[0][0]
    assert requested.num_computed_tokens == 0
    assert scheduler._kv_cache_manager.get_computed_blocks(probe)[1] == 0
    assert scheduler.schedule().op is None  # The next CORE waits for CODA's receipt.

    allocated = scheduler._kv_cache_manager.get_block_ids("a")
    if abort:
        scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    assert not complete(scheduler, coda)
    assert scheduler.has_request("a")  # The submitted Prelude still owns KV.
    if abort:
        assert scheduler._kv_cache_manager.get_block_ids("a") == allocated
        assert scheduler._kv_cache_manager.get_computed_blocks(probe)[1] == 0
        assert not complete(scheduler, prelude)
        assert not scheduler.has_request("a")
        assert not any(scheduler._kv_cache_manager.get_block_ids("a"))
        assert scheduler.schedule().finished_req_ids == {"a"}
        return

    assert requested.num_computed_tokens == 16
    assert scheduler._kv_cache_manager.get_computed_blocks(probe)[1] == 16
    assert not complete(scheduler, prelude)
    for depth in range(3):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE and plan.spans[0].depth == depth
        complete(scheduler, plan)
    final = scheduler.schedule()
    assert final.op is LoopOp.CODA and final.spans[0].sample
    assert scheduler.schedule().op is None  # The final prompt chunk needs the sampled token.
    assert complete(scheduler, final)[0].outputs[0].new_token_ids == [42]
    assert requested.num_computed_tokens == 24


@pytest.mark.parametrize("async_scheduling", (False, True))
def test_later_chunk_waits_for_previous_core_kv(scheduler_factory, async_scheduling):
    scheduler = scheduler_factory(async_scheduling, long_prefill_token_threshold=4)
    scheduler.add_request(request("a", prompt=[1] * 8))
    prelude = scheduler.schedule()
    complete(scheduler, prelude)
    first = scheduler.schedule()
    assert [(s.chunk_id, s.depth) for s in first.spans] == [(0, 0)]
    pending = scheduler.schedule()
    assert not any(s.chunk_id == 1 for s in pending.spans)
    complete(scheduler, first)
    if pending.spans:
        complete(scheduler, pending)
    assert any(s.chunk_id == 1 for s in scheduler.schedule().spans)


@pytest.mark.parametrize("async_scheduling", (False, True), ids=("sync", "async"))
def test_fused_token_yields_to_another_inflight_request(batch_scheduler_factory, async_scheduling):
    s = batch_scheduler_factory(async_scheduling=async_scheduling)
    seed(s, "finishing", CODA, decode=True, max_tokens=2)
    pending = s.schedule()
    seed(s, "ready", PRE, decode=True)
    plan = dispatch(s, Op.PRELUDE_SUBMIT)
    assert pending.op is CODA and plan.op is PRE and not plan.fused_token
    assert plan.num_scheduled_tokens == {"ready": 1}


@pytest.mark.parametrize("core_pending", (False, True))
def test_fused_token_lookahead_requires_only_coda_in_flight(batch_scheduler_factory, core_pending):
    s = batch_scheduler_factory(async_scheduling=True)
    state = seed(s, "decode", CORE, depth=2, decode=True, max_tokens=4)
    core, coda = s.schedule(), s.schedule()
    assert core.op is CORE and coda.op is CODA and state.num_in_flight_spans == 2
    if not core_pending:
        complete(s, core)
    lookahead = s.schedule()
    assert lookahead.op is (PRE if core_pending else CODA)
    assert lookahead.fused_token is not core_pending
    assert state.spans[lookahead.spans[0].token_start].awaiting_coda_at == coda.spans[0].token_start
