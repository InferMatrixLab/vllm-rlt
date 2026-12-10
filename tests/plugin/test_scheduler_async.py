import pytest

from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.loop_types import LoopOp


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


@pytest.mark.parametrize("outcome", ["continue", "stop", "abort", "length"])
@pytest.mark.parametrize("speculate", (False, True))
def test_async_decode_uses_coda_device_token_before_cpu_output(
    scheduler_factory,
    outcome,
    speculate,
):
    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(
        async_scheduling=True,
        speculate=speculate,
        additional_config={"rlt_speculative_tokens": 8} if speculate else None,
    )
    requested = request(
        "a",
        loops=1,
        max_tokens=2 if outcome == "length" else 3,
        stop_token_ids=[43] if outcome == "stop" else None,
    )
    scheduler.add_request(requested)
    for _ in range(5):
        complete(scheduler, scheduler.schedule())
    assert list(requested.output_token_ids) == [42]
    complete(scheduler, scheduler.schedule())  # Decode Prelude.
    complete(scheduler, scheduler.schedule())  # One request-level CORE.

    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA and coda.spans[0].token_start == 3
    assert requested.num_output_placeholders == 1
    prelude = scheduler.schedule()
    if outcome == "length":
        assert prelude.op is None
        assert complete(scheduler, coda)[0].outputs[0].new_token_ids == [42]
        assert not scheduler.has_request("a")
        return

    assert prelude.op is LoopOp.PRELUDE
    assert prelude.spans[0].token_start == 4 and prelude.spans[0].input_token is None
    assert prelude.scheduled_cached_reqs.num_computed_tokens == [4]
    assert prelude.scheduled_cached_reqs.new_block_ids[0][0]
    assert prelude.scheduled_cached_reqs.new_token_ids == []
    assert requested.num_computed_tokens == 3 and list(requested.output_token_ids) == [42]
    assert scheduler.schedule().op is None  # CORE must wait for Coda confirmation.
    if outcome == "abort":
        scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    outputs = complete(scheduler, coda, token=43)
    assert scheduler.has_request("a")  # The submitted Prelude still owns its KV.
    if outcome == "abort":
        assert not outputs
    else:
        assert outputs[0].outputs[0].new_token_ids == [43]
        assert requested.num_computed_tokens == 4 and requested.num_output_placeholders == 0
    assert not complete(scheduler, prelude)

    if outcome == "continue":
        core = scheduler.schedule()
        assert core.op is LoopOp.CORE and core.spans[0].last_core
        assert core.spans[0].token_start == 4
    else:
        assert not scheduler.has_request("a")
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


@pytest.mark.parametrize("outcome", ["continue", "stop", "abort", "length"])
def test_async_core_only_decode_lookahead(scheduler_factory, outcome):
    from types import SimpleNamespace

    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(
        async_scheduling=True,
        text_config=SimpleNamespace(model_type="arloop", loop_count=3),
    )
    requested = request(
        "a",
        max_tokens=2 if outcome == "length" else 3,
        stop_token_ids=[43] if outcome == "stop" else None,
    )
    scheduler.add_request(requested)
    # Prefill takes 3 CORE passes (depths 0, 1, 2).
    for depth in range(3):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE and plan.spans[0].depth == depth
        complete(scheduler, plan)
    assert list(requested.output_token_ids) == [42]

    # Decode token 1: depths 0 and 1 complete synchronously; depth 2 stays in flight.
    for depth in range(2):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE and plan.spans[0].depth == depth
        complete(scheduler, plan)
    last = scheduler.schedule()
    assert last.op is LoopOp.CORE and last.spans[0].last_core and last.spans[0].sample
    assert requested.num_output_placeholders == 1

    # While depth 2 is in flight, next token's CORE depth 0 can be staged via lookahead.
    lookahead = scheduler.schedule()
    if outcome == "length":
        assert lookahead.op is None
        assert complete(scheduler, last)[0].outputs[0].new_token_ids == [42]
        assert not scheduler.has_request("a")
        return

    assert lookahead.op is LoopOp.CORE and lookahead.spans[0].depth == 0
    assert lookahead.spans[0].token_start == 4 and lookahead.spans[0].input_token is None
    # Depth 1 of lookahead must wait for the previous token's final CORE receipt.
    assert scheduler.schedule().op is None

    if outcome == "abort":
        scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    outputs = complete(scheduler, last, token=43)
    assert scheduler.has_request("a")
    if outcome == "abort":
        assert not outputs
    else:
        assert outputs[0].outputs[0].new_token_ids == [43]
        assert requested.num_computed_tokens == 4 and requested.num_output_placeholders == 0
    assert not complete(scheduler, lookahead)

    if outcome == "continue":
        nxt = scheduler.schedule()
        assert nxt.op is LoopOp.CORE and nxt.spans[0].depth == 1
        assert nxt.spans[0].token_start == 4
    else:
        assert not scheduler.has_request("a")
        assert scheduler.schedule().finished_req_ids == {"a"}


def test_async_core_only_lookahead_skips_single_loop_and_variable_depth(scheduler_factory):
    from types import SimpleNamespace

    # Single-loop CORE-only layout (loop_count=1) must not stage a second sampling CORE.
    single = scheduler_factory(
        async_scheduling=True,
        text_config=SimpleNamespace(model_type="arloop", loop_count=1),
    )
    req_single = request("s", max_tokens=3)
    single.add_request(req_single)
    complete(single, single.schedule())  # Prefill (depth=0, last_core=True)
    decode = single.schedule()
    assert decode.op is LoopOp.CORE and decode.spans[0].last_core and decode.spans[0].sample
    assert single.schedule().op is None

    # Variable-depth CORE-only layout (e.g. Ouro fixed-depth request) must not stage lookahead.
    var = scheduler_factory(async_scheduling=True, ouro=True)
    req_var = request("v", loops=1, max_tokens=3)
    var.add_request(req_var)
    for _ in range(4):
        complete(var, var.schedule())  # Prefill at full depth (4)
    decode_var = var.schedule()
    assert decode_var.op is LoopOp.CORE and decode_var.spans[0].last_core
    assert var.schedule().op is None
