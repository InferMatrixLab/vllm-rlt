from collections import deque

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
    prelude = scheduler.schedule()
    assert prelude.op is LoopOp.PRELUDE and prelude.spans[0].token_start == coda.spans[0].token_end
    assert scheduler.schedule().op is None
    assert complete(scheduler, coda)[0].outputs[0].new_token_ids == [42]
    assert not complete(scheduler, prelude)


@pytest.mark.parametrize("outcome", ["continue", "stop", "eos", "abort", "length"])
@pytest.mark.parametrize("speculate", (False, True))
@pytest.mark.parametrize("depth", [2, 3])
def test_async_decode_uses_coda_device_token_before_cpu_output(
    scheduler_factory,
    outcome,
    speculate,
    depth,
):
    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(
        async_scheduling=True,
        async_scheduling_depth=depth,
        speculate=speculate,
        additional_config={"rlt_speculative_tokens": 8} if speculate else None,
    )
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
    early = None
    if depth == 3 and not speculate:
        early = scheduler.schedule()
        assert early.op is LoopOp.CORE and early.spans[0].last_core
        assert early.spans[0].token_start == 4 and not early.spans[0].sample
    assert scheduler.schedule().op is None
    blocks = scheduler._kv_cache_manager.get_block_ids("a")
    if outcome == "abort":
        scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    outputs = complete(scheduler, coda, token=43)
    assert scheduler.has_request("a")  # The submitted Prelude still owns its KV.
    assert requested.num_output_placeholders == 0
    if outcome == "abort":
        assert not outputs
    else:
        assert outputs[0].outputs[0].new_token_ids == [43]
        assert requested.num_computed_tokens == 4
    if outcome != "continue":
        assert scheduler.schedule().op is None
    assert not complete(scheduler, prelude)
    if early is not None:
        assert scheduler._kv_cache_manager.get_block_ids("a") == blocks
        assert not complete(scheduler, early)

    if outcome == "continue":
        if early is not None:
            assert scheduler.schedule().op is LoopOp.CODA
            return
        core = scheduler.schedule()
        assert core.op is LoopOp.CORE and core.spans[0].last_core
        assert core.spans[0].token_start == 4
    else:
        assert not scheduler.has_request("a")
        assert scheduler.schedule().finished_req_ids == {"a"}


def _pending_decode_boundary(scheduler, loops=3):
    scheduler.add_request(request("a", loops=loops, prompt=[1] * 8, max_tokens=4))
    # Finish the prompt, then run Prelude and all Cores at position 8.
    for _ in range(scheduler.layout.num_loops + 2 + 1 + loops):
        complete(scheduler, scheduler.schedule())
    coda = scheduler.schedule()
    prelude = scheduler.schedule()
    assert coda.op is LoopOp.CODA and coda.spans[0].token_start == 8
    assert prelude.op is LoopOp.PRELUDE and prelude.spans[0].token_start == 9
    return coda, prelude


@pytest.mark.parametrize(
    "depth,loops,early", [(2, 3, 0), (3, 3, 1), (4, 3, 2), (5, 3, 3), (3, 1, 1)]
)
def test_early_decode_cores_preserve_commit_boundary(scheduler_factory, depth, loops, early):
    scheduler = scheduler_factory(async_scheduling=True, async_scheduling_depth=depth)
    coda, prelude = _pending_decode_boundary(scheduler, loops)
    state = scheduler._request_states["a"]
    req = state.request
    pending = [prelude]
    for i in range(early):
        core = scheduler.schedule()
        assert core.op is LoopOp.CORE and core.spans[0].depth == i
        assert core.spans[0].token_start == 9 and not core.spans[0].sample
        assert core.scheduled_cached_reqs.num_computed_tokens == [9]
        assert core.scheduled_cached_reqs.new_block_ids == [None]
        pending.append(core)
    assert scheduler.schedule().op is None
    assert state.spans[9].awaiting_commit_at == 8
    assert req.num_computed_tokens == 8 and list(req.output_token_ids) == [42]
    assert req.num_output_placeholders == 1
    assert complete(scheduler, coda, token=43)[0].outputs[0].new_token_ids == [43]
    assert state.spans[9].awaiting_commit_at is None
    for plan in pending:
        assert not complete(scheduler, plan)
    for i in range(early, loops):
        core = scheduler.schedule()
        assert core.op is LoopOp.CORE and core.spans[0].depth == i
        assert not complete(scheduler, core)
    final = scheduler.schedule()
    assert final.op is LoopOp.CODA and final.spans[0].token_start == 9
    complete(scheduler, final, token=44)
    assert list(req.output_token_ids) == [42, 43, 44]
    assert req.num_computed_tokens == 10 and req.num_output_placeholders == 0


def test_early_core_drains_one_stopped_row_while_another_continues(scheduler_factory):
    scheduler = scheduler_factory(async_scheduling=True, async_scheduling_depth=3)
    for name in ("stop", "live"):
        scheduler.add_request(request(name, stop_token_ids=[43] if name == "stop" else None))
    for _ in range(9):  # Prompt, then decode through Core[2].
        complete(scheduler, scheduler.schedule())
    coda, prelude, early = (scheduler.schedule() for _ in range(3))
    assert (coda.op, prelude.op, early.op) == (LoopOp.CODA, LoopOp.PRELUDE, LoopOp.CORE)
    assert {s.request_id for s in early.spans} == {"stop", "live"}
    complete(scheduler, coda, token=43)
    next_core = scheduler.schedule()
    assert [(s.request_id, s.depth) for s in next_core.spans] == [("live", 1)]
    complete(scheduler, prelude)
    assert scheduler.has_request("stop")
    complete(scheduler, early)
    assert not scheduler.has_request("stop")
    assert scheduler.schedule().finished_req_ids == {"stop"}


def test_recomputed_suffix_keeps_the_coda_barrier(scheduler_factory):
    scheduler = scheduler_factory(
        async_scheduling=True, async_scheduling_depth=3, long_prefill_token_threshold=2
    )
    req = request("a", prompt=[1, 2], loops=3, max_tokens=6)
    scheduler.add_request(req)
    for _ in range(15):  # Prompt followed by two complete decode positions.
        complete(scheduler, scheduler.schedule())
    assert req.num_output_tokens == 3
    scheduler._preempt_request(scheduler._request_states["a"])
    for _ in range(9):  # Replay the prompt and the three-token suffix up to its Coda.
        complete(scheduler, scheduler.schedule())
    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA and coda.spans[0].token_count == 3
    assert scheduler.schedule().op is LoopOp.PRELUDE
    assert scheduler.schedule().op is None
    complete(scheduler, coda)
    assert scheduler.schedule().op is LoopOp.CORE


def test_tp_decode_lookahead_is_independent_of_prefill_pipeline(scheduler_config_factory):
    from vllm_rlt.core.async_scheduler import LoopAsyncScheduler

    config, cache = scheduler_config_factory(async_scheduling=True, async_scheduling_depth=3)
    config.parallel_config.tensor_parallel_size = 2
    scheduler = LoopAsyncScheduler(config, cache, None, 4)
    coda, prelude = _pending_decode_boundary(scheduler)
    core = scheduler.schedule()
    assert core.op is LoopOp.CORE and core.spans[0].depth == 0
    assert scheduler.schedule().op is None
    complete(scheduler, coda)
    complete(scheduler, prelude)
    complete(scheduler, core)
    assert scheduler.schedule().spans[0].depth == 1


@pytest.mark.parametrize("slots, loops", [(1, 1), (4, 3)])
def test_decode_core_with_prelude_still_in_flight(scheduler_factory, slots, loops):
    from vllm_rlt.core.scheduling_policy import ScheduleOp

    scheduler = scheduler_factory(async_scheduling=True, max_num_seqs=slots)
    coda, prelude = _pending_decode_boundary(scheduler, loops)
    complete(scheduler, coda, token=43)
    core = scheduler.schedule()
    assert core.op is LoopOp.CORE and core.spans[0].depth == 0
    assert core.scheduled_cached_reqs.num_output_tokens == [2]
    assert core.scheduled_cached_reqs.num_computed_tokens == [9]
    assert scheduler._request_states["a"].num_in_flight_spans == 2
    assert scheduler.last_selected_op is (
        ScheduleOp.SAME_DEPTH_CORE_FULL if slots == 1 else ScheduleOp.CORE_BEST_EFFORT
    )
    complete(scheduler, prelude)
    complete(scheduler, core)
    assert scheduler.schedule().op is (LoopOp.CODA if loops == 1 else LoopOp.CORE)


@pytest.mark.parametrize("action", ["pause", "abort", "arrival"])
def test_decode_rechecks_state_after_coda(scheduler_factory, action):
    from vllm.v1.core.sched.interface import PauseState
    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(async_scheduling=True, policy="priority")
    coda, prelude = _pending_decode_boundary(scheduler)
    complete(scheduler, coda, token=43)
    if action == "pause":
        scheduler.set_pause_state(PauseState.PAUSED_ALL)
        assert scheduler.schedule().op is None
        scheduler.set_pause_state(PauseState.UNPAUSED)
        assert scheduler.schedule().op is LoopOp.CORE
    elif action == "abort":
        blocks = scheduler._kv_cache_manager.get_block_ids("a")
        scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
        assert scheduler.schedule().op is None
        assert scheduler._kv_cache_manager.get_block_ids("a") == blocks
        complete(scheduler, prelude)
        assert scheduler.schedule().finished_req_ids == {"a"}
    else:
        scheduler.add_request(request("b", priority=-1))
        plan = scheduler.schedule()
        assert plan.op is LoopOp.PRELUDE and plan.spans[0].request_id == "b"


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
        async_scheduling_depth=3,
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
    assert not prelude.spans[0].explicit_position
    assert prelude.scheduled_cached_reqs.num_computed_tokens == [16]
    assert prelude.scheduled_cached_reqs.new_block_ids[0][0]
    assert requested.num_computed_tokens == 0
    assert scheduler._kv_cache_manager.get_computed_blocks(probe)[1] == 0
    early = scheduler.schedule()
    assert early.op is LoopOp.CORE and early.spans[0].depth == 0
    assert not early.spans[0].explicit_position
    assert early.scheduled_cached_reqs.num_computed_tokens == [16]
    assert early.scheduled_cached_reqs.new_block_ids == [None]
    assert scheduler.schedule().op is None
    assert scheduler._kv_cache_manager.get_computed_blocks(probe)[1] == 0

    allocated = scheduler._kv_cache_manager.get_block_ids("a")
    if abort:
        scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    assert not complete(scheduler, coda)
    assert scheduler.has_request("a")
    if abort:
        assert scheduler._kv_cache_manager.get_block_ids("a") == allocated
        assert scheduler._kv_cache_manager.get_computed_blocks(probe)[1] == 0
        assert not complete(scheduler, prelude)
        assert scheduler._kv_cache_manager.get_block_ids("a") == allocated
        assert not complete(scheduler, early)
        assert not scheduler.has_request("a")
        assert not any(scheduler._kv_cache_manager.get_block_ids("a"))
        assert scheduler.schedule().finished_req_ids == {"a"}
        return

    assert requested.num_computed_tokens == 16
    assert scheduler._kv_cache_manager.get_computed_blocks(probe)[1] == 16
    assert not complete(scheduler, prelude)
    assert not complete(scheduler, early)
    for depth in (1, 2):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE and plan.spans[0].depth == depth
        complete(scheduler, plan)
    final = scheduler.schedule()
    assert final.op is LoopOp.CODA and final.spans[0].sample
    decode = scheduler.schedule()
    assert decode.op is LoopOp.PRELUDE and not decode.spans[0].prefill
    assert decode.spans[0].input_token is None
    assert decode.scheduled_cached_reqs.num_computed_tokens == [24]
    assert requested.num_computed_tokens == 16 and requested.num_output_tokens == 0
    assert complete(scheduler, final)[0].outputs[0].new_token_ids == [42]
    assert requested.num_computed_tokens == 24
    assert not complete(scheduler, decode)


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


def _ouro_terminal_pass(scheduler, first=None, *, depth_limit=4):
    for depth in range(depth_limit):
        plan = first if depth == 0 and first is not None else scheduler.schedule()
        (span,) = plan.spans
        assert span.depth == depth and span.last_core == (depth + 1 == depth_limit)
        if not span.last_core:
            assert not complete(scheduler, plan)
    return plan


@pytest.mark.parametrize(
    ("outcome", "loops"),
    [
        ("continue", 1),
        ("continue", 2),
        ("continue", 3),
        ("continue", 4),
        ("stop", 1),
        ("stop", 4),
        ("abort", 4),
        ("token-limit", 4),
        ("model-limit", 4),
    ],
    ids=[
        "continue-1",
        "continue-2",
        "continue-3",
        "continue-4",
        "stop-1",
        "stop-4",
        "abort",
        "token-limit",
        "model-limit",
    ],
)
def test_ouro_async_pipelines_after_terminal_core(scheduler_factory, outcome, loops):
    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(
        async_scheduling=True,
        ouro=True,
        max_num_seqs=1,
        max_model_len=5 if outcome == "model-limit" else 64,
    )
    requested = request(
        "ouro",
        loops=loops,
        prompt=[1, 2, 3, 4],
        max_tokens=1 if outcome == "token-limit" else 3,
        stop_token_ids=[42] if outcome == "stop" else None,
    )
    pool = scheduler._kv_cache_manager.block_pool
    free = pool.get_num_free_blocks()
    scheduler.add_request(requested)
    parent = _ouro_terminal_pass(scheduler)
    assert parent.spans[0].prefill and parent.spans[0].sample

    successor = scheduler.schedule()
    if outcome in {"token-limit", "model-limit"}:
        assert not successor.spans
        assert complete(scheduler, parent)[0].outputs[0].new_token_ids == [42]
    else:
        (entry,) = successor.spans
        assert (entry.depth, entry.token_start, entry.prefill, entry.sample) == (
            0,
            4,
            False,
            loops == 1,
        )
        assert entry.input_token is None
        assert successor.scheduled_cached_reqs.num_computed_tokens == [4]
        assert successor.scheduled_cached_reqs.new_block_ids[0][0]
        assert requested.num_computed_tokens == 0
        assert requested.num_output_placeholders == (2 if loops == 1 else 1)
        assert not scheduler.schedule().spans
        if outcome == "abort":
            scheduler.finish_requests("ouro", RequestStatus.FINISHED_ABORTED)
        accepted = complete(scheduler, parent)
        assert scheduler.has_request("ouro") and pool.get_num_free_blocks() < free

        if outcome == "continue":
            assert accepted[0].outputs[0].new_token_ids == [42]
            assert requested.num_computed_tokens == 4
            assert requested.num_output_placeholders == (1 if loops == 1 else 0)
            terminal = _ouro_terminal_pass(scheduler, successor, depth_limit=loops)
            third_entry = scheduler.schedule()
            assert (third_entry.spans[0].token_start, third_entry.spans[0].depth) == (5, 0)
            assert complete(scheduler, terminal, token=43)[0].outputs[0].new_token_ids == [43]
            third_terminal = _ouro_terminal_pass(scheduler, third_entry, depth_limit=loops)
            assert not scheduler.schedule().spans
            assert complete(scheduler, third_terminal, token=44)[0].outputs[0].new_token_ids == [44]
        else:
            if outcome == "stop":
                assert accepted[0].outputs[0].new_token_ids == [42]
            else:
                assert not accepted
            scheduler.add_request(request("waiting"))
            blocked = scheduler.schedule()
            assert not blocked.spans and not blocked.finished_req_ids
            assert not complete(scheduler, successor, token=43)

    assert not scheduler.has_request("ouro")
    assert pool.get_num_free_blocks() == free
    admitted = scheduler.schedule()
    assert admitted.finished_req_ids == {"ouro"}
    if outcome in {"stop", "abort"}:
        assert [row.req_id for row in admitted.scheduled_new_reqs] == ["waiting"]


@pytest.mark.parametrize("loops", [2, 4])
def test_ouro_async_lookahead_neither_preempts_nor_publishes_pending_kv(
    scheduler_factory, monkeypatch, loops
):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    scheduler = scheduler_factory(async_scheduling=True, ouro=True, prefix=True)
    prompt = list(range(8))
    requested = request("ouro", loops=loops, prompt=prompt, block_hasher=hasher)
    probe = request("probe", prompt=prompt, block_hasher=hasher)
    scheduler.add_request(requested)
    prefill = _ouro_terminal_pass(scheduler)
    kv = scheduler._kv_cache_manager
    pool = kv.block_pool
    held = pool.get_new_blocks(pool.get_num_free_blocks())
    try:
        monkeypatch.setattr(
            scheduler, "_try_preempt_for_kv", lambda *_: pytest.fail("lookahead preempted")
        )
        assert not scheduler.schedule().spans
        assert requested.num_output_placeholders == 1
        assert kv.get_computed_blocks(probe)[1] == 0
    finally:
        pool.free_blocks(held)

    lookahead = scheduler.schedule()
    assert lookahead.spans[0].token_start == len(prompt)
    assert kv.get_computed_blocks(probe)[1] == 0
    complete(scheduler, prefill)
    assert kv.get_computed_blocks(probe)[1] == 4
    complete(scheduler, lookahead)


def test_ouro_async_blocked_lookahead_allows_other_decode(scheduler_factory, monkeypatch):
    scheduler = scheduler_factory(
        async_scheduling=True, ouro=True, max_num_seqs=2, max_num_batched_tokens=8, block_size=4
    )
    boundary = request("boundary", prompt=[11, 12, 13, 14], max_tokens=3)
    spare_slot = request("spare-slot", prompt=[21, 22, 23], max_tokens=3)
    scheduler.add_request(boundary)
    scheduler.add_request(spare_slot)
    for depth in range(4):
        prefill = scheduler.schedule()
        assert {span.depth for span in prefill.spans} == {depth}
        assert prefill.num_scheduled_tokens == {"boundary": 4, "spare-slot": 3}
        if depth < 3:
            complete(scheduler, prefill)

    pool = scheduler._kv_cache_manager.block_pool
    held = pool.get_new_blocks(pool.get_num_free_blocks())
    try:
        monkeypatch.setattr(
            scheduler, "_try_preempt_for_kv", lambda *_: pytest.fail("lookahead preempted")
        )
        next_step = scheduler.schedule()
        assert next_step.num_scheduled_tokens == {"spare-slot": 1}
        assert next_step.spans[0].token_start == 3
        assert boundary.num_output_placeholders == spare_slot.num_output_placeholders == 1
        complete(scheduler, prefill)
        complete(scheduler, next_step)
    finally:
        pool.free_blocks(held)


@pytest.mark.parametrize("abort", [False, True], ids=["continue", "abort"])
def test_ouro_async_prefill_lookahead_keeps_chunk_order(scheduler_factory, abort):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import RequestStatus

    init_none_hash(sha256)
    hash_blocks = get_request_block_hasher(4, sha256)
    prompt = list(range(24))
    scheduler = scheduler_factory(
        async_scheduling=True,
        ouro=True,
        prefix=True,
        prefill_lookahead=True,
        max_num_batched_tokens=8,
    )
    requested = request("running", prompt=prompt, block_hasher=hash_blocks, max_tokens=1)
    probe = request("probe", prompt=prompt, block_hasher=hash_blocks)
    kv = scheduler._kv_cache_manager
    scheduler.add_request(requested)

    first = _ouro_terminal_pass(scheduler)
    second_entry = scheduler.schedule()
    (chunk,) = second_entry.spans
    assert (chunk.token_start, chunk.token_count, chunk.depth) == (8, 8, 0)
    assert chunk.prefill and not chunk.explicit_position and not chunk.sample
    assert second_entry.scheduled_cached_reqs.num_computed_tokens == [8]
    assert second_entry.scheduled_cached_reqs.new_block_ids[0][0]
    assert requested.num_computed_tokens == 0
    assert kv.get_computed_blocks(probe)[1] == 0
    assert not scheduler.schedule().spans

    if abort:
        reserved = kv.get_block_ids("running")
        scheduler.finish_requests("running", RequestStatus.FINISHED_ABORTED)
        assert not complete(scheduler, first)
        assert scheduler.has_request("running")
        assert kv.get_block_ids("running") == reserved
        assert not complete(scheduler, second_entry)
        assert not scheduler.has_request("running")
        assert not any(kv.get_block_ids("running"))
        assert kv.get_computed_blocks(probe)[1] == 0
        return

    assert not complete(scheduler, first)
    assert kv.get_computed_blocks(probe)[1] == 8
    second = _ouro_terminal_pass(scheduler, second_entry)
    third_entry = scheduler.schedule()
    (chunk,) = third_entry.spans
    assert (chunk.token_start, chunk.token_count, chunk.depth) == (16, 8, 0)
    assert chunk.prefill and not chunk.explicit_position and not chunk.sample
    assert not complete(scheduler, second)
    assert kv.get_computed_blocks(probe)[1] == 16
    last = _ouro_terminal_pass(scheduler, third_entry)
    assert last.spans[0].sample
    assert complete(scheduler, last)[0].outputs[0].new_token_ids == [42]


def test_ouro_async_lookahead_keeps_learned_gate_isolated(scheduler_factory):
    scheduler = scheduler_factory(
        async_scheduling=True,
        ouro=True,
        prefill_lookahead=True,
        max_num_batched_tokens=8,
    )
    scheduler.add_request(request("ouro", prompt=list(range(24)), threshold=0.5, max_tokens=3))
    first = _ouro_terminal_pass(scheduler)
    # Deterministic non-final prefill chunks still pipeline for learned-gate requests.
    second_entry = scheduler.schedule()
    assert (second_entry.spans[0].token_start, second_entry.spans[0].prefill) == (8, True)
    complete(scheduler, first)
    second = _ouro_terminal_pass(scheduler, second_entry)
    third_entry = scheduler.schedule()
    assert (third_entry.spans[0].token_start, third_entry.spans[0].prefill) == (16, True)
    complete(scheduler, second)
    prefill = _ouro_terminal_pass(scheduler, third_entry)
    # Uncertain decode successors remain isolated from lookahead.
    assert not scheduler.schedule().spans
    complete(scheduler, prefill)

    for depth in range(4):
        plan = scheduler.schedule()
        assert plan.spans[0].depth == depth and plan.spans[0].check_exit
        assert not scheduler.schedule().spans
        complete(scheduler, plan)


def test_ouro_async_mixed_deterministic_budgets_pipeline_and_drain(scheduler_factory):
    scheduler = scheduler_factory(
        async_scheduling=True, ouro=True, max_num_seqs=4, max_num_batched_tokens=16
    )
    pool = scheduler._kv_cache_manager.block_pool
    free = pool.get_num_free_blocks()
    budgets = {"r2": 2, "r3": 3, "r4": 4}
    for index, (req_id, loops) in enumerate(budgets.items()):
        req = request(req_id, loops=loops, prompt=[index + 1] * 4, max_tokens=5)
        req.arrival_time = float(index)
        scheduler.add_request(req)

    pending = deque()
    lookaheads = {req_id: 0 for req_id in budgets}
    emitted = {req_id: 0 for req_id in budgets}
    for _ in range(256):
        if not scheduler.has_requests() and not pending:
            break
        plan = scheduler.schedule()
        assert len({span.request_id for span in plan.spans}) == len(plan.spans)
        for span in plan.spans:
            limit = 4 if span.prefill else budgets[span.request_id]
            assert span.last_core == (span.depth + 1 == limit)
            if not span.prefill and span.depth == 0:
                state = scheduler._request_states[span.request_id]
                if state.num_in_flight_spans > 1:
                    lookaheads[span.request_id] += 1
        if plan.spans:
            pending.append(plan)
        if pending and (len(pending) >= 2 or not plan.spans):
            for output in complete(scheduler, pending.popleft()).values():
                for result in output.outputs:
                    emitted[result.request_id] += len(result.new_token_ids)

    assert not scheduler.has_requests()
    assert emitted == {req_id: 5 for req_id in budgets}
    assert all(count >= 1 for count in lookaheads.values())
    assert lookaheads["r4"] >= 3
    assert pool.get_num_free_blocks() == free
