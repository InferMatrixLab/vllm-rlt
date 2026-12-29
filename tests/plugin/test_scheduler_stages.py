import pytest

from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.loop_types import LoopOp


def test_a_core_batch_can_include_multiple_depths(scheduler_factory):
    scheduler = scheduler_factory()
    scheduler.add_request(request("a"))
    complete(scheduler, scheduler.schedule())
    complete(scheduler, scheduler.schedule())
    pending = scheduler.schedule()
    assert pending.op is LoopOp.CORE and pending.spans[0].depth == 1
    scheduler.add_request(request("b"))
    assert (plan := scheduler.schedule()).op is LoopOp.PRELUDE
    complete(scheduler, pending)
    complete(scheduler, plan)
    plan = scheduler.schedule()
    assert plan.op is LoopOp.CORE
    assert {(span.request_id, span.depth) for span in plan.spans} == {("a", 2), ("b", 0)}


def test_long_prefill_threshold_leaves_batch_capacity_for_other_requests(scheduler_factory):
    scheduler = scheduler_factory(long_prefill_token_threshold=6)
    scheduler.add_request(request("a", prompt=[1] * 20))
    scheduler.add_request(request("b", prompt=[2] * 20))
    scheduler.add_request(request("c", prompt=[3] * 20))

    plan = scheduler.schedule()

    assert plan.op is LoopOp.PRELUDE
    assert plan.num_scheduled_tokens == {"a": 6, "b": 6, "c": 4}
    assert all(span.prefill for span in plan.spans)


@pytest.mark.parametrize("ouro", [False, True])
def test_adaptive_prefill_applies_to_other_loop_layouts(scheduler_factory, ouro):
    scheduler = scheduler_factory(
        ouro=ouro,
        max_num_batched_tokens=16,
        long_prefill_token_threshold=4,
        long_prefill_token_threshold_adaptive=True,
    )
    scheduler.add_request(request("r", prompt=[1] * 23))
    assert scheduler.schedule().spans[0].token_count == 16


def test_aligned_prefill_packs_whole_chunks_and_keeps_a_multitoken_tail(scheduler_factory):
    scheduler = scheduler_factory(long_prefill_token_threshold=8)
    scheduler._prefill_chunk_alignment = 4
    scheduler.add_request(request("a", prompt=[1] * 5))
    scheduler.add_request(request("b", prompt=[2] * 9))
    scheduler.add_request(request("c", prompt=[3] * 12))

    plan = scheduler.schedule()
    assert plan.op is LoopOp.PRELUDE
    assert plan.num_scheduled_tokens == {"a": 5, "b": 4, "c": 4}

    # Two prefill requests still have work. Neither gets cut at a non-final
    # position to use the three unused token slots in the previous batch.
    complete(scheduler, plan)
    for _ in range(5):
        plan = scheduler.schedule()
        if plan.op is LoopOp.PRELUDE:
            break
        assert plan.op is not None
        complete(scheduler, plan)
    assert plan.op is LoopOp.PRELUDE
    assert {
        (span.request_id, span.token_start, span.token_count) for span in plan.spans if span.prefill
    } == {
        ("b", 4, 5),
        ("c", 4, 8),
    }


@pytest.mark.parametrize("async_scheduling", (False, True))
@pytest.mark.parametrize(
    ("slots", "chunks_per_request"),
    [
        (2, 1),
        (4, 2),
    ],
)
def test_prelude_revisits_each_request_and_numbers_chunks_from_zero(
    scheduler_factory,
    async_scheduling,
    slots,
    chunks_per_request,
):
    scheduler = scheduler_factory(
        async_scheduling,
        long_prefill_token_threshold=4,
        max_num_seqs=slots,
    )
    for req_id in ("a", "b"):
        scheduler.add_request(request(req_id, prompt=[1] * 20))

    plan = scheduler.schedule()

    assert plan.op is LoopOp.PRELUDE
    assert [(s.request_id, s.chunk_id, s.token_start, s.token_count) for s in plan.spans] == [
        (name, chunk, chunk * 4, 4) for chunk in range(chunks_per_request) for name in ("a", "b")
    ]
    assert plan.num_scheduled_tokens == {"a": 4 * chunks_per_request, "b": 4 * chunks_per_request}


@pytest.mark.parametrize("prefill_pipeline", [True, False], ids=["pipelined", "sequential"])
def test_prompt_fragments_carry_their_own_position_when_pipelined(
    scheduler_factory, prefill_pipeline
):
    scheduler = scheduler_factory(shared_kv=not prefill_pipeline, long_prefill_token_threshold=4)
    req = request("p", prompt=[1] * 8, max_tokens=1)
    scheduler.add_request(req)
    seen = []
    for _ in range(12):
        plan = scheduler.schedule()
        for span in plan.spans:
            if span.prefill:
                assert span.explicit_position is prefill_pipeline
                seen.append((plan.op, span.token_start, span.depth))
        complete(scheduler, plan)
        if req.is_finished():
            break
    assert req.is_finished()
    later_prelude = seen.index((LoopOp.PRELUDE, 4, 0))
    earlier_core = seen.index((LoopOp.CORE, 0, 2))
    assert (later_prelude < earlier_core) is prefill_pipeline


def test_prelude_uses_other_candidates_after_a_kv_allocation_fails(
    scheduler_factory,
    monkeypatch,
):
    scheduler = scheduler_factory()
    scheduler.add_request(request("blocked", prompt=[1] * 16))
    scheduler.add_request(request("available", prompt=[2] * 4))
    allocate = scheduler._kv_cache_manager.allocate_slots

    def allocate_available(req, *args, **kwargs):
        if req.request_id == "blocked":
            return None
        return allocate(req, *args, **kwargs)

    monkeypatch.setattr(scheduler._kv_cache_manager, "allocate_slots", allocate_available)
    plan = scheduler.schedule()
    assert plan.op is LoopOp.PRELUDE and plan.num_scheduled_tokens == {"available": 4}
    blocked = scheduler._request_states["blocked"]
    assert blocked.ready_since_dispatch == 0


def test_prefill_lookahead_cannot_preempt_to_extend_a_batch(scheduler_factory, monkeypatch):
    scheduler = scheduler_factory(long_prefill_token_threshold=4)
    scheduler.add_request(request("a", prompt=[1] * 20))
    allocate = scheduler._kv_cache_manager.allocate_slots

    def fit_first_chunk(req, reserve, **kwargs):
        return allocate(req, reserve, **kwargs) if reserve <= 4 else None

    monkeypatch.setattr(scheduler._kv_cache_manager, "allocate_slots", fit_first_chunk)
    monkeypatch.setattr(
        scheduler, "_try_preempt_for_kv", lambda *_: pytest.fail("lookahead preempted")
    )
    plan = scheduler.schedule()
    assert plan.num_scheduled_tokens == {"a": 4}
    complete(scheduler, plan)
    assert scheduler.schedule().op is LoopOp.CORE


@pytest.mark.parametrize("head_rows", (12, 16))
def test_core_fills_a_real_gap_and_preserves_an_existing_full_batch(scheduler_factory, head_rows):
    scheduler = scheduler_factory()
    for req_id, rows, depth in (("shallow", head_rows, 0), ("deep", 4, 2)):
        req = request(req_id, prompt=[1] * rows)
        scheduler.add_request(req)
        work = scheduler._reserve_span(scheduler._request_states[req_id], rows, [])
        work.next_op = LoopOp.CORE
        work.next_depth, work.completed_depth = depth, depth - 1

    plan = scheduler.schedule()

    assert plan.op is LoopOp.CORE
    assert plan.total_num_scheduled_tokens == 16
    expected = [("shallow", 0)] if head_rows == 16 else [("shallow", 0), ("deep", 2)]
    assert [(span.request_id, span.depth) for span in plan.spans] == expected


@pytest.mark.parametrize("async_scheduling", (False, True))
def test_prefill_window_charges_inflight_and_pauses_admission_age(
    scheduler_factory,
    async_scheduling,
):
    scheduler = scheduler_factory(
        async_scheduling,
        prefill_window=48,
    )
    scheduler.add_request(request("first", prompt=[1] * 16))
    first = scheduler.schedule()
    assert first.op is LoopOp.PRELUDE
    assert scheduler._prefill_capacity() == 0
    scheduler.add_request(request("waiting", prompt=[2] * 16))
    complete(scheduler, first)
    for depth in range(3):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE and plan.spans[0].depth == depth
        waiting = scheduler._request_states["waiting"]
        assert waiting.ready_since_dispatch is None
        complete(scheduler, plan)
    assert scheduler._prefill_capacity() == 16
    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA and coda.spans[0].sample
    complete(scheduler, coda)
    assert any(span.request_id == "waiting" for span in scheduler.schedule().spans)


@pytest.mark.parametrize("policy,expected", (("fcfs", "older"), ("priority", "higher")))
def test_request_policy_orders_candidates_in_the_same_stage(scheduler_factory, policy, expected):
    scheduler = scheduler_factory(policy=policy, max_num_seqs=1)
    scheduler.add_request(request("older", priority=10))
    scheduler.add_request(request("higher", priority=0))
    assert scheduler.schedule().spans[0].request_id == expected


@pytest.mark.parametrize("async_scheduling", (False, True))
def test_decode_coda_precedes_ready_core_and_prefill_first_token(
    scheduler_factory,
    async_scheduling,
):
    scheduler = scheduler_factory(async_scheduling)
    scheduler.add_request(request("decode"))
    for _ in range(5):
        complete(scheduler, scheduler.schedule())
    scheduler.add_request(request("prompt", prompt=list(range(16))))
    for request_id in ("decode", "prompt"):
        work = scheduler._reserve_span(scheduler._request_states[request_id], 16, [])
        work.next_op = LoopOp.CODA
        work.next_depth = work.completed_depth = work.depth_limit - 1

    plan = scheduler.schedule()
    assert plan.op is LoopOp.CODA
    assert [(span.request_id, span.sample, span.token_count) for span in plan.spans] == [
        ("decode", True, 1)
    ]


def test_coda_batches_rows_from_each_final_depth(scheduler_factory):
    scheduler = scheduler_factory()
    for name, loops in zip("abc", (1, 2, 3), strict=True):
        scheduler.add_request(request(name, loops=loops))
    for _ in range(5):
        complete(scheduler, scheduler.schedule())
    for name in "abc":
        work = scheduler._reserve_span(scheduler._request_states[name], 1, [])
        work.next_op = LoopOp.CODA
        work.next_depth = work.completed_depth = work.depth_limit - 1

    plan = scheduler.schedule()
    assert plan.op is LoopOp.CODA
    assert {(span.request_id, span.depth) for span in plan.spans} == {("a", 0), ("b", 1), ("c", 2)}


@pytest.mark.parametrize(
    "case",
    (
        "aged",
        "token_limit",
        "sequence_limit",
        "full_core",
        "lower_priority",
        "same_target",
        "same_graph_width",
    ),
)
def test_stage_selection_respects_coda_age_priority_and_batch_capacity(
    scheduler_factory,
    case,
):
    scheduler = scheduler_factory(
        decode_graph_sizes=(1, 2, 4),
        policy="priority" if case == "lower_priority" else "fcfs",
    )
    for name in "abcd":
        loops = 1 if name == "a" and case != "same_target" else 3
        priority = int(case == "lower_priority" and name != "a")
        scheduler.add_request(request(name, loops=loops, priority=priority))
    for _ in range(5):
        complete(scheduler, scheduler.schedule())
    waiting = {
        "same_graph_width": "abc",
        "token_limit": "ab",
        "sequence_limit": "ab",
    }.get(case, "a")
    for name in "abcd":
        work = scheduler._reserve_span(scheduler._request_states[name], 1, [])
        work.next_op = LoopOp.CODA if name in waiting else LoopOp.CORE
        work.next_depth = work.depth_limit - 1
        if name in waiting and case == "aged":
            work.ready_since_dispatch = (
                scheduler._num_dispatches - scheduler.options.scheduler_aging_steps
            )
    if case == "token_limit":
        scheduler.max_num_scheduled_tokens = 3
    if case == "sequence_limit":
        scheduler.max_num_seqs = 3
    if case == "full_core":
        scheduler.max_num_seqs = 2

    plan = scheduler.schedule()
    if case in ("same_target", "same_graph_width"):
        producer = "d" if case == "same_graph_width" else "bcd"
        assert plan.op is LoopOp.CORE and set(plan.num_scheduled_tokens) == set(producer)
        complete(scheduler, plan)
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CODA and set(plan.num_scheduled_tokens) == set("abcd")
    elif case == "full_core":
        assert plan.op is LoopOp.CORE and set(plan.num_scheduled_tokens) == {"b", "c"}
    else:
        assert plan.op is LoopOp.CODA and set(plan.num_scheduled_tokens) == set(waiting)


def test_ready_decode_prelude_can_refill_partial_core(scheduler_factory):
    scheduler = scheduler_factory()
    for name in "ab":
        scheduler.add_request(request(name))
    for _ in range(5):
        complete(scheduler, scheduler.schedule())
    work = scheduler._reserve_span(scheduler._request_states["a"], 1, [])
    work.next_op = LoopOp.CORE

    plan = scheduler.schedule()
    assert plan.op is LoopOp.PRELUDE and set(plan.num_scheduled_tokens) == {"b"}
    complete(scheduler, plan)
    plan = scheduler.schedule()
    assert plan.op is LoopOp.CORE and set(plan.num_scheduled_tokens) == {"a", "b"}


@pytest.mark.parametrize("async_scheduling", (False, True))
def test_next_core_batch_can_use_newly_ready_rows(scheduler_factory, async_scheduling):
    scheduler = scheduler_factory(async_scheduling)
    for name, loops in zip("abcd", (1, 2, 3, 3), strict=True):
        scheduler.add_request(request(name, loops=loops))
    for _ in range(5):
        complete(scheduler, scheduler.schedule())
    for name in "abc":
        work = scheduler._reserve_span(scheduler._request_states[name], 1, [])
        work.next_op = LoopOp.CODA if name == "a" else LoopOp.CORE
        work.next_depth = 0 if name == "a" else 1
    newcomer = scheduler._reserve_span(scheduler._request_states["d"], 1, [])
    newcomer.next_op = None

    plan = scheduler.schedule()
    assert plan.op is LoopOp.CORE and set(plan.num_scheduled_tokens) == {"b", "c"}
    complete(scheduler, plan)

    newcomer.next_op = LoopOp.CORE
    plan = scheduler.schedule()
    assert plan.op is LoopOp.CORE
    assert {(span.request_id, span.depth) for span in plan.spans} == {("c", 2), ("d", 0)}
    complete(scheduler, plan)
    for depth in (1, 2):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE
        assert [(span.request_id, span.depth) for span in plan.spans] == [("d", depth)]
        complete(scheduler, plan)
    plan = scheduler.schedule()
    assert plan.op is LoopOp.CODA
    assert set(plan.num_scheduled_tokens) == set("abcd")


def test_coda_never_waits_for_an_outstanding_core(scheduler_factory):
    scheduler = scheduler_factory()
    scheduler.add_request(request("a", loops=1))
    scheduler.add_request(request("b", loops=3))
    for _ in range(5):
        complete(scheduler, scheduler.schedule())
    for name in "ab":
        work = scheduler._reserve_span(scheduler._request_states[name], 1, [])
        work.next_op = LoopOp.CODA if name == "a" else LoopOp.CORE
        work.next_depth = work.depth_limit - 1

    producer = scheduler.schedule()
    assert producer.op is LoopOp.CORE
    plan = scheduler.schedule()
    assert plan.op is LoopOp.CODA and set(plan.num_scheduled_tokens) == {"a"}
    complete(scheduler, producer)
    complete(scheduler, plan)


def test_pure_decode_core_packs_ready_rows_from_multiple_depths(scheduler_factory):
    scheduler = scheduler_factory()
    for name in "abc":
        scheduler.add_request(request(name))
    for _ in range(5):
        complete(scheduler, scheduler.schedule())
    for depth, name in enumerate("abc"):
        work = scheduler._reserve_span(scheduler._request_states[name], 1, [])
        work.next_op = LoopOp.CORE
        work.next_depth, work.completed_depth = depth, depth - 1

    plan = scheduler.schedule()
    assert plan.op is LoopOp.CORE
    assert {(span.request_id, span.depth) for span in plan.spans} == {("a", 0), ("b", 1), ("c", 2)}


@pytest.mark.parametrize("async_scheduling", (False, True))
@pytest.mark.parametrize("cancel_in_flight", (False, True))
def test_prefill_coda_can_fill_seven_rows_and_preserve_the_final_token(
    scheduler_factory,
    async_scheduling,
    cancel_in_flight,
):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import RequestStatus

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    scheduler = scheduler_factory(
        async_scheduling,
        prefix=True,
        prefill_lookahead=True,
        split_prefill_coda=True,
        max_num_batched_tokens=8,
    )
    decoder = request("decode", max_tokens=2)
    prompt = request("prompt", prompt=list(range(8)), block_hasher=hasher)
    probe = request("probe", prompt=list(range(9)), block_hasher=hasher)
    scheduler.add_request(decoder)
    for _ in range(5):
        complete(scheduler, scheduler.schedule())
    scheduler.add_request(prompt)
    for req in (decoder, prompt):
        work = scheduler._reserve_span(scheduler._request_states[req.request_id], 8, [])
        work.next_op = LoopOp.CODA
        work.next_depth = work.completed_depth = work.depth_limit - 1
    blocks = scheduler._kv_cache_manager.get_block_ids("prompt")

    prefix = scheduler.schedule()
    assert prefix.op is LoopOp.CODA
    assert prefix.total_num_scheduled_tokens == 8
    assert [
        (row.request_id, row.token_start, row.token_count, row.sample, row.coda_remainder)
        for row in prefix.spans
    ] == [("decode", 3, 1, True, 0), ("prompt", 0, 7, False, 1)]
    assert not scheduler.schedule().spans
    assert scheduler._request_states["prompt"].spans[7].ready_since_dispatch is None
    _, hit_before_ack, _ = scheduler._kv_cache_manager.get_computed_blocks(probe)
    assert hit_before_ack == 0
    if cancel_in_flight:
        scheduler.finish_requests("prompt", RequestStatus.FINISHED_ABORTED)
        assert scheduler.has_request("prompt")
        complete(scheduler, prefix)
        assert not scheduler.has_request("prompt")
        assert "prompt" in scheduler.schedule().finished_req_ids
        _, hit_after_abort, _ = scheduler._kv_cache_manager.get_computed_blocks(probe)
        assert hit_after_abort == 0
        return

    complete(scheduler, prefix)
    assert prompt.num_computed_tokens == 7
    assert prompt.num_output_tokens == 0
    assert scheduler._kv_cache_manager.get_block_ids("prompt") == blocks
    _, hit_after_prefix, _ = scheduler._kv_cache_manager.get_computed_blocks(probe)
    assert hit_after_prefix == 4

    suffix = scheduler.schedule()
    assert suffix.op is LoopOp.CODA
    assert [(row.token_start, row.token_count, row.sample) for row in suffix.spans] == [
        (7, 1, True),
    ]
    assert suffix.scheduled_cached_reqs.num_computed_tokens == [7]
    assert suffix.scheduled_cached_reqs.new_block_ids == [None]
    complete(scheduler, suffix)
    assert prompt.num_computed_tokens == 8
    assert prompt.num_output_tokens == 1
    _, hit_after_suffix, _ = scheduler._kv_cache_manager.get_computed_blocks(probe)
    assert hit_after_suffix == 8


@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_full_prelude_does_not_starve_ready_core(
    scheduler_factory,
    async_scheduling,
):
    scheduler = scheduler_factory(
        async_scheduling,
    )
    for name in ("a", "b", "c", "d"):
        scheduler.add_request(request(name, prompt=list(range(16))))
    plan = scheduler.schedule()
    assert plan.op is LoopOp.PRELUDE and plan.num_scheduled_tokens == {"a": 16}
    complete(scheduler, plan)
    plan = scheduler.schedule()
    assert plan.op is LoopOp.CORE and plan.num_scheduled_tokens == {"a": 16}
