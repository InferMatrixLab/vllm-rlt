from unittest.mock import Mock

import pytest

from tests.plugin._scheduler_helpers import complete, request, seed
from vllm_rlt.core.loop_types import LoopOp


def test_request_depth_applies_after_prompt_and_kv_slots_survive_core_steps(scheduler_factory):
    scheduler = scheduler_factory()
    requested = request("a", loops=1)
    scheduler.add_request(requested)

    plan = scheduler.schedule()
    assert plan.op is LoopOp.PRELUDE and plan.spans[0].prefill
    assert plan.scheduled_new_reqs[0].req_id == "a"
    blocks = scheduler._kv_cache_manager.get_block_ids("a")
    complete(scheduler, plan)
    for depth in range(3):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE and plan.spans[0].depth == depth
        assert scheduler._kv_cache_manager.get_block_ids("a") == blocks
        assert not complete(scheduler, plan)
        assert requested.num_computed_tokens == 0

    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA and coda.spans[0].sample
    assert complete(scheduler, coda)[0].outputs[0].new_token_ids == [42]
    assert requested.num_computed_tokens == 3
    complete(scheduler, scheduler.schedule())
    plan = scheduler.schedule()
    assert plan.op is LoopOp.CORE and plan.spans[0].last_core
    assert not plan.spans[0].prefill


def test_admission_events_are_renewed_after_preemption_but_not_between_chunks(scheduler_factory):
    from vllm.v1.engine import EngineCoreEventType

    scheduler = scheduler_factory(
        ouro=True, prefix=True, long_prefill_token_threshold=4, collect_stats=True
    )
    req = request("a", prompt=list(range(12)))
    scheduler.add_request(req)
    first = scheduler.schedule()
    assert [row.req_id for row in first.scheduled_new_reqs] == ["a"]
    complete(scheduler, first)

    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    readmitted = scheduler.schedule()
    assert readmitted.finished_req_ids == {"a"}
    assert [row.req_id for row in readmitted.scheduled_new_reqs] == ["a"]
    assert not readmitted.scheduled_cached_reqs.req_ids
    assert [event.type for event in req.events] == [
        EngineCoreEventType.QUEUED,
        EngineCoreEventType.SCHEDULED,
        EngineCoreEventType.PREEMPTED,
        EngineCoreEventType.SCHEDULED,
    ]
    complete(scheduler, readmitted)
    for depth in range(1, 4):
        plan = scheduler.schedule()
        assert plan.spans[0].depth == depth
        complete(scheduler, plan)

    second_chunk = scheduler.schedule()
    (span,) = second_chunk.spans
    assert (span.depth, span.token_start) == (0, 4)
    assert second_chunk.scheduled_cached_reqs.req_ids == ["a"]
    assert not second_chunk.scheduled_new_reqs
    assert req.events[-1].type is EngineCoreEventType.SCHEDULED and len(req.events) == 4


def test_cancelled_before_admission_sends_no_worker_update(scheduler_factory):
    from vllm.v1.engine import EngineCoreEventType
    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(ouro=True, collect_stats=True)
    req = request("waiting")
    scheduler.add_request(req)
    assert scheduler.finish_requests("waiting", RequestStatus.FINISHED_ABORTED) == [req]
    plan = scheduler.schedule()
    assert not plan.spans and not plan.finished_req_ids and not plan.scheduled_new_reqs
    assert [event.type for event in req.events] == [EngineCoreEventType.QUEUED]


def test_cancelled_admitted_request_keeps_kv_until_all_receipts(scheduler_factory):
    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(
        ouro=True,
        async_scheduling=True,
        max_num_seqs=1,
        max_num_batched_tokens=4,
        num_kv_blocks=2,
    )
    scheduler.add_request(request("admitted", prompt=[1, 2, 3, 4]))
    first, second = scheduler.schedule(), scheduler.schedule()
    assert [row.req_id for row in first.scheduled_new_reqs] == ["admitted"]
    assert second.spans[0].depth == 1 and not second.scheduled_new_reqs
    kv = scheduler._kv_cache_manager
    blocks = kv.get_block_ids("admitted")
    assert any(blocks) and kv.block_pool.get_num_free_blocks() == 0
    scheduler.finish_requests("admitted", RequestStatus.FINISHED_ABORTED)
    scheduler.add_request(request("waiting", prompt=[5, 6, 7, 8]))

    for receipt in (first, second):
        idle = scheduler.schedule()
        assert not idle.spans and not idle.finished_req_ids
        assert kv.get_block_ids("admitted") == blocks
        complete(scheduler, receipt)

    assert kv.block_pool.get_num_free_blocks() == 1
    next_plan = scheduler.schedule()
    assert next_plan.finished_req_ids == {"admitted"}
    assert [row.req_id for row in next_plan.scheduled_new_reqs] == ["waiting"]
    assert not scheduler.schedule().finished_req_ids


def test_waiting_prefill_cannot_preempt_running_request(scheduler_factory, monkeypatch):
    scheduler = scheduler_factory()
    scheduler.add_request(request("a"))
    for _ in range(4):
        complete(scheduler, scheduler.schedule())
    pending_coda = scheduler.schedule()
    assert pending_coda.op is LoopOp.CODA

    scheduler.add_request(request("b"))
    pending_prelude = scheduler.schedule()
    assert pending_prelude.op is LoopOp.PRELUDE
    complete(scheduler, pending_coda)
    complete(scheduler, pending_prelude)
    b_blocks = scheduler._kv_cache_manager.get_block_ids("b")

    allocate_slots = scheduler._kv_cache_manager.allocate_slots

    def allocate_unless_waiting(req, *args, **kwargs):
        if req.request_id == "c":
            return None
        return allocate_slots(req, *args, **kwargs)

    monkeypatch.setattr(scheduler._kv_cache_manager, "allocate_slots", allocate_unless_waiting)
    scheduler.add_request(request("c"))
    decode = scheduler.schedule()
    assert decode.op is LoopOp.PRELUDE
    assert [span.request_id for span in decode.spans] == ["a"]
    assert scheduler.get_request_counts() == (2, 1)
    assert scheduler._kv_cache_manager.get_block_ids("b") == b_blocks
    assert not decode.finished_req_ids


def test_prefix_hit_requires_the_final_op(scheduler_factory):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    prompt = list(range(8))
    scheduler = scheduler_factory(prefix=True)
    scheduler.add_request(request("a", prompt=prompt, block_hasher=hasher))
    other = request("b", prompt=prompt, block_hasher=hasher)
    for _ in range(4):
        plan = scheduler.schedule()
        assert plan.op is not LoopOp.CODA
        complete(scheduler, plan)
        assert scheduler._kv_cache_manager.get_computed_blocks(other)[1] == 0

    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA
    complete(scheduler, coda)
    assert scheduler._kv_cache_manager.get_computed_blocks(other)[1] == 4


@pytest.mark.parametrize(
    ("prefix", "reset_during_prefill"),
    [(False, False), (True, False), (True, True)],
    ids=["disabled", "enabled", "preempted"],
)
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_prefill_stats_report_prompt_reuse_once(
    scheduler_factory, monkeypatch, prefix, reset_during_prefill, async_scheduling
):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    scheduler = scheduler_factory(
        ouro=True, prefix=prefix, async_scheduling=async_scheduling, long_prefill_token_threshold=4
    )
    kv_cache = scheduler._kv_cache_manager
    estimate = Mock(wraps=kv_cache.estimate_cached_tokens)
    monkeypatch.setattr(kv_cache, "estimate_cached_tokens", estimate)
    prompt = list(range(12))
    cases = (
        ("cold", prompt, 0),
        ("repeat", prompt, 8),
        ("different_suffix", prompt[:6] + list(range(20, 26)), 4),
    )
    for name, tokens, hit in cases:
        scheduler.add_request(request(name, prompt=tokens, block_hasher=hasher, max_tokens=2))
        expected_hit = hit if prefix else 0
        plan = scheduler.schedule()
        assert plan.scheduled_new_reqs[0].num_computed_tokens == expected_hit
        if reset_during_prefill and name == "repeat":
            assert not complete(scheduler, plan)
            assert scheduler.reset_prefix_cache(reset_running_requests=True)
            plan = scheduler.schedule()
            assert plan.scheduled_new_reqs[0].num_computed_tokens == 0
        outputs = []
        while True:
            result = complete(scheduler, plan)
            if 0 in result:
                outputs.extend(result[0].outputs)
            if not scheduler.has_request(name):
                break
            plan = scheduler.schedule()
            assert plan.spans
        first, later = outputs
        stats = first.prefill_stats
        assert stats is not None
        assert stats.num_prompt_tokens == len(tokens)
        assert stats.num_computed_tokens == len(tokens) - expected_hit
        assert stats.num_cached_tokens == stats.num_local_cached_tokens == expected_hit
        assert stats.num_external_cached_tokens == 0
        assert stats.num_cache_creation_tokens == (len(tokens) - expected_hit if prefix else 0)
        assert later.prefill_stats is None
    assert estimate.call_count == (len(cases) if prefix else 0)


def test_adaptive_decode_does_not_issue_a_deeper_step_before_exit(scheduler_factory):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory(async_scheduling=True, ouro=True)
    requested = request("a", threshold=0.5)
    scheduler.add_request(requested)
    for depth in range(4):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE
        assert plan.spans[0].depth == depth and not plan.spans[0].check_exit
        complete(scheduler, plan)
    plan = scheduler.schedule()
    assert plan.spans[0].check_exit
    assert scheduler.schedule().op is None
    result = LoopModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[43]], exit_depths=(0,))
    assert scheduler.update_from_output(plan, result)[0].outputs[0].new_token_ids == [43]
    assert requested.num_computed_tokens == 4
    allocated = scheduler._kv_cache_manager.get_block_ids("a")
    assert not scheduler.reset_prefix_cache(reset_running_requests=True)
    assert scheduler._kv_cache_manager.get_block_ids("a") == allocated
    assert scheduler.schedule().spans[0].depth == 0


@pytest.mark.parametrize("grouped", [False, True], ids=["native-coda", "worker-group"])
def test_final_op_preserves_generation_logprobs(scheduler_factory, grouped):
    import numpy as np
    from vllm.v1.outputs import LogprobsLists, ModelRunnerOutput

    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory()
    req = request("a")
    req.sampling_params.logprobs = 0
    scheduler.add_request(req)
    for _ in range(4):
        complete(scheduler, scheduler.schedule())
    coda = scheduler.schedule()
    scores = LogprobsLists(np.array([[42]]), np.array([[-0.5]]), np.array([1]))
    kwargs = dict(req_ids=["a"], sampled_token_ids=[[42]])
    if grouped:
        output = LoopModelRunnerOutput(**kwargs, logprobs_by_request={"a": scores})
    else:
        output = ModelRunnerOutput(**kwargs, logprobs=scores)
    result = scheduler.update_from_output(coda, output)[0]
    assert result.outputs[0].new_token_ids == [42]
    if hasattr(result, "packed_logprobs"):
        assert result.packed_logprobs is not None
        scores = result.packed_logprobs.slice_request(0)
    else:
        scores = result.outputs[0].new_logprobs
    assert scores is not None
    assert scores.logprobs.tolist() == [[-0.5]]


@pytest.mark.parametrize(
    ("loops", "replayable"), [(None, True), (3, True), (1, False)], ids=["default", "full", "short"]
)
def test_only_full_depth_decode_can_replay(scheduler_factory, loops, replayable):
    scheduler = scheduler_factory()
    requested = request("a", loops=loops)
    scheduler.add_request(requested)
    for _ in range(5):
        complete(scheduler, scheduler.schedule())
    assert requested.num_output_tokens == 1
    assert scheduler.reset_prefix_cache(reset_running_requests=True) is replayable
    assert (requested.num_computed_tokens == 0) is replayable


@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_scheduler_stats_count_prefix_hits_once_per_admission(scheduler_factory, async_scheduling):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    scheduler = scheduler_factory(
        ouro=True,
        prefix=True,
        async_scheduling=async_scheduling,
        long_prefill_token_threshold=4,
        collect_stats=True,
    )
    prompt = list(range(12))
    cases = (
        ("cold", prompt, False),
        ("repeat", prompt, True),
        ("different_suffix", prompt[:6] + list(range(20, 26)), False),
    )
    fields = ("requests", "queries", "hits", "preempted_requests", "preempted_queries")
    totals = dict.fromkeys(fields + ("preempted_hits",), 0)

    def finish_step(plan):
        stats = complete(scheduler, plan)[0].scheduler_stats
        for key in totals:
            totals[key] += getattr(stats.prefix_cache_stats, key)

    for name, tokens, reset_during_prefill in cases:
        scheduler.add_request(request(name, prompt=tokens, block_hasher=hasher, max_tokens=2))
        plan = scheduler.schedule()
        if reset_during_prefill:
            finish_step(plan)
            assert scheduler.reset_prefix_cache(reset_running_requests=True)
            plan = scheduler.schedule()
        while True:
            finish_step(plan)
            if not scheduler.has_request(name):
                break
            plan = scheduler.schedule()
    # Each admission counts once: cold misses, repeat hits 8 and the new suffix hits 4.
    # The repeat's readmission after the reset counts as a preempted lookup.
    assert totals == {
        "requests": 3,
        "queries": 36,
        "hits": 12,
        "preempted_requests": 1,
        "preempted_queries": 12,
        "preempted_hits": 0,
    }


@pytest.mark.parametrize("reserve_full_input", [False, True])
def test_chunked_prefill_admission_checks_full_input(scheduler_factory, reserve_full_input):
    scheduler = scheduler_factory(
        ouro=True,
        max_num_batched_tokens=8,
        long_prefill_token_threshold=4,
        num_kv_blocks=5,
        reserve_full_input=reserve_full_input,
    )
    seed(scheduler, "running", LoopOp.CORE, rows=4, max_tokens=1)
    scheduler.add_request(request("waiting", prompt=list(range(16)), max_tokens=1))

    first = scheduler.schedule()
    assert ("waiting" in first.num_scheduled_tokens) is not reserve_full_input
    assert all(span.depth == 0 and not span.last_core for span in first.spans)
    complete(scheduler, first)
    for depth in range(1, 4):
        stage = scheduler.schedule()
        assert all(span.depth == depth for span in stage.spans)
        complete(scheduler, stage)
    assert not scheduler.has_request("running")
    (span,) = scheduler.schedule().spans
    assert (span.request_id, span.token_count, span.depth) == ("waiting", 4, 0)
    assert span.token_start == (0 if reserve_full_input else 4)


def test_ouro_samples_fixed_budgets_on_their_own_core_pass(scheduler_factory):
    scheduler = scheduler_factory(ouro=True, max_num_seqs=3, max_num_batched_tokens=6)
    short = request("short", loops=2, max_tokens=2)
    full = request("full", max_tokens=2)
    scheduler.add_request(short)
    scheduler.add_request(full)
    for depth in range(4):
        prefill = scheduler.schedule()
        assert all(span.depth == depth and span.prefill for span in prefill.spans)
        complete(scheduler, prefill)
    samples = {}
    for depth in range(4):
        decode = scheduler.schedule()
        assert decode.spans and all(span.depth == depth for span in decode.spans)
        outputs = complete(scheduler, decode)
        for client in outputs.values():
            samples.update((out.request_id, depth) for out in client.outputs)
    assert samples == {"short": 1, "full": 3}
    assert short.num_computed_tokens == full.num_computed_tokens == 4


@pytest.mark.parametrize("trace", [None, False, True])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_training_depths_only_on_final_commit(scheduler_factory, trace, async_scheduling):
    from vllm.v1.engine import EngineCoreOutput

    from vllm_rlt.core.output import LoopEngineCoreOutput, LoopModelRunnerOutput

    scheduler = scheduler_factory(ouro=True, async_scheduling=async_scheduling)
    req = request("train", threshold=0.5, stop_token_ids=[43], return_exit_depths=trace)
    scheduler.add_request(req)
    for _ in range(4):
        result = complete(scheduler, scheduler.schedule())
    assert type(result[0].outputs[0]) is EngineCoreOutput
    assert req.committed_depths == ([4] if trace else None)
    plan = scheduler.schedule()
    assert plan.spans[0].check_exit
    output = LoopModelRunnerOutput(req_ids=["train"], sampled_token_ids=[[43]], exit_depths=(0,))
    final = scheduler.update_from_output(plan, output)[0].outputs[0]
    assert final.new_token_ids == [43]
    assert final.kv_transfer_params is None
    if trace:
        assert isinstance(final, LoopEngineCoreOutput)
        assert final.exit_depths == [4, 1]
    else:
        assert type(final) is EngineCoreOutput
