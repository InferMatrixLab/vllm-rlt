import pytest

from tests.plugin._scheduler_helpers import CORE, PRE, aborted, complete, dispatch, request, seed
from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.core.scheduling_policy import ScheduleOp as Op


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
    plan = scheduler.schedule()
    assert plan.op is LoopOp.CODA and plan.fused_token and plan.core_end_depth == 0
    assert plan.spans[0].last_core and plan.spans[0].sample
    assert not plan.spans[0].prefill
    assert scheduler._kv_cache_manager.get_block_ids("a") == blocks
    assert complete(scheduler, plan)[0].outputs[0].new_token_ids == [42]
    assert requested.num_computed_tokens == 4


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
    result = scheduler.update_from_output(coda, output)[0].outputs[0]
    assert result.new_token_ids == [42]
    assert result.new_logprobs is not None
    assert result.new_logprobs.logprobs.tolist() == [[-0.5]]


@pytest.mark.parametrize(
    "async_scheduling,coda_in_flight", ((False, False), (True, False), (True, True))
)
def test_abort_waits_for_chained_core_before_releasing_kv(
    batch_scheduler_factory, async_scheduling, coda_in_flight
):
    from vllm.v1.request import RequestStatus

    s = batch_scheduler_factory(async_scheduling=async_scheduling)
    pool = s._kv_cache_manager.block_pool
    initial_free = pool.get_num_free_blocks()
    state = seed(s, "decode", CORE, decode=True, loops=3, max_tokens=2)
    chain = dispatch(s, Op.CORE_BEST_EFFORT)
    assert chain.core_end_depth == 2 and state.num_in_flight_spans == 1
    coda = dispatch(s, Op.CODA_SUBMIT) if coda_in_flight else None

    allocated_free = pool.get_num_free_blocks()
    assert allocated_free < initial_free
    assert s.finish_requests("decode", RequestStatus.FINISHED_ABORTED) == [state.request]
    assert s.has_request("decode") and pool.get_num_free_blocks() == allocated_free
    assert not dispatch(s, None).finished_req_ids
    assert not complete(s, chain)
    if coda is not None:
        assert s.has_request("decode") and state.num_in_flight_spans == 1
        assert pool.get_num_free_blocks() == allocated_free
        assert not complete(s, coda)

    assert (
        state.num_in_flight_spans == 0 and not s._request_states and not s._submissions_by_output_id
    )
    assert pool.get_num_free_blocks() == initial_free
    assert dispatch(s, None).finished_req_ids == {"decode"}


@pytest.mark.parametrize("async_scheduling", (False, True), ids=("sync", "async"))
def test_abort_one_row_of_a_fused_token(batch_scheduler_factory, async_scheduling):
    s = batch_scheduler_factory(async_scheduling=async_scheduling)
    free = s._kv_cache_manager.block_pool.get_num_free_blocks()
    keep, cancel = [
        seed(s, name, PRE, decode=True, max_tokens=2).request for name in ("keep", "cancel")
    ]
    plan = s.schedule()
    assert plan.fused_token and len(plan.spans) == 2
    blocks = s._kv_cache_manager.get_block_ids("cancel")
    assert any(blocks) and s.finish_requests("cancel", aborted()) == [cancel]
    assert s._kv_cache_manager.get_block_ids("cancel") == blocks and not s.schedule().spans
    outputs = complete(s, plan)[0].outputs
    assert [(out.request_id, out.new_token_ids) for out in outputs] == [("keep", [42])]
    assert list(keep.output_token_ids) == [11, 42] and list(cancel.output_token_ids) == [11]
    assert (
        not cancel.num_output_placeholders
        and not s._request_states
        and not s._submissions_by_output_id
    )
    assert s._kv_cache_manager.block_pool.get_num_free_blocks() == free
    assert s.schedule().finished_req_ids == {"keep", "cancel"}


def test_decode_recomputing_known_output_does_not_sample(batch_scheduler_factory):
    s = batch_scheduler_factory(tokens=1)
    state = seed(s, "recompute", PRE, decode=True)
    state.request.append_output_token_ids(12)
    plan = s.schedule()
    assert plan.op is PRE and not plan.fused_token and not plan.spans[0].sample
    assert not state.spans[plan.spans[0].token_start].produces_token
