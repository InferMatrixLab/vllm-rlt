import pytest

from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.loop_types import LoopOp


@pytest.mark.parametrize("candidate", [42, 99], ids=["accept", "reject"])
def test_shallow_draft_is_tentative_until_target_coda(scheduler_factory, candidate):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory(async_scheduling=True, speculate=True)
    requested = request("a")
    scheduler.add_request(requested)
    for _ in range(6):
        complete(scheduler, scheduler.schedule())
    shallow = scheduler.schedule()
    assert shallow.op is LoopOp.CORE and shallow.spans[0].propose_draft
    assert scheduler.schedule().op is None
    complete(scheduler, shallow)
    draft = scheduler.schedule()
    assert draft.op is LoopOp.CODA and draft.spans[0].draft_coda
    assert not draft.spans[0].sample
    result = LoopModelRunnerOutput(
        req_ids=["a"], sampled_token_ids=[[]], draft_tokens={"a": candidate}
    )
    assert not scheduler.update_from_output(draft, result)
    assert list(requested.output_token_ids) == [42]
    assert requested.num_computed_tokens == 3
    for depth in (1, 2):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE and plan.spans[0].depth == depth
        assert not complete(scheduler, plan)
    target = scheduler.schedule()
    assert target.op is LoopOp.CODA and target.spans[0].sample
    assert complete(scheduler, target)[0].outputs[0].new_token_ids == [42]
    assert list(requested.output_token_ids) == [42, 42]


@pytest.mark.parametrize("candidate", [42, 99], ids=["retain", "rollback"])
def test_pipeline_runs_next_token_before_validation(scheduler_factory, candidate):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory(async_scheduling=True, speculate=True, pipeline=True)
    req = request("a")
    scheduler.add_request(req)
    for _ in range(7):
        complete(scheduler, scheduler.schedule())
    draft = scheduler.schedule()
    assert draft.op is LoopOp.CODA and draft.spans[0].draft_coda
    scheduler.update_from_output(
        draft,
        LoopModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[]], draft_tokens={"a": candidate}),
    )
    next_prelude = scheduler.schedule()
    assert next_prelude.op is LoopOp.PRELUDE
    assert next_prelude.spans[0].input_token == candidate
    complete(scheduler, next_prelude)
    core = scheduler.schedule()
    assert core.op is LoopOp.CORE
    assert [(span.token_start, span.depth) for span in core.spans] == [(3, 1), (4, 0)]
    complete(scheduler, core)
    while (target := scheduler.schedule()).op is LoopOp.CORE:
        complete(scheduler, target)
    assert target.op is LoopOp.CODA
    assert [span.token_start for span in target.spans] == [3]
    output = complete(scheduler, target)[0].outputs[0]
    assert output.new_token_ids == [42]
    assert req.num_computed_tokens == 4
    following = scheduler.schedule()
    if candidate == 42:
        assert not following.discarded_states
        assert following.op in (LoopOp.CORE, LoopOp.CODA)
    else:
        assert following.discarded_states == {"a": (4,)}
        assert following.op is LoopOp.PRELUDE and following.spans[0].input_token is None


@pytest.mark.parametrize(
    ("ouro", "async_scheduling", "temperature", "target_tokens"),
    [
        (False, False, 0.0, [43]),
        (False, True, 0.65, [7, 43]),
        (False, True, 0.0, [7, 8, 43]),
        (True, False, 0.0, [43]),
        (True, False, 0.65, [7, 43]),
        (True, True, 0.65, [7, 8, 43]),
    ],
)
def test_block_speculation_commits_only_verified_positions(
    scheduler_factory,
    ouro,
    async_scheduling,
    temperature,
    target_tokens,
):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory(
        async_scheduling=async_scheduling,
        ouro=ouro,
        speculate=True,
        additional_config={"rlt_speculative_tokens": 2},
    )
    decoder = request("a", max_tokens=8)
    decoder.sampling_params.temperature = temperature
    scheduler.add_request(decoder)
    for _ in range(4 if ouro else 5):
        complete(scheduler, scheduler.schedule())
    start = decoder.num_computed_tokens
    pending = []

    def receive_or_queue(plan):
        if async_scheduling:
            pending.append(plan)
        else:
            assert not complete(scheduler, plan)

    for offset in range(3):
        if not ouro:
            prelude = scheduler.schedule()
            assert prelude.op is LoopOp.PRELUDE
            receive_or_queue(prelude)
        shallow = scheduler.schedule()
        (span,) = shallow.spans
        assert shallow.op is LoopOp.CORE and span.depth == 0
        assert span.token_start == start + offset
        assert span.block_start == start and span.input_token is None
        assert span.propose_draft == (offset < 2)
        receive_or_queue(shallow)
        if not ouro and offset < 2:
            draft = scheduler.schedule()
            assert draft.op is LoopOp.CODA and draft.spans[0].draft_coda
            receive_or_queue(draft)
        assert decoder.num_computed_tokens == start

    for depth in (1, 2):
        verify = scheduler.schedule()
        assert verify.op is LoopOp.CORE
        (span,) = verify.spans
        assert (span.token_start, span.token_count, span.depth) == (start, 3, depth)
        receive_or_queue(verify)
    verify = scheduler.schedule()
    assert verify.op is (LoopOp.CORE if ouro else LoopOp.CODA)
    assert verify.spans[0].verifies_block and verify.spans[0].sample
    assert not scheduler.schedule().spans
    for plan in pending:
        assert not complete(scheduler, plan)
    result = scheduler.update_from_output(
        verify,
        LoopModelRunnerOutput(req_ids=["a"], sampled_token_ids=[target_tokens]),
    )
    assert result[0].outputs[0].new_token_ids == target_tokens
    assert decoder.num_computed_tokens == start + len(target_tokens)
    following = scheduler.schedule()
    assert following.spans[0].token_start == decoder.num_computed_tokens
    assert following.spans[0].input_token is None


def test_block_speculation_falls_back_when_kv_cannot_reserve_whole_block(
    scheduler_factory,
    monkeypatch,
):
    scheduler = scheduler_factory(
        speculate=True,
        additional_config={"rlt_speculative_tokens": 8},
    )
    decoder = request("a", max_tokens=16)
    scheduler.add_request(decoder)
    for _ in range(5):
        complete(scheduler, scheduler.schedule())

    allocate = scheduler._kv_cache_manager.allocate_slots
    reservations = []

    def limit_reservation(req, count, **kwargs):
        reservations.append(count)
        return allocate(req, count, **kwargs) if count == 1 else None

    monkeypatch.setattr(scheduler._kv_cache_manager, "allocate_slots", limit_reservation)
    decode = scheduler.schedule()
    assert reservations == [9, 1]
    assert decode.op is LoopOp.PRELUDE
    (span,) = decode.spans
    assert span.token_count == 1
    assert span.block_start is None


def test_ouro_async_block_waits_for_prefill_and_traces_every_commit(scheduler_factory, caplog):
    from vllm_rlt.core import scheduler as scheduler_mod
    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory(
        async_scheduling=True,
        ouro=True,
        speculate=True,
        additional_config={"rlt_speculative_tokens": 2, "rlt_trace_steps": True},
    )
    decoder = request("a", max_tokens=8, stop_token_ids=[8])
    scheduler.add_request(decoder)
    prefill = [scheduler.schedule() for _ in range(4)]
    assert prefill[-1].spans[0].sample and not scheduler.schedule().spans
    for plan in prefill:
        complete(scheduler, plan)

    start = decoder.num_computed_tokens
    pending = [scheduler.schedule() for _ in range(5)]
    verify = scheduler.schedule()
    assert (
        verify.spans[0].verifies_block and verify.spans[0].sample and not scheduler.schedule().spans
    )
    assert not any(complete(scheduler, plan) for plan in pending)
    caplog.clear()
    with caplog.at_level("INFO", logger=scheduler_mod.logger.name):
        scheduler.update_from_output(
            verify, LoopModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[7, 8, 43]])
        )
    commits = [r.getMessage() for r in caplog.records if "rlt commit" in r.getMessage()]
    assert commits == [f"rlt commit request=a position={start + i} depth=4" for i in (1, 2)]


@pytest.mark.parametrize("ouro", [False, True], ids=["inkling", "ouro"])
def test_block_speculation_entry_boundaries(scheduler_factory, ouro):
    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(
        ouro=ouro, speculate=True, max_model_len=12, additional_config={"rlt_speculative_tokens": 4}
    )
    req = request("recompute", prompt=[1, 2], max_tokens=16)
    req.sampling_params.temperature = 0.75
    req.append_output_token_ids([10, 11, 12, 13, 14, 15, 16])
    scheduler.add_request(req)
    state = scheduler._request_states[req.request_id]
    req.status = RequestStatus.RUNNING

    # Mid-history recompute capped to one token must not open a speculative block.
    mid = scheduler._plan_entry_span(state, budget=1, start=4, pending=None)
    assert mid is not None and not mid.produces_token and mid.speculative_block is None
    # At the recompute tail (start=8, max_model_len=12), width is capped at max_model_len-start-1=3.
    tail = scheduler._plan_entry_span(state, budget=1, start=8, pending=None)
    assert tail is not None and tail.produces_token and tail.speculative_block.token_count == 3
    # Ineligible sampling controls suppress Block until cleared; one slot left caps width to 1.
    req.sampling_params.min_tokens = req.num_output_tokens + 1
    assert (
        scheduler._plan_entry_span(state, budget=1, start=8, pending=None).speculative_block is None
    )
    req.sampling_params.min_tokens, req.sampling_params.watermarking = 0, True
    assert (
        scheduler._plan_entry_span(state, budget=1, start=8, pending=None).speculative_block is None
    )
    req.sampling_params.watermarking = False
    req.append_output_token_ids([17, 18])
    assert (
        scheduler._plan_entry_span(state, budget=1, start=10, pending=None).speculative_block
        is None
    )
