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


def test_ouro_block_waits_for_recompute_tail_before_drafting(scheduler_factory):
    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(
        ouro=True, speculate=True, max_model_len=8, additional_config={"rlt_speculative_tokens": 4}
    )
    req = request("recompute", prompt=[1, 2, 3, 4], max_tokens=8)
    req.append_output_token_ids([43, 44])
    scheduler.add_request(req)
    state = scheduler._request_states[req.request_id]
    req.status = RequestStatus.RUNNING

    mid = scheduler._plan_entry_span(state, budget=1, start=4, pending=None)
    assert mid is not None and not mid.produces_token and mid.speculative_block is None
    tail = scheduler._plan_entry_span(state, budget=1, start=5, pending=None)
    assert tail is not None and tail.produces_token and tail.speculative_block.token_count == 2


@pytest.mark.parametrize("target_tokens", ([43], [7, 43], [7, 8, 43]))
@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("temperature", [0.0, 0.65])
@pytest.mark.parametrize("ouro", [False, True], ids=["inkling", "ouro"])
def test_block_speculation_commits_only_verified_positions(
    scheduler_factory,
    target_tokens,
    async_scheduling,
    temperature,
    ouro,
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


def test_block_speculation_entry_boundaries(scheduler_factory, monkeypatch):
    from vllm import envs
    from vllm.v1.request import RequestStatus

    monkeypatch.setattr(envs, "VLLM_COMPUTE_NANS_IN_LOGITS", True)
    monkeypatch.setattr(envs, "VLLM_RAISE_ON_LOGIT_NANS", True)
    scheduler = scheduler_factory(
        speculate=True, max_model_len=12, additional_config={"rlt_speculative_tokens": 4}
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
    # At the recompute tail (start=8, max_model_len=12), width is capped at max_model_len-start-1=3,
    # and Block stays enabled for greedy and stochastic requests under NaN checks.
    tail = scheduler._plan_entry_span(state, budget=1, start=8, pending=None)
    assert tail is not None and tail.produces_token and tail.speculative_block.token_count == 3
    req.sampling_params.temperature = 0.0
    greedy_tail = scheduler._plan_entry_span(state, budget=1, start=8, pending=None)
    assert greedy_tail is not None and greedy_tail.speculative_block.token_count == 3
    req.sampling_params.temperature = 0.75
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


@pytest.mark.parametrize("shared_kv", [False, True])
def test_single_candidate_stochastic_uses_width2_block_or_falls_back(scheduler_factory, shared_kv):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory(speculate=True, shared_kv=shared_kv)
    req = request("s", max_tokens=8)
    req.sampling_params.temperature = 0.75
    scheduler.add_request(req)
    for _ in range(5):
        complete(scheduler, scheduler.schedule())
    start = req.num_computed_tokens
    if not shared_kv:
        # Eligible stochastic K=1 request reuses the width-2 Block path.
        for offset in (0, 1):
            prelude = scheduler.schedule()
            assert prelude.op is LoopOp.PRELUDE
            assert prelude.spans[0].block_start == start
            assert prelude.spans[0].token_start == start + offset
            complete(scheduler, prelude)
            shallow = scheduler.schedule()
            assert shallow.op is LoopOp.CORE and shallow.spans[0].depth == 0
            assert shallow.spans[0].propose_draft == (offset == 0)
            complete(scheduler, shallow)
            if offset == 0:
                draft = scheduler.schedule()
                assert draft.op is LoopOp.CODA and draft.spans[0].draft_coda
                assert draft.spans[0].block_start == start
                complete(scheduler, draft)
        for depth in (1, 2):
            verify_core = scheduler.schedule()
            assert verify_core.op is LoopOp.CORE
            assert (verify_core.spans[0].token_count, verify_core.spans[0].depth) == (2, depth)
            complete(scheduler, verify_core)
        verify = scheduler.schedule()
        assert verify.op is LoopOp.CODA and verify.spans[0].verifies_block
        result = scheduler.update_from_output(
            verify, LoopModelRunnerOutput(req_ids=["s"], sampled_token_ids=[[7, 8]])
        )
        assert result[0].outputs[0].new_token_ids == [7, 8]
        assert req.num_computed_tokens == start + 2
        return

    # Shared KV disables Block verification; stochastic K=1 falls back to ordinary target sampling.
    prelude = scheduler.schedule()
    assert prelude.op is LoopOp.PRELUDE and prelude.spans[0].block_start is None
    complete(scheduler, prelude)
    for depth in (0, 1, 2):
        core = scheduler.schedule()
        assert core.op is LoopOp.CORE and core.spans[0].depth == depth
        assert not core.spans[0].propose_draft and core.spans[0].block_start is None
        complete(scheduler, core)
    target = scheduler.schedule()
    assert target.op is LoopOp.CODA and target.spans[0].sample and not target.spans[0].draft_coda
    assert complete(scheduler, target)[0].outputs[0].new_token_ids == [42]


def test_ouro_async_block_waits_for_prefill_and_traces_every_commit(scheduler_factory, caplog):
    from vllm_rlt.core import scheduler as scheduler_mod
    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory(
        async_scheduling=True,
        ouro=True,
        speculate=True,
        additional_config={"rlt_speculative_tokens": 2, "rlt_trace_steps": True},
    )
    decoder = request("a", max_tokens=8, stop_token_ids=[8], return_exit_depths=True)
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
        result = scheduler.update_from_output(
            verify, LoopModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[7, 8, 43]])
        )
    final = result[0].outputs[0]
    assert final.new_token_ids == [7, 8]
    assert final.exit_depths == [4, 4, 4]
    assert final.kv_transfer_params is None
    commits = [r.getMessage() for r in caplog.records if "rlt commit" in r.getMessage()]
    assert commits == [f"rlt commit request=a position={start + i} depth=4" for i in (1, 2)]


def test_ouro_block_keeps_non_final_chunked_prefill_lookahead_and_holds_decode(scheduler_factory):
    from vllm_rlt.config import LoopRuntimeConfig

    additional = {"rlt_self_speculation": True, "rlt_speculative_tokens": 4}
    cli_options = LoopRuntimeConfig.from_additional_config(additional)
    scheduler = scheduler_factory(
        async_scheduling=True,
        ouro=True,
        speculate=True,
        prefill_lookahead=cli_options.async_prefill_lookahead,
        max_num_batched_tokens=4,
        additional_config=additional,
    )
    req = request("p12", prompt=list(range(12)), max_tokens=16)
    scheduler.add_request(req)

    chunk0 = [scheduler.schedule() for _ in range(4)]
    assert [(p.spans[0].token_start, p.spans[0].depth) for p in chunk0] == [
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
    ]
    # Fifth dispatch immediately pipelines chunk 1 at position 4 while chunk 0 receipt is pending.
    chunk1_d0 = scheduler.schedule()
    assert len(chunk1_d0.spans) == 1
    assert (chunk1_d0.spans[0].token_start, chunk1_d0.spans[0].token_count) == (4, 4)
    assert chunk1_d0.spans[0].prefill and chunk1_d0.spans[0].depth == 0
    for plan in chunk0:
        complete(scheduler, plan)

    chunk1_rest = [scheduler.schedule() for _ in range(3)]
    chunk2_d0 = scheduler.schedule()
    assert (chunk2_d0.spans[0].token_start, chunk2_d0.spans[0].token_count) == (8, 4)
    for plan in (chunk1_d0, *chunk1_rest):
        complete(scheduler, plan)

    chunk2_rest = [scheduler.schedule() for _ in range(3)]
    assert chunk2_rest[-1].spans[0].sample
    # Final prefill chunk waits before starting decode speculation.
    assert not scheduler.schedule().spans
    for plan in (chunk2_d0, *chunk2_rest):
        complete(scheduler, plan)

    # max_num_batched_tokens=4 caps block width to 4 (3 drafts + 1 bonus + 3 verify passes).
    pending = [scheduler.schedule() for _ in range(6)]
    verify = scheduler.schedule()
    assert verify.spans[0].verifies_block and verify.spans[0].sample
    assert verify.spans[0].token_count == 4
    # Cross-token decode lookahead still waits for block verification.
    assert not scheduler.schedule().spans
    for plan in pending:
        complete(scheduler, plan)


def test_ouro_block_keeps_packed_cross_depth_decode_and_excludes_spec_work(
    batch_scheduler_factory,
):
    from types import SimpleNamespace

    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from tests.plugin._scheduler_helpers import CORE, seed
    from vllm_rlt.config import supports_packed_cross_depth_decode

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="OuroForCausalLM",
            hf_text_config=SimpleNamespace(model_type="ouro", total_ut_steps=4),
        ),
        parallel_config=SimpleNamespace(
            world_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        attention_config=SimpleNamespace(
            backend=AttentionBackendEnum.TRITON_ATTN, backend_per_kind={}
        ),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        kv_transfer_config=None,
        lora_config=None,
        speculative_config=None,
        additional_config={"rlt_self_speculation": True, "rlt_speculative_tokens": 4},
    )
    assert supports_packed_cross_depth_decode(cfg)

    scheduler = batch_scheduler_factory(
        async_scheduling=True,
        ouro=True,
        speculate=True,
        additional_config={"rlt_speculative_tokens": 4},
        tokens=32,
        slots=8,
    )
    scheduler._packed_cross_depth_decode = True

    for idx in range(3):
        seed(scheduler, f"adapt-{idx}", CORE, depth=idx, decode=True, threshold=0.5)

    packed = scheduler.schedule()
    assert {(s.request_id, s.depth) for s in packed.spans} == {
        ("adapt-0", 0),
        ("adapt-1", 1),
        ("adapt-2", 2),
    }

    # Re-create with active Block draft entry (unplanned fixed-4 decode) and Block verify span.
    scheduler2 = batch_scheduler_factory(
        async_scheduling=True,
        ouro=True,
        speculate=True,
        additional_config={"rlt_speculative_tokens": 4},
        tokens=32,
        slots=8,
    )
    scheduler2._packed_cross_depth_decode = True
    for idx in range(3):
        seed(scheduler2, f"adapt-{idx}", CORE, depth=idx, decode=True, threshold=0.5)
    # Unplanned fixed-4 decode entry that will start a speculative block at depth 0.
    draft_req = request("spec-entry", loops=4, max_tokens=16)
    draft_req.num_computed_tokens = draft_req.num_prompt_tokens
    draft_req.append_output_token_ids(42)
    draft_req.status = scheduler2._request_states["adapt-0"].request.status
    scheduler2.add_request(draft_req)
    # Active multi-token Block verification span at depth 1.
    verify_state = seed(scheduler2, "spec-verify", CORE, 1, depth=1, decode=True, loops=4)
    verify_work = next(iter(verify_state.spans.values()))
    assert verify_work.speculative_block is not None
    verify_work.token_count = verify_work.speculative_block.token_count

    packed2 = scheduler2.schedule()
    assert {(s.request_id, s.depth) for s in packed2.spans} == {
        ("adapt-0", 0),
        ("adapt-1", 1),
        ("adapt-2", 2),
    }
    assert all(s.block_start is None and not s.propose_draft for s in packed2.spans)
