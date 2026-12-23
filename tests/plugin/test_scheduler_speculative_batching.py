"""Operation-driven scheduler regressions with real KV reservations."""

from collections import deque
from dataclasses import replace

import pytest

from tests.plugin._scheduler_helpers import CODA, CORE, PRE, complete, dispatch, request, seed, view
from vllm_rlt.core.batch_builder import LoopBatchBuilder
from vllm_rlt.core.scheduling_policy import ScheduleOp as Op


@pytest.mark.parametrize(
    ("stage", "size", "priority", "prefill", "winner"),
    [
        (CORE, 3, 0, False, Op.CORE_BEST_EFFORT),
        (PRE, 3, 0, False, Op.PRELUDE_SUBMIT),
        (CORE, 3, 1, False, Op.CODA_SUBMIT),
        (PRE, 3, 0, True, Op.CODA_SUBMIT),
        (CORE, 1, 0, False, Op.CODA_SUBMIT),
    ],
)
def test_block_fallback_chooses_largest_decode_batch_at_same_priority(
    batch_scheduler_factory, stage, size, priority, prefill, winner
):
    s = batch_scheduler_factory(
        speculate=True, policy="priority", additional_config={"rlt_speculative_tokens": 4}
    )
    coda = seed(s, "coda", CODA, depth=2, decode=True, max_tokens=12)
    verify = next(iter(coda.spans.values()))
    verify.token_count = verify.speculative_block.token_count
    for i in range(size):
        seed(
            s,
            f"peer-{i}",
            stage,
            depth=1 if stage is CORE else 0,
            decode=not prefill,
            priority=priority,
            max_tokens=12,
        )
    plan = dispatch(s, winner)
    assert len(plan.spans) == (1 if winner is Op.CODA_SUBMIT else size)


@pytest.mark.parametrize(
    ("prelude_rows", "core_rows", "core_priority", "coda_ready", "second"),
    [
        (8, 6, 0, False, Op.PRELUDE_SUBMIT),
        (7, 6, 0, False, Op.CORE_BEST_EFFORT),
        (8, 8, 0, False, Op.CORE_BEST_EFFORT),
        (8, 6, 0, True, Op.CORE_BEST_EFFORT),
        (8, 6, -1, False, Op.CORE_BEST_EFFORT),
    ],
)
def test_block_prefill_fallback_order(
    batch_scheduler_factory, prelude_rows, core_rows, core_priority, coda_ready, second
):
    s = batch_scheduler_factory(
        tokens=8, speculate=True, policy="priority", additional_config={"rlt_speculative_tokens": 4}
    )
    seed(s, "prompt", PRE, prelude_rows)
    seed(s, "core", CORE, core_rows, depth=1, priority=core_priority)
    if coda_ready:
        seed(s, "coda", CODA, depth=2)
    order = LoopBatchBuilder(s, view(s), s._prefill_capacity()).fallback_order()
    assert order[:2] == (Op.CODA_SUBMIT, second)


def test_staggered_spec4_c16_verifies_as_one_cohort(batch_scheduler_factory):
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    scheduler = batch_scheduler_factory(
        tokens=1024,
        speculate=True,
        async_scheduling=True,
        additional_config={"rlt_speculative_tokens": 4},
    )
    scheduler.max_model_len = 256
    scheduler._kv_cache_manager = KVCacheManager(
        replace(scheduler._kv_cache_manager.kv_cache_config, num_blocks=1024),
        scheduler.max_model_len,
        4,
        4,
        enable_caching=False,
    )
    requests = [request(str(index), prompt=[1] * 128, max_tokens=64) for index in range(16)]
    for index, req in enumerate(requests):
        req.arrival_time = float(index)
    waves = (requests[:6], requests[6:11], requests[11:])
    pending = deque()
    verified = set()
    for tick in range(2048):
        if tick < len(waves):
            for req in waves[tick]:
                scheduler.add_request(req)
        if scheduler.has_requests():
            plan = scheduler.schedule()
            pending.append(plan)
            if plan.op is CODA and plan.spans[0].verifies_block:
                verified.add((plan.spans[0].token_count, len(plan.spans)))
        if pending and (len(pending) == 2 or not scheduler.has_requests()):
            complete(scheduler, pending.popleft())
        if not pending and not scheduler.has_requests():
            break
    assert not pending and not scheduler.has_requests()
    assert all(list(req.output_token_ids) == [42] * 64 for req in requests)
    assert verified == {(width, 16) for width in (5, 4, 3, 2)}


@pytest.mark.parametrize("spec_tokens", [1, 4])
def test_c15_draft_coda_saving_and_sampler_isolation(batch_scheduler_factory, spec_tokens):
    s = batch_scheduler_factory(
        speculate=True, additional_config={"rlt_speculative_tokens": spec_tokens}
    )
    target = seed(s, "target", CODA, decode=True, depth=2, max_tokens=12)
    draft = seed(s, "draft", CODA, decode=True, max_tokens=12)
    source = seed(s, "proposal", CORE, decode=True, max_tokens=12)
    wd = next(iter(draft.spans.values()))
    wd.draft_coda = True
    wt = next(iter(target.spans.values()))
    if wt.speculative_block:
        wt.token_count = wt.speculative_block.token_count
    q = view(s)
    assert [i.request_id for items in q.exits_by_coda.values() for i in items] == ["proposal"]
    assert len(q.coda_by_key) == 2
    plan = dispatch(s, Op.CORE_FOR_CODA_MERGE)
    assert plan.spans[0].propose_draft and plan.spans[0].request_id == source.request.request_id
    complete(s, plan)
    pair = dispatch(s, Op.CODA_SUBMIT)
    assert {i.request_id for i in pair.spans} == {"proposal", "draft"}
    assert all(i.draft_coda and not i.sample for i in pair.spans)
    step = dispatch(s, Op.CODA_SUBMIT)
    assert {i.request_id for i in step.spans} == {"target"}


@pytest.mark.parametrize("token", [42, 99], ids=["retain", "rollback"])
def test_c18_pipeline_only_packs_its_own_tentative_successor(batch_scheduler_factory, token):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    s = batch_scheduler_factory(async_scheduling=True, speculate=True, pipeline=True)
    s.add_request(request("a", max_tokens=5))
    for _ in range(7):
        complete(s, s.schedule())
    draft = s.schedule()
    assert draft.spans[0].draft_coda
    s.update_from_output(
        draft,
        LoopModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[]], draft_tokens={"a": token}),
    )
    successor = dispatch(s, Op.PRELUDE_SUBMIT)
    assert successor.spans[0].input_token == token
    complete(s, successor)
    pair = dispatch(s, Op.CORE_BEST_EFFORT)
    assert [(i.token_start, i.depth) for i in pair.spans] == [(3, 1), (4, 0)]
    complete(s, pair)
    while (plan := s.schedule()).op is CORE:
        complete(s, plan)
    assert plan.op is CODA and len(plan.spans) == 1
    complete(s, plan)
    following = s.schedule()
    if token == 99:
        assert following.discarded_states == {"a": (4,)}
        assert following.op is PRE and following.spans[0].input_token is None
    else:
        assert not following.discarded_states and following.op in (CORE, CODA)


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("verified", [[10], [10, 11, 12, 13, 14]])
def test_spec4_verdict_only_commits_verified_prefix(
    batch_scheduler_factory, async_scheduling, verified
):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    s = batch_scheduler_factory(
        async_scheduling=async_scheduling,
        speculate=True,
        additional_config={"rlt_speculative_tokens": 4},
    )
    s.add_request(req := request("block", loops=3, max_tokens=10))
    for _ in range(5):
        complete(s, s.schedule())
    start = req.num_computed_tokens
    pending = []
    for offset in range(5):
        ops = (PRE, CORE, CODA) if offset < 4 else (PRE, CORE)
        for op in ops:
            if op is CORE:
                assert sum(len(items) for items in view(s).exits_by_coda.values()) == int(
                    offset < 4
                )
            plan = s.schedule()
            assert plan.op is op
            (span,) = plan.spans
            assert (span.token_start, span.block_start) == (start + offset, start)
            assert span.propose_draft == (op is CORE and offset < 4)
            assert span.draft_coda == (op is CODA)
            if async_scheduling:
                pending.append(plan)
            else:
                complete(s, plan)
    for depth in (1, 2):
        plan = s.schedule()
        assert plan.op is CORE and plan.spans[0].depth == depth and plan.spans[0].token_count == 5
        if async_scheduling:
            pending.append(plan)
        else:
            complete(s, plan)
    verdict = s.schedule()
    assert verdict.op is CODA and verdict.spans[0].verifies_block
    assert not s.schedule().spans
    for plan in pending:
        complete(s, plan)
    result = s.update_from_output(
        verdict,
        LoopModelRunnerOutput(
            req_ids=["block"],
            sampled_token_ids=[verified],
        ),
    )
    assert result[0].outputs[0].new_token_ids == verified
    assert len(view(s).prelude.ordered_work) == 1 and not view(s).ready_core_work
    assert s.schedule().spans[0].token_start == start + len(verified)


@pytest.mark.parametrize("op", [CORE, CODA])
def test_spec4_width_and_core_terminal_variant_isolation(batch_scheduler_factory, op):
    s = batch_scheduler_factory(
        slots=2, speculate=True, additional_config={"rlt_speculative_tokens": 4}
    )
    s.max_num_active_seqs = 5
    for name, loops, max_tokens in [
        ("short", 3, 4),
        ("terminal", 2, 12),
        ("wide-a", 3, 12),
        ("wide-b", 3, 12),
    ]:
        depth = 1 if op is CORE else loops - 1
        state = seed(s, name, op, depth=depth, decode=True, loops=loops, max_tokens=max_tokens)
        w = next(iter(state.spans.values()))
        w.token_count = w.speculative_block.token_count
    if op is CORE:
        # A full class behind the head wins. Both width-five CORE rows continue.
        step = dispatch(s, Op.SAME_DEPTH_CORE_FULL)
        assert set(step.num_scheduled_tokens) == {"wide-a", "wide-b"}
        assert all(i.token_count == 5 and not i.last_core for i in step.spans)
    else:
        wide = dispatch(s, Op.CODA_SUBMIT)
        assert wide.num_scheduled_tokens == {"terminal": 5, "wide-a": 5}
        assert dispatch(s, Op.CODA_SUBMIT).num_scheduled_tokens == {"wide-b": 5}
        assert dispatch(s, Op.CODA_SUBMIT).num_scheduled_tokens == {"short": 3}
