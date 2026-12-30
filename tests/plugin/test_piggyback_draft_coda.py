"""Core invariant tests for opt-in Piggyback Draft CODA."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from tests.plugin._runner_helpers import _make_runner
from tests.plugin._scheduler_helpers import CODA, CORE, request, seed
from tests.plugin.test_ordinary_inputs import _ordinary_state
from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.core.loop_types import LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution

PB_CFG = {"rlt_self_speculation": True, "rlt_piggyback_draft_coda": True}


def _pb_runner():
    r = _make_runner()
    r.__dict__.update(
        _piggyback_draft_coda=True,
        _early_uva_release=True,
        _trace_steps=False,
        _loop_cudagraph_manager=None,
        _pending_loop_output=None,
        pcp_manager=None,
        ubatch_runner=None,
        speculator=None,
        fast_prefill=None,
        dcp_size=1,
        model=SimpleNamespace(),
        parallel_config=SimpleNamespace(world_size=1, tensor_parallel_size=1),
        model_config=SimpleNamespace(rswa_window=None),
        model_state=SimpleNamespace(num_new_sampled_tokens_per_step=1),
        block_tables=SimpleNamespace(cp_size=1, num_kv_cache_groups=2),
        req_states=SimpleNamespace(num_computed_tokens_np=np.array([5, 6], dtype=np.int32)),
        _block_draft_token_ids=torch.full((4, 2), -1, dtype=torch.int32),
    )
    return r


def _drive(s, *, accept: bool, max_steps: int = 500, on_plan=None):
    bq: deque = deque()
    plans, empties, decode, n = [], 0, False, len(s._request_states)
    for _ in range(max_steps):
        if not s.has_requests() and not bq:
            break
        out = s.schedule()
        if out.spans:
            plans.append(out)
            decode |= not any(sp.prefill for sp in out.spans)
            if on_plan is not None:
                on_plan(out, len(plans))
            bq.appendleft(out)
            if len(bq) < 2:
                continue
        else:
            if decode and len(s._request_states) == n:
                empties += all(
                    st.request.num_output_tokens < st.request.max_tokens - 2
                    for st in s._request_states.values()
                )
            if not bq:
                break
        done = bq.pop()
        if done.op is not CODA:
            s.update_from_output(done, EMPTY_MODEL_RUNNER_OUTPUT)
            continue
        toks = [
            [] if not sp.sample else ([42, 43][: 2 if accept else 1] if sp.verifies_block else [42])
            for sp in done.spans
        ]
        s.update_from_output(done, ModelRunnerOutput([sp.request_id for sp in done.spans], toks))
    assert not bq and not s.has_requests()
    return plans, empties


@pytest.mark.parametrize("accept", [True, False])
def test_piggyback_async_cycle(scheduler_factory, accept):
    from vllm_rlt.core.state import _SpeculativeBlock

    assert LoopRuntimeConfig.from_additional_config(PB_CFG).block_speculation
    with pytest.raises(ValueError):
        LoopRuntimeConfig.from_additional_config({"rlt_piggyback_draft_coda": True})

    s = scheduler_factory(
        async_scheduling=True,
        max_num_seqs=16,
        max_num_batched_tokens=128,
        max_model_len=128,
        num_kv_blocks=256,
        additional_config=PB_CFG,
    )
    for i, d in enumerate((1, 2, 3, 3)):
        s.add_request(request(f"r{i}", d, prompt=[1, 2, 3], max_tokens=16))
    plans, empties = _drive(s, accept=accept)
    ops = []
    for p in plans:
        if any(sp.prefill for sp in p.spans):
            continue
        if p.op is CODA:
            assert not all(sp.draft_coda for sp in p.spans)
            tag = "mix" if any(sp.draft_coda for sp in p.spans) else "tgt"
            ops.append("ver" if any(sp.verifies_block for sp in p.spans) else tag)
        elif p.op is CORE:
            tag = "vc" if all(sp.verifies_block for sp in p.spans) else "c"
            ops.append(f"{tag}{p.spans[0].depth}")
        else:
            ops.append(f"pre{len(p.spans)}")
    assert "mix" in ops and "vc1 -> vc2 -> ver -> tgt -> pre4" in " -> ".join(ops) and empties == 0
    if not accept:
        return
    # Mixed (1, 2, 3): depth-2 in-flight verify CODA must not stall depth-3 CORE(2).
    s2 = scheduler_factory(
        async_scheduling=True, max_num_seqs=8, max_model_len=64, additional_config=PB_CFG
    )
    seed(s2, "t0", CODA, decode=True, loops=1, prompt=[1, 2, 3], max_tokens=16)
    st2 = seed(s2, "d2", CODA, decode=True, loops=2, prompt=[1, 2, 3], max_tokens=16)
    st3 = seed(s2, "d3", CORE, depth=2, decode=True, loops=3, prompt=[1, 2, 3], max_tokens=16)
    w2, w3 = next(iter(st2.spans.values())), next(iter(st3.spans.values()))
    w2.token_count = w3.token_count = 2
    w2.speculative_block = _SpeculativeBlock(w2.token_start, 2)
    w3.speculative_block = _SpeculativeBlock(w3.token_start, 2)
    w2.next_op, w2.completed_depth = None, 1
    assert [sp.request_id for sp in s2.schedule().spans] == ["d3"]
    w2.next_op, w2.next_depth, w3.next_op, w3.next_depth = CODA, 0, CORE, 2
    assert [sp.request_id for sp in s2.schedule().spans] == ["d3"]


def test_piggyback_boundaries(scheduler_factory):
    # Tight KV falls back; no 1-loop bus skips snapshots; max_model_len rejects 1-slot tail.
    s = scheduler_factory(
        async_scheduling=True,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        max_model_len=10,
        block_size=4,
        num_kv_blocks=3,
        additional_config=PB_CFG,
    )
    seed(s, "t0", CODA, decode=True, loops=1, prompt=[1, 2, 3], max_tokens=8)
    d1 = seed(s, "d1", CORE, depth=1, decode=True, loops=3, prompt=[1, 2, 3], max_tokens=8)
    next(iter(d1.spans.values())).draft_eligible = True
    assert [sp.request_id for sp in s.schedule().spans] == ["t0"]

    s_nb = scheduler_factory(async_scheduling=True, max_model_len=64, additional_config=PB_CFG)
    for i, d in enumerate((2, 3, 3)):
        s_nb.add_request(request(f"nb{i}", d, prompt=[1, 2, 3], max_tokens=8))
    plans, _ = _drive(s_nb, accept=True)
    assert not any(
        sp.propose_draft or sp.draft_coda or sp.verifies_block for p in plans for sp in p.spans
    )

    s2 = scheduler_factory(async_scheduling=True, max_model_len=10, additional_config=PB_CFG)
    seed(s2, "t0", CODA, decode=True, loops=1, prompt=[1, 2], max_tokens=8)
    edge = seed(s2, "e", CORE, depth=0, decode=True, loops=3, prompt=[1] * 8, max_tokens=10)
    assert not s2._proposes_draft(edge.request, next(iter(edge.spans.values())))

    # Baseline K4 mid-replay span (start + 1 < num_tokens) must not speculate.
    k4 = {"rlt_self_speculation": True, "rlt_speculative_tokens": 4}
    s_k4 = scheduler_factory(async_scheduling=True, max_model_len=16, additional_config=k4)
    mid = request("mid", loops=3, prompt=[1, 2, 3, 4], max_tokens=16)
    s_k4.add_request(mid)
    mid.append_output_token_ids([11, 12, 13, 14])
    mid.num_computed_tokens, mid.status = mid.num_prompt_tokens, RequestStatus.RUNNING
    assert s_k4._plan_entry_span(s_k4._request_states["mid"], 1, 4, None).speculative_block is None

    # Equal-size Verify CORE beats Target CODA under piggyback fallback ordering,
    # and stochastic requests fall back to ordinary decode without standalone blocks.
    from vllm_rlt.core.state import _SpeculativeBlock

    s3 = scheduler_factory(async_scheduling=True, max_model_len=32, additional_config=PB_CFG)
    seed(s3, "t0", CODA, decode=True, loops=1, prompt=[1, 2, 3], max_tokens=16)
    st_v = seed(s3, "v1", CORE, depth=2, decode=True, loops=3, prompt=[1, 2, 3], max_tokens=16)
    wv = next(iter(st_v.spans.values()))
    wv.token_count = 2
    wv.speculative_block = _SpeculativeBlock(wv.token_start, 2)
    assert [sp.request_id for sp in s3.schedule().spans] == ["v1"]

    stoch = request("stoch", loops=3, prompt=[1, 2, 3], max_tokens=16)
    stoch.sampling_params.temperature = 0.7
    s3.add_request(stoch)
    stoch.append_output_token_ids([11])
    stoch.num_computed_tokens, stoch.status = stoch.num_prompt_tokens, RequestStatus.RUNNING
    assert s3._plan_entry_span(s3._request_states["stoch"], 1, 3, None).speculative_block is None


def test_piggyback_worker_and_snapshots(monkeypatch):
    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.models.inkling2.model import LoopInklingForConditionalGeneration
    from vllm_rlt.worker.speculative import mask_draft_samples, store_mixed_block_drafts

    runner = _pb_runner()
    spans = (
        LoopSpan("t0", 5, 1, 0, sample=True),
        LoopSpan("d1", 6, 1, 0, draft_coda=True, block_start=6, explicit_position=True),
    )
    step = LoopExecution(CODA, spans, {}, {}, None)
    step.explicit_positions, step.ordered_spans = True, spans
    batch = SimpleNamespace(idx_mapping=torch.tensor([1, 3], dtype=torch.int32))
    store_mixed_block_drafts(runner, step, batch, torch.tensor([[101], [202]], dtype=torch.int32))
    assert runner._block_draft_token_ids[3, 0].item() == 202
    assert mask_draft_samples(step, torch.tensor([1, 1], dtype=torch.int32)).tolist() == [1, 0]

    c_spans = (LoopSpan("r0", 4, 1, 0, last_core=True), LoopSpan("r1", 4, 1, 0, propose_draft=True))
    drafts: dict[str, dict[int, object]] = {}
    cstep = LoopExecution(CORE, c_spans, {}, drafts, None)
    cstep.ordered_spans = c_spans
    stack, pre, inp = torch.ones(2, 2, 3), torch.ones(2, 3), torch.full((2, 2, 3), 2.0)
    LoopInklingForConditionalGeneration._store_propose_drafts(cstep, stack, pre, inp, 1, 1)
    stack.zero_(), pre.zero_(), inp.zero_()
    assert drafts["r1"][4].inputs.sum().item() == 12.0
    LoopInklingForConditionalGeneration._drop_unused_draft_states(cstep, (LoopSpan("r1", 4, 1, 1),))
    assert 4 not in drafts["r1"]

    # Prefill + CORE merge groups: terminal merges to 1 group, all-continuing splits to 2.
    runner.model = SimpleNamespace(rlt_loop_ops=True, rlt_partition_core_variants=True)
    runner.vllm_config = SimpleNamespace(kv_transfer_config=None, lora_config=None)
    runner._draft_states, runner._loop_states, runner._prefill_pipeline = {}, {}, True
    monkeypatch.setattr(
        runner, "_supports_input_layout", lambda sp, *, allow_drafts=False: allow_drafts
    )
    subs = []
    monkeypatch.setattr(runner, "_submit_forward", subs.append)
    p0, d1 = LoopSpan("p0", 0, 8, 0, prefill=True), LoopSpan("d1", 10, 1, 0, propose_draft=True)
    runner.execute_model(
        LoopSchedulerOutput.for_step(CORE, (LoopSpan("t0", 10, 1, 0, last_core=True), d1, p0))
    )
    runner.sample_tokens(None)
    runner.execute_model(LoopSchedulerOutput.for_step(CORE, (d1, p0)))
    assert [tuple(o.num_scheduled_tokens) for o in subs] == [("t0", "d1", "p0"), ("d1",), ("p0",)]


def test_piggyback_caches_running_count_and_refreshes_on_admission_and_preemption(
    scheduler_factory, monkeypatch
):
    from vllm_rlt.core import scheduler as scheduler_mod

    s = scheduler_factory(
        async_scheduling=True,
        max_num_seqs=64,
        max_num_batched_tokens=64,
        max_model_len=64,
        num_kv_blocks=256,
        additional_config=PB_CFG,
    )
    seed(s, "d1", CORE, depth=0, decode=True, loops=1, prompt=[1, 2], max_tokens=16)
    for i in range(15):
        seed(s, f"deep-{i}", CORE, depth=0, decode=True, loops=3, prompt=[1, 2], max_tokens=16)

    scans = 0
    orig_counts = scheduler_mod.LoopScheduler.get_request_counts

    def counted_counts(self):
        nonlocal scans
        scans += 1
        return orig_counts(self)

    monkeypatch.setattr(scheduler_mod.LoopScheduler, "get_request_counts", counted_counts)
    monkeypatch.setattr(
        scheduler_mod.LoopScheduler,
        "_has_active_speculative_block",
        lambda self: (_ for _ in ()).throw(
            AssertionError("active-block scan must be skipped above PIGGYBACK_MAX_ACTIVE_SEQS")
        ),
    )
    plan = s.schedule()
    assert len(plan.spans) == 16
    assert not any(sp.propose_draft for sp in plan.spans)
    assert scans == 1
    assert s._cached_num_running is None

    # Below PIGGYBACK_MAX_ACTIVE_SEQS, dispatches with no draft-eligible work also skip the scan.
    s3 = scheduler_factory(
        async_scheduling=True,
        max_num_seqs=16,
        max_num_batched_tokens=64,
        max_model_len=64,
        num_kv_blocks=64,
        additional_config=PB_CFG,
    )
    for i in range(4):
        seed(s3, f"u-{i}", CORE, depth=0, decode=True, loops=3, prompt=[1, 2], max_tokens=16)
    s3.add_request(request("w0", loops=3, prompt=[1, 2], max_tokens=16))
    plan3 = s3.schedule()
    assert [sp.request_id for sp in plan3.spans] == ["w0"]
    plan4 = s3.schedule()
    assert len(plan4.spans) == 5
    assert not any(sp.propose_draft for sp in plan4.spans)

    # Admission and preemption update the cached running count mid-pass.
    s2 = scheduler_factory(
        async_scheduling=True,
        max_num_seqs=8,
        max_num_batched_tokens=64,
        max_model_len=64,
        num_kv_blocks=64,
        additional_config=PB_CFG,
    )
    running = seed(s2, "r0", CORE, depth=0, decode=True, loops=3, prompt=[1, 2], max_tokens=16)
    waiter = request("w1", loops=3, prompt=[1, 2], max_tokens=16)
    s2.add_request(waiter)
    s2._refresh_num_running()
    try:
        assert s2._num_running_requests() == 1
        assert s2._reserve_span(s2._request_states["w1"], 2, [], allow_preemption=False) is not None
        assert s2._num_running_requests() == 2
        s2._preempt_request(running)
        assert s2._num_running_requests() == 1
    finally:
        s2._cached_num_running = None


def test_piggyback_skips_draft_logits_cache_and_profiles_greedy_workspace(monkeypatch):
    import numpy as np
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.worker import model_runner as mr_mod
    from vllm_rlt.worker import speculative

    allocations = []
    monkeypatch.setattr(
        mr_mod,
        "DraftLogitsCache",
        lambda *args, **kwargs: allocations.append((args, kwargs)) or SimpleNamespace(values=None),
    )
    monkeypatch.setattr(GPUModelRunner, "profile_run", lambda self, randomize_inputs=False: None)

    pb_runner = _make_runner()
    pb_runner._piggyback_draft_coda = True
    pb_runner._block_draft_slots = 1
    pb_runner._block_draft_logits = None
    pb_runner.vocab_size = 16
    pb_runner.device = torch.device("cpu")
    pb_runner.profile_run()
    assert pb_runner._block_draft_logits is None
    assert not allocations

    stoch_runner = _make_runner()
    stoch_runner._piggyback_draft_coda = False
    stoch_runner._block_draft_slots = 4
    stoch_runner._block_draft_logits = None
    stoch_runner.vocab_size = 16
    stoch_runner.device = torch.device("cpu")
    stoch_runner.profile_run()
    assert stoch_runner._block_draft_logits is not None
    assert len(allocations) == 1

    # profile_block_verification profiles greedy verification when _block_draft_logits is None.
    greedy_calls = []
    monkeypatch.setattr(
        speculative.InputBatch,
        "make_dummy",
        staticmethod(
            lambda reqs, rows, bufs: SimpleNamespace(
                num_reqs=reqs,
                num_tokens=rows,
                idx_mapping=torch.arange(reqs, dtype=torch.int32),
                idx_mapping_np=np.arange(reqs, dtype=np.int32),
                query_start_loc=torch.arange(0, rows + 1, rows // reqs, dtype=torch.int32),
            )
        ),
    )
    orig_verify = speculative._verify_greedy_block

    def record_greedy(runner, batch, logits, offsets, width, lengths):
        greedy_calls.append((batch.num_reqs, width))
        return orig_verify(runner, batch, logits, offsets, width, lengths)

    monkeypatch.setattr(speculative, "_verify_greedy_block", record_greedy)
    monkeypatch.setattr(
        speculative,
        "_sample_block_targets",
        lambda *args, **kwargs: pytest.fail("greedy piggyback should not profile stochastic path"),
    )
    pb_runner.sampler = SimpleNamespace(compute_nans=False)
    pb_runner.model_state = SimpleNamespace(compute_sample_logits=lambda h: h.clone())
    pb_runner.masked_token_ids = None
    pb_runner._block_draft_token_ids = torch.zeros((8, 1), dtype=torch.long)
    pb_runner.max_num_reqs = 8
    pb_runner.max_num_tokens = 32
    pb_runner.input_buffers = None
    pb_runner.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_scheduled_tokens=32, max_num_active_seqs=8)
    )
    speculative.profile_block_verification(pb_runner, torch.ones((1, 16)))
    assert greedy_calls == [(8, 2)]


def test_piggyback_input_builder_fast_paths():
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor as Desc

    from vllm_rlt.worker.input_batch import LoopInputBuilder
    from vllm_rlt.worker.loop_execution import PreparedBatch, loop_execution
    from vllm_rlt.worker.speculative import mask_draft_samples, store_mixed_block_drafts

    builder, runner = LoopInputBuilder(self_speculation=True), _pb_runner()
    out = SimpleNamespace(has_structured_output_requests=False)

    def run(step, state, desc):
        tok = loop_execution.set(step)
        try:
            return builder.prepare_inputs(runner, out, state, desc, 0)
        finally:
            loop_execution.reset(tok)

    desc = Desc(cg_mode=CUDAGraphMode.FULL, num_tokens=2, num_reqs=2)
    cached = SimpleNamespace(
        req_ids=["d1", "t0"], idx_mapping=torch.tensor([3, 1], dtype=torch.int32)
    )
    unpacked, calls = [], []
    prepared = PreparedBatch(
        (("d1", 1, 6, 1, False), ("t0", 0, 5, 1, False)), desc, cached, keep_model_state=True
    )
    prepared.packed_state = SimpleNamespace(unpack=lambda: unpacked.append(True))
    builder.prepared_batch = prepared
    spans = (
        LoopSpan("t0", 5, 1, 0, sample=True),
        LoopSpan("d1", 6, 1, 0, draft_coda=True, block_start=6, explicit_position=True),
    )
    step = LoopExecution(CODA, spans, {}, {}, None)
    step.explicit_positions = step.mixed_block_coda = True
    assert run(step, _ordinary_state(slots=(0, 1), req_ids=("t0", "d1")), desc) is cached
    assert unpacked == [True] and prepared.packed_state is None
    assert [sp.request_id for sp in step.ordered_spans] == ["d1", "t0"]
    store_mixed_block_drafts(runner, step, cached, torch.tensor([[202], [101]], dtype=torch.int32))
    assert runner._block_draft_token_ids[3, 0].item() == 202
    assert mask_draft_samples(step, torch.tensor([1, 1], dtype=torch.int32)).tolist() == [0, 1]

    # Verify block CORE uses SingleLogitInputBuilder with prepare_decode_slots=False.
    def fake_prepare(*_, **kw):
        calls.append(kw)
        return SimpleNamespace(req_ids=["d1"], input_ids=torch.zeros(2, dtype=torch.int32))

    builder.single_logit_builder = SimpleNamespace(prepare=fake_prepare)
    v_step = LoopExecution(
        CORE, (LoopSpan("d1", 6, 2, 1, block_start=6, explicit_position=True),), {}, {}, None
    )
    v_step.explicit_positions = v_step.is_uniform_decode = True
    v_state = _ordinary_state(slots=(1,), counts=(2,), req_ids=("d1",))
    run(v_step, v_state, Desc(CUDAGraphMode.FULL, 2, 1))
    assert len(calls) == 1 and calls[0]["prepare_decode_slots"] is False


def test_piggyback_prefill_deferral_preserves_waiting_aging(scheduler_config_factory):
    from vllm_rlt.core.async_scheduler import LoopAsyncScheduler

    cfg, kv_cfg = scheduler_config_factory(
        async_scheduling=True,
        max_num_seqs=3,
        max_model_len=256,
        num_kv_blocks=256,
        additional_config=PB_CFG,
    )
    cfg.scheduler_config.max_num_scheduled_tokens = 2
    s = LoopAsyncScheduler(cfg, kv_cfg, None, 4, 4)
    for rid, d in (("r0", 1), ("r1", 3)):
        s.add_request(request(rid, d, prompt=[1, 2, 3], max_tokens=48))
    added, admitted, deferred = [], [], False

    def on_plan(out, idx: int) -> None:
        nonlocal deferred
        if not added and out.op is CODA and any(sp.draft_coda for sp in out.spans):
            s.add_request(request("waiter", 3, prompt=[7] * 32, max_tokens=4))
            added.append(idx)
        elif added and not admitted:
            if any(sp.request_id == "waiter" for sp in out.spans):
                assert not s._has_active_speculative_block()
                admitted.append(idx)
            elif s._has_active_speculative_block():
                deferred = True
                assert s._request_states["waiter"].ready_since_dispatch is not None

    _drive(s, accept=True, max_steps=2000, on_plan=on_plan)
    assert deferred and added and admitted and admitted[0] - added[0] <= 10

    # Prolonged active speculative blocks cannot starve an overdue waiter.
    from vllm_rlt.core.state import _SpeculativeBlock

    s2 = LoopAsyncScheduler(cfg, kv_cfg, None, 4, 4)
    seed(s2, "t0", CODA, decode=True, loops=1, prompt=[1, 2, 3], max_tokens=16)
    st1 = seed(s2, "d1", CORE, depth=1, decode=True, loops=3, prompt=[1, 2, 3], max_tokens=16)
    w1 = next(iter(st1.spans.values()))
    w1.token_count = 2
    w1.speculative_block = _SpeculativeBlock(w1.token_start, 2)
    s2.add_request(request("overdue", 3, prompt=[7, 8, 9], max_tokens=4))
    waiter = s2._request_states["overdue"]
    max_defer = max(s2._base_aging_steps, s2.layout.num_loops + 4)

    assert "overdue" not in [st.request.request_id for st in s2._iter_schedulable_requests(False)]
    assert waiter.ready_since_dispatch == s2._num_dispatches
    s2._num_dispatches += max_defer - 1
    assert "overdue" not in [st.request.request_id for st in s2._iter_schedulable_requests(False)]
    s2._num_dispatches += 1
    assert "overdue" in [st.request.request_id for st in s2._iter_schedulable_requests(False)]
    plan = s2.schedule()
    assert any(sp.request_id == "overdue" for sp in plan.spans)


def test_piggyback_prefill_deferral_bypasses_higher_priority_waiters(scheduler_factory):
    from tests.plugin._scheduler_helpers import PRE

    s = scheduler_factory(
        async_scheduling=True,
        policy="priority",
        max_num_seqs=16,
        max_num_batched_tokens=128,
        max_model_len=128,
        num_kv_blocks=256,
        additional_config=PB_CFG,
    )
    for rid, d in (("r0", 1), ("r1", 3)):
        s.add_request(request(rid, d, prompt=[1, 2, 3], max_tokens=24, priority=0))

    added = False
    first_prelude_after_add: list[str] = []
    peer_deferred_while_spec = False

    def on_plan(out, _idx: int) -> None:
        nonlocal added, peer_deferred_while_spec
        if not added and out.op is CODA and any(sp.draft_coda for sp in out.spans):
            s.add_request(request("urgent", 3, prompt=[7, 8, 9], max_tokens=4, priority=-100))
            s.add_request(request("peer", 3, prompt=[4, 5, 6], max_tokens=4, priority=0))
            s.add_request(request("low", 3, prompt=[2, 3, 4], max_tokens=4, priority=10))
            added = True
        elif added and not first_prelude_after_add:
            if out.op is PRE:
                first_prelude_after_add.extend(sp.request_id for sp in out.spans)
                if s._has_active_speculative_block():
                    peer_deferred_while_spec = (
                        "peer" not in first_prelude_after_add
                        and "low" not in first_prelude_after_add
                    )

    _drive(s, accept=True, max_steps=1000, on_plan=on_plan)
    assert added
    assert "urgent" in first_prelude_after_add
    assert peer_deferred_while_spec
