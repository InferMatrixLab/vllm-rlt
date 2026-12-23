"""Core invariant tests for opt-in Piggyback Draft CODA."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from tests.plugin._runner_helpers import _make_runner
from tests.plugin._scheduler_helpers import CODA, CORE, request, seed
from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.core.loop_types import LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution

PB_CFG = {"rlt_self_speculation": True, "rlt_piggyback_draft_coda": True}


def _drive(s, *, accept: bool):
    bq: deque = deque()
    plans, empties, decode, n = [], 0, False, len(s._request_states)
    for _ in range(500):
        if not s.has_requests() and not bq:
            break
        out = s.schedule()
        if out.spans:
            plans.append(out)
            decode |= not any(sp.prefill for sp in out.spans)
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


def test_piggyback_boundaries(scheduler_factory):
    # Tight KV falls back without attaching; max_model_len rejects 1-slot tail.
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


def test_piggyback_worker_and_snapshots():
    from vllm_rlt.models.inkling2.model import LoopInklingForConditionalGeneration
    from vllm_rlt.worker.speculative import mask_draft_samples, store_mixed_block_drafts

    runner = _make_runner()
    runner._block_draft_token_ids = torch.full((4, 2), -1, dtype=torch.int32)
    spans = (
        LoopSpan("t0", 5, 1, 0, sample=True),
        LoopSpan("d1", 6, 1, 0, draft_coda=True, block_start=6, sample=True),
    )
    step = LoopExecution(CODA, spans, {}, {}, None)
    step.ordered_spans = spans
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
    orig_refresh = scheduler_mod.LoopScheduler._refresh_num_running

    def counted_refresh(self):
        nonlocal scans
        scans += 1
        return orig_refresh(self)

    monkeypatch.setattr(scheduler_mod.LoopScheduler, "_refresh_num_running", counted_refresh)
    plan = s.schedule()
    assert len(plan.spans) == 16
    assert not any(sp.propose_draft for sp in plan.spans)
    assert scans == 1
    assert s._cached_num_running is None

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
