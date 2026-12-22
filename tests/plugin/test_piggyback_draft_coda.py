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
