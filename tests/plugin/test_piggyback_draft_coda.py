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
from tests.plugin.test_ordinary_inputs import _ordinary_inputs_fixture, _ordinary_state
from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution

PB_CFG = {"rlt_self_speculation": True, "rlt_piggyback_draft_coda": True}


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


def _decode_trace(plans) -> list[str]:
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
    return ops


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
    ops = _decode_trace(plans)
    assert "mix" in ops and "vc1 -> vc2 -> ver -> tgt -> pre4" in " -> ".join(ops) and empties == 0


@pytest.mark.parametrize("depths", [(3, 3), (2, 3, 3)])
def test_piggyback_bus_guard_skips_snapshots_without_one_loop_bus(scheduler_factory, depths):
    s = scheduler_factory(
        async_scheduling=True,
        max_num_seqs=8,
        max_num_batched_tokens=128,
        max_model_len=128,
        num_kv_blocks=256,
        additional_config=PB_CFG,
    )
    for i, d in enumerate(depths):
        s.add_request(request(f"r{i}", d, prompt=[1, 2, 3], max_tokens=10))
    plans, _ = _drive(s, accept=True)
    assert not any(
        sp.propose_draft or sp.draft_coda or sp.verifies_block for p in plans for sp in p.spans
    )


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
    assert not s2._proposes_draft(next(iter(edge.spans.values())), edge.request)

    # Baseline K4 mid-replay span (start + 1 < num_tokens) must not speculate.
    k4 = {"rlt_self_speculation": True, "rlt_speculative_tokens": 4}
    s_k4 = scheduler_factory(async_scheduling=True, max_model_len=16, additional_config=k4)
    mid = request("mid", loops=3, prompt=[1, 2, 3, 4], max_tokens=16)
    s_k4.add_request(mid)
    mid.append_output_token_ids([11, 12, 13, 14])
    mid.num_computed_tokens, mid.status = mid.num_prompt_tokens, RequestStatus.RUNNING
    assert s_k4._plan_entry_span(s_k4._request_states["mid"], 1, 4, None).speculative_block is None


def test_piggyback_worker_and_snapshots():
    from vllm_rlt.models.inkling2.model import LoopInklingForConditionalGeneration
    from vllm_rlt.worker.speculative import mask_draft_samples, store_mixed_block_drafts

    runner = _make_runner()
    runner._block_draft_token_ids = torch.full((4, 2), -1, dtype=torch.int32)
    spans = (
        LoopSpan("t0", 5, 1, 0, sample=True),
        LoopSpan("d1", 6, 1, 0, draft_coda=True, block_start=6, explicit_position=True),
    )
    step = LoopExecution(CODA, spans, {}, {}, None)
    step.explicit_positions = True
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


def test_piggyback_mixed_coda_reuses_prepared_batch_across_reorder():
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import BatchReqState

    from vllm_rlt.worker.input_batch import LoopInputBuilder
    from vllm_rlt.worker.loop_execution import PreparedBatch, loop_execution
    from vllm_rlt.worker.speculative import mask_draft_samples, store_mixed_block_drafts

    builder = LoopInputBuilder()
    runner = _make_runner()
    runner._piggyback_draft_coda = True
    runner._decode_pipeline = False
    runner._loop_cudagraph_manager = None
    runner.pcp_manager = runner.ubatch_runner = runner.speculator = runner.fast_prefill = None
    runner.dcp_size = 1
    runner.model = SimpleNamespace()
    runner.req_states = SimpleNamespace(num_computed_tokens_np=np.array([5, 6], dtype=np.int32))
    runner._block_draft_token_ids = torch.full((4, 2), -1, dtype=torch.int32)

    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=2, num_reqs=2)
    cached_batch = SimpleNamespace(
        req_ids=["d1", "t0"],
        idx_mapping=torch.tensor([3, 1], dtype=torch.int32),
    )
    unpacked = []

    class _FakeState:
        def unpack(self):
            unpacked.append(True)

    prepared = PreparedBatch(
        row_keys=(("d1", 1, 6, 1, False), ("t0", 0, 5, 1, False)),
        descriptor=desc,
        input_batch=cached_batch,
        keep_model_state=True,
    )
    prepared.packed_state = _FakeState()
    builder.prepared_batch = prepared

    spans = (
        LoopSpan("t0", 5, 1, 0, sample=True),
        LoopSpan("d1", 6, 1, 0, draft_coda=True, block_start=6, explicit_position=True),
    )
    step = LoopExecution(CODA, spans, {}, {}, None)
    step.explicit_positions = True
    req_state = BatchReqState(
        req_ids=["t0", "d1"],
        num_scheduled_tokens=np.array([1, 1], dtype=np.int32),
        num_tokens=2,
        num_draft_tokens_np=None,
        idx_mapping_np=np.array([0, 1], dtype=np.intp),
        prefill_len_np=np.array([3, 3], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([3, 3], dtype=np.int32),
        is_prefilling_np=np.array([False, False]),
        max_seq_len_np=None,
        has_prefill=False,
        prefill_runs_as_decode_np=np.array([False, False]),
        decode_graph_eligible=True,
    )
    tok = loop_execution.set(step)
    try:
        reused = builder.prepare_inputs(
            runner, SimpleNamespace(has_structured_output_requests=False), req_state, desc, 0
        )
    finally:
        loop_execution.reset(tok)

    assert reused is cached_batch
    assert unpacked == [True] and prepared.packed_state is None
    assert [sp.request_id for sp in step.ordered_spans] == ["d1", "t0"]

    # Sampling against the reordered cached batch stores d1's draft at slot 3 and keeps t0's sample.
    store_mixed_block_drafts(
        runner, step, cached_batch, torch.tensor([[202], [101]], dtype=torch.int32)
    )
    assert runner._block_draft_token_ids[3, 0].item() == 202
    assert runner._block_draft_token_ids[1, 0].item() == -1
    assert mask_draft_samples(step, torch.tensor([1, 1], dtype=torch.int32)).tolist() == [0, 1]


def test_piggyback_verify_single_logit_and_decode_pack_widths(monkeypatch):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.utils import torch_utils
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import BatchReqState

    from vllm_rlt.worker import input_batch
    from vllm_rlt.worker.input_batch import LoopInputBuilder
    from vllm_rlt.worker.loop_execution import loop_execution

    # 1. verify_block_batch uses SingleLogitInputBuilder with prepare_decode_slots=False.
    builder = LoopInputBuilder()
    runner = _make_runner()
    runner._piggyback_draft_coda = True
    runner._decode_pipeline = False
    runner._early_uva_release = True
    runner._loop_cudagraph_manager = None
    runner.pcp_manager = runner.ubatch_runner = runner.speculator = runner.fast_prefill = None
    runner.dcp_size = 1
    runner.parallel_config = SimpleNamespace(world_size=1, tensor_parallel_size=1)
    runner.model = SimpleNamespace()
    runner.model_config = SimpleNamespace(rswa_window=None)
    runner.model_state = SimpleNamespace(num_new_sampled_tokens_per_step=1)
    runner.block_tables = SimpleNamespace(cp_size=1, num_kv_cache_groups=2)
    runner.req_states = SimpleNamespace(num_computed_tokens_np=np.array([5, 6], dtype=np.int32))
    single_calls = []

    class _FakeSingleBuilder:
        def prepare(self, *args, **kwargs):
            single_calls.append(kwargs)
            return SimpleNamespace(req_ids=["d1"], input_ids=torch.zeros(2, dtype=torch.int32))

    builder.single_logit_builder = _FakeSingleBuilder()
    v_spans = (LoopSpan("d1", 6, 2, 1, block_start=6, explicit_position=True),)
    v_step = LoopExecution(CORE, v_spans, {}, {}, None)
    v_step.explicit_positions = True
    v_step.is_uniform_decode = True
    v_req_state = BatchReqState(
        req_ids=["d1"],
        num_scheduled_tokens=np.array([2], dtype=np.int32),
        num_tokens=2,
        num_draft_tokens_np=None,
        idx_mapping_np=np.array([1], dtype=np.intp),
        prefill_len_np=np.array([3], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([3], dtype=np.int32),
        is_prefilling_np=np.array([False]),
        max_seq_len_np=None,
        has_prefill=False,
        prefill_runs_as_decode_np=np.array([False]),
        decode_graph_eligible=True,
    )
    tok = loop_execution.set(v_step)
    try:
        builder.prepare_inputs(
            runner,
            SimpleNamespace(has_structured_output_requests=False),
            v_req_state,
            BatchExecutionDescriptor(CUDAGraphMode.FULL, 2, 1),
            0,
        )
    finally:
        loop_execution.reset(tok)
    assert len(single_calls) == 1 and single_calls[0]["prepare_decode_slots"] is False

    # 2. Same mapping across width 1 -> 2 -> 1 rebuilds offsets without mutating in-flight packs.
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    if not hasattr(input_batch.triton, "next_power_of_2"):
        monkeypatch.setattr(
            input_batch.triton,
            "next_power_of_2",
            lambda size: 1 << (size - 1).bit_length(),
            raising=False,
        )
    launches = []

    class _PrepareRows:
        def __getitem__(self, grid):
            return lambda indices, offsets, *args: launches.append((indices, offsets))

    monkeypatch.setattr(input_batch, "_prepare_rows", _PrepareRows())
    single_builder, output, _ = _ordinary_inputs_fixture()
    desc_w1 = SimpleNamespace(num_tokens=2, num_reqs=2)
    desc_w2 = SimpleNamespace(num_tokens=4, num_reqs=2)

    b1 = single_builder.prepare(output, _ordinary_state(counts=(1, 1)), desc_w1)
    b2 = single_builder.prepare(output, _ordinary_state(counts=(2, 2)), desc_w2)
    b2_hit = single_builder.prepare(output, _ordinary_state(counts=(2, 2)), desc_w2)
    b1_again = single_builder.prepare(output, _ordinary_state(counts=(1, 1)), desc_w1)

    assert b2_hit.idx_mapping.data_ptr() == b2.idx_mapping.data_ptr()
    assert b1.idx_mapping.data_ptr() != b2.idx_mapping.data_ptr()
    assert b1_again.idx_mapping.data_ptr() != b2.idx_mapping.data_ptr()
    assert launches[0][1].tolist() == [0, 1, 2, 2, 2]
    assert launches[1][1].tolist() == [0, 2, 4, 4, 4]
    assert launches[3][1].tolist() == [0, 1, 2, 2, 2]


def test_inkling_attn_metadata_shares_geometry_via_update_block_table():
    from vllm.models.inkling2.nvidia.attention import (
        Inkling2AttentionMetadata,
        Inkling2AttentionMetadataBuilder,
    )

    from vllm_rlt.models.inkling2.metadata import (
        _share_inkling_attn_metadata,
        inkling_attn_metadata,
    )

    calls = 0
    fake_builder = object.__new__(Inkling2AttentionMetadataBuilder)
    fake_builder.aot_schedule = False
    fake_builder.dcp_world_size = 1
    fake_builder.rswa_window = None
    fake_builder.reorder_batch_threshold = 1
    fake_builder.use_full_cuda_graph = True
    fake_builder.max_num_splits = 0
    fake_builder.max_cudagraph_size = 64

    qsl = torch.tensor([0, 1, 2], dtype=torch.int32)
    seq_lens = torch.tensor([12, 16], dtype=torch.int32)

    def _native_build(common_prefix_len, common, fast_build=False):
        nonlocal calls
        calls += 1
        return Inkling2AttentionMetadata(
            num_actual_tokens=common.num_actual_tokens,
            max_query_len=common.max_query_len,
            query_start_loc=common.query_start_loc,
            max_seq_len=common.max_seq_len,
            seq_lens=seq_lens,
            block_table=common.block_table_tensor,
            slot_mapping=common.slot_mapping,
            num_decode_reqs=2,
            num_decode_tokens=2,
            query_lens_cpu=np.array([1, 1], dtype=np.int64),
            seq_lens_cpu=np.array([12, 16], dtype=np.int64),
        )

    fake_builder.build = _native_build
    _share_inkling_attn_metadata(fake_builder)

    bt0, sm0 = torch.tensor([[1, 2]]), torch.tensor([10, 11])
    bt1, sm1 = torch.tensor([[3, 4]]), torch.tensor([20, 21])
    c1 = SimpleNamespace(
        query_start_loc=qsl,
        num_reqs=2,
        num_actual_tokens=2,
        max_query_len=1,
        max_seq_len=16,
        causal=True,
        mm_req_doc_ranges=None,
        block_table_tensor=bt0,
        slot_mapping=sm0,
    )
    c2 = SimpleNamespace(**{**c1.__dict__, "block_table_tensor": bt1, "slot_mapping": sm1})
    ctx = inkling_attn_metadata.set({})
    try:
        m1 = fake_builder.build(0, c1)
        m2 = fake_builder.build(0, c2)
    finally:
        inkling_attn_metadata.reset(ctx)

    assert calls == 1 and isinstance(m2, Inkling2AttentionMetadata)
    assert m1.block_table is bt0 and m1.slot_mapping is sm0
    assert m2.block_table is bt1 and m2.slot_mapping is sm1
    assert m2.query_start_loc is m1.query_start_loc and m2.seq_lens is m1.seq_lens
    assert m2.num_decode_reqs == m1.num_decode_reqs == 2
    assert m2.query_lens_cpu is m1.query_lens_cpu and m2.seq_lens_cpu is m1.seq_lens_cpu


def test_piggyback_defers_prefill_during_active_speculative_block(scheduler_factory):
    from vllm_rlt.core.state import _SpeculativeBlock

    s = scheduler_factory(
        async_scheduling=True,
        max_num_seqs=8,
        max_num_batched_tokens=128,
        max_model_len=128,
        num_kv_blocks=256,
        additional_config=PB_CFG,
    )
    active = seed(s, "v0", CORE, depth=1, decode=True, loops=3, prompt=[1, 2, 3], max_tokens=16)
    work = next(iter(active.spans.values()))
    work.token_count = 2
    work.speculative_block = _SpeculativeBlock(work.token_start, 2)
    s.add_request(request("w0", 3, prompt=[4, 5, 6], max_tokens=8))
    s.add_request(request("w1", 3, prompt=[7, 8, 9], max_tokens=8))

    out = s.schedule()
    assert [sp.request_id for sp in out.spans] == ["v0"]
    assert s._request_states["w0"].request.status == RequestStatus.WAITING
    assert s._request_states["w1"].request.status == RequestStatus.WAITING

    s.update_from_output(out, EMPTY_MODEL_RUNNER_OUTPUT)
    out2 = s.schedule()
    s.update_from_output(out2, EMPTY_MODEL_RUNNER_OUTPUT)
    out3 = s.schedule()
    assert out3.op is CODA and out3.spans[0].verifies_block
    s.update_from_output(out3, ModelRunnerOutput(["v0"], [[42, 43]]))
    out4 = s.schedule()
    assert {sp.request_id for sp in out4.spans if sp.prefill} == {"w0", "w1"}


@pytest.mark.parametrize("accept", [True, False])
def test_piggyback_prefill_deferral_preserves_waiting_aging_under_saturated_budget(
    scheduler_config_factory, accept
):
    from vllm_rlt.core.async_scheduler import LoopAsyncScheduler

    # Regression test: soft-deferring new prefills during active speculative blocks must
    # NOT clear ready_since_dispatch, otherwise waiting requests starve across continuous
    # speculative cycles when decode saturates max_num_scheduled_tokens.
    config, kv_config = scheduler_config_factory(
        async_scheduling=True,
        max_num_seqs=3,
        max_num_batched_tokens=128,
        max_model_len=256,
        num_kv_blocks=256,
        additional_config=PB_CFG,
    )
    config.scheduler_config.max_num_scheduled_tokens = 2
    s = LoopAsyncScheduler(config, kv_config, None, 4, 4)
    s.add_request(request("r0", 1, prompt=[1, 2, 3], max_tokens=48))
    s.add_request(request("r1", 3, prompt=[1, 2, 3], max_tokens=48))

    added_at: list[int] = []
    admitted_at: list[int] = []

    def on_plan(out, step_idx: int) -> None:
        if not added_at and out.op is CODA and any(sp.draft_coda for sp in out.spans):
            s.add_request(request("waiter", 3, prompt=[7] * 32, max_tokens=4))
            added_at.append(step_idx)
        elif added_at and not admitted_at and any(sp.request_id == "waiter" for sp in out.spans):
            admitted_at.append(step_idx)

    _drive(s, accept=accept, max_steps=2000, on_plan=on_plan)
    assert added_at and admitted_at
    # Without preserving ready_since_dispatch, admission starved for ~500+ dispatches.
    assert admitted_at[0] - added_at[0] <= 25


@pytest.mark.parametrize(
    ("spans", "expected_groups"),
    [
        (
            (
                LoopSpan("t0", 10, 1, 0, last_core=True),
                LoopSpan("d1", 10, 1, 0, propose_draft=True),
                LoopSpan("p0", 0, 8, 0, prefill=True),
            ),
            [("t0", "d1", "p0")],
        ),
        (
            (
                LoopSpan("d1", 10, 1, 0, propose_draft=True),
                LoopSpan("p0", 0, 8, 0, prefill=True),
            ),
            [("d1",), ("p0",)],
        ),
    ],
    ids=["with-terminal-merges-to-1", "all-continuing-splits-to-2"],
)
def test_piggyback_prefill_core_merge_groups(monkeypatch, spans, expected_groups):
    from vllm_rlt.core.output import LoopSchedulerOutput

    runner = _make_runner()
    runner.model = SimpleNamespace(rlt_loop_ops=True, rlt_partition_core_variants=True)
    runner.vllm_config = SimpleNamespace(kv_transfer_config=None, lora_config=None)
    runner.parallel_config = SimpleNamespace(tensor_parallel_size=1)
    runner._draft_states, runner._loop_states = {}, {}
    runner._pending_loop_output = runner._loop_cudagraph_manager = runner.fast_prefill = None
    runner._prefill_pipeline = True
    runner._piggyback_draft_coda = True
    runner._decode_pipeline = runner._trace_steps = False
    monkeypatch.setattr(
        runner, "_supports_input_layout", lambda sp, *, allow_drafts=False: allow_drafts
    )
    submissions = []
    monkeypatch.setattr(runner, "_submit_forward", submissions.append)

    runner.execute_model(LoopSchedulerOutput.for_step(LoopOp.CORE, spans))
    assert [tuple(out.num_scheduled_tokens) for out in submissions] == expected_groups
