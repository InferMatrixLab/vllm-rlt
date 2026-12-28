from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.plugin._runner_helpers import _make_runner
from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.loop_types import LoopOp, LoopSpan


@pytest.fixture
def core_sampling_runner():
    pytest.importorskip("vllm")

    runner = _make_runner()
    runner._first_op = LoopOp.CORE
    runner.model = SimpleNamespace(
        rlt_loop_ops=True, rlt_core_samples=True, rlt_core_fast_path=True
    )
    runner._pending_loop_output = None
    runner._loop_states, runner._draft_states = {}, {}
    runner._loop_cudagraph_manager = None
    runner._prefill_pipeline = runner._trace_steps = runner._async_scheduling = False
    return runner


@pytest.mark.parametrize("cache_inputs", [True, False], ids=["cached", "uncached"])
def test_core_sampling_forwards_native_receipt(monkeypatch, core_sampling_runner, cache_inputs):
    from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.core.output import LoopSchedulerOutput

    runner = core_sampling_runner
    runner.model.rlt_core_fast_path = cache_inputs
    monkeypatch.setattr(runner, "_execute_loop_group", lambda *args, single_group: None)
    receipt = MagicMock(spec=AsyncModelRunnerOutput)
    receipt.get_output.return_value = ModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[41]])
    monkeypatch.setattr(GPUModelRunner, "sample_tokens", lambda self, grammar: receipt)
    plan = LoopSchedulerOutput.for_step(
        LoopOp.CORE, [LoopSpan("a", 7, 1, 0, last_core=True, sample=True)]
    )

    runner.execute_model(plan)

    assert runner.sample_tokens(None) is receipt
    receipt.get_output.assert_not_called()


def test_packed_terminal_subset_keeps_async_receipt(
    monkeypatch, core_sampling_runner, batch_scheduler_factory
):
    from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.model_runner import ExecuteModelState, GPUModelRunner

    from tests.plugin._scheduler_helpers import CORE, seed

    scheduler = batch_scheduler_factory(ouro=True, async_scheduling=True, slots=4)
    scheduler._packed_cross_depth_decode = True
    gate = seed(scheduler, "gate", CORE, depth=3, decode=True, threshold=0.5)
    fixed = seed(scheduler, "fixed", CORE, depth=1, decode=True, loops=4)
    plan = scheduler.schedule()
    runner = core_sampling_runner
    runner.model.can_pack_decode = lambda groups: True
    batch = InputBatch.make_dummy(2, 2, InputBuffers(2, 2, torch.device("cpu")), is_padding=False)
    batch.req_ids = ["fixed", "gate"]

    def execute_group(step, *args, single_group):
        assert single_group
        assert step.packed_core
        step.ordered_spans = tuple(sorted(step.spans, key=lambda span: span.request_id))
        step.exit_depths["gate"] = 3
        runner.execute_model_state = ExecuteModelState(
            batch, None, None, None, None, None, set(), None, None, 0
        )

    receipt = MagicMock(spec=AsyncModelRunnerOutput)
    receipt.get_output.return_value = ModelRunnerOutput(req_ids=["gate"], sampled_token_ids=[[41]])

    def sample_tokens(self, grammar):
        assert self.execute_model_state.input_batch.req_ids == ["gate"]
        assert self.execute_model_state.input_batch.logits_indices.tolist() == [1]
        self.execute_model_state = None
        return receipt

    monkeypatch.setattr(runner, "_execute_loop_group", execute_group)
    monkeypatch.setattr(GPUModelRunner, "sample_tokens", sample_tokens)
    runner.execute_model(plan)
    assert runner.sample_tokens(None) is receipt
    receipt.get_output.assert_not_called()
    outputs = scheduler.update_from_output(plan, receipt.get_output())
    assert [(o.request_id, o.new_token_ids) for o in outputs[0].outputs] == [("gate", [41])]
    assert gate.request.num_output_placeholders == 0 and not gate.spans
    assert fixed.request.num_output_tokens == 1
    assert fixed.spans[1].next_depth == 2 and fixed.num_in_flight_spans == 0


@pytest.mark.parametrize("packed_enabled", [True, False], ids=["enabled", "disabled"])
def test_async_adaptive_gate_respects_packed_cross_depth_decode_flag(
    monkeypatch, core_sampling_runner, packed_enabled
):
    from vllm_rlt.core.output import LoopSchedulerOutput

    runner = core_sampling_runner
    runner._async_scheduling = True
    runner._packed_cross_depth_decode = packed_enabled
    runner.model.can_pack_decode = lambda groups: True
    observed = []

    def execute_group(step, *args, single_group):
        assert single_group
        observed.append((step.packed_core, step.async_adaptive_gate))

    monkeypatch.setattr(runner, "_execute_loop_group", execute_group)
    plan = LoopSchedulerOutput.for_step(
        LoopOp.CORE,
        [LoopSpan("a", 7, 1, 0, last_core=False, sample=False, exit_threshold=0.5)],
    )
    runner.execute_model(plan)
    assert observed == [(packed_enabled, packed_enabled)]


@pytest.mark.parametrize("learned_exit", [False, True], ids=["multiple-groups", "early-exit"])
def test_core_sampling_collects_group_receipts(monkeypatch, core_sampling_runner, learned_exit):
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.core.output import LoopModelRunnerOutput, LoopSchedulerOutput
    from vllm_rlt.worker.loop_execution import loop_execution

    def execute_group(step, *args, single_group):
        assert single_group is learned_exit
        if learned_exit:
            step.exit_depths["a"] = 0

    def sample_tokens(self, grammar):
        step = loop_execution.get()
        assert step is not None
        req_ids = [span.request_id for span in reversed(step.spans)]
        tokens = {"a": [41], "b": [42]}
        return ModelRunnerOutput(
            req_ids=req_ids, sampled_token_ids=[tokens[req_id] for req_id in req_ids]
        )

    runner = core_sampling_runner
    monkeypatch.setattr(runner, "_execute_loop_group", execute_group)
    monkeypatch.setattr(GPUModelRunner, "sample_tokens", sample_tokens)
    spans = [
        LoopSpan(
            "a",
            7,
            1,
            0,
            last_core=not learned_exit,
            sample=not learned_exit,
            exit_threshold=0.5 if learned_exit else None,
        ),
        LoopSpan("b", 7, 1, 0 if learned_exit else 1, last_core=True, sample=True),
    ]
    runner.execute_model(LoopSchedulerOutput.for_step(LoopOp.CORE, spans))

    output = runner.sample_tokens(None)
    assert isinstance(output, LoopModelRunnerOutput)
    assert output.req_ids == ["a", "b"]
    assert output.sampled_token_ids == [[41], [42]]
    assert output.exit_depths == (0 if learned_exit else None, None)


@pytest.mark.parametrize("target_depth", [2, 4])
def test_ouro_block_worker_lifecycle(monkeypatch, core_sampling_runner, target_depth):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.models.ouro.model import LoopOuroForCausalLM
    from vllm_rlt.worker import speculative
    from vllm_rlt.worker.loop_execution import loop_execution

    model = LoopOuroForCausalLM.__new__(LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=4)
    model.model = SimpleNamespace(
        embed_input_ids=lambda ids: ids.float().unsqueeze(-1).expand(-1, 4).clone()
    )
    seen_d1, draft_calls, verify_calls, postprocessed = [], [], [], []

    def run_pass(pos, h, d, *, capture_kv):
        if d == 1:
            seen_d1.append(h.clone())
        return h + float(d + 1), []

    monkeypatch.setattr(model, "_run_pass", run_pass)
    runner = core_sampling_runner
    runner.model, runner._block_draft_token_ids = model, torch.zeros((2, 2), dtype=torch.long)
    runner.model_state = SimpleNamespace(compute_sample_logits=lambda hidden: hidden)
    runner.masked_token_ids = None
    runner.main_stream = runner.output_copy_stream = None
    runner.check_ep_fault = False
    runner.req_states = SimpleNamespace(req_id_to_index={"a": 0, "b": 1})
    temp = SimpleNamespace(np=np.array([0.0, 0.75]))
    runner.sampler = SimpleNamespace(
        sampling_states=SimpleNamespace(temperature=temp), compute_nans=False
    )
    runner.postprocess_sampled = lambda *args: postprocessed.append(args)

    def sample_drafts(r, batch, hidden, cols):
        draft_calls.append((batch.idx_mapping.tolist(), cols.tolist()))
        return 11 + 10 * batch.idx_mapping.long() + cols

    def sample_targets(r, batch, hidden, offsets, width):
        verify_calls.append((batch.req_ids, tuple(hidden.shape), offsets.tolist(), width))
        return torch.zeros((2, 3), dtype=torch.int32), torch.tensor([2, 1], dtype=torch.int32)

    monkeypatch.setattr(speculative, "_sample_block_drafts", sample_drafts)
    monkeypatch.setattr(speculative, "_sample_block_targets", sample_targets)
    monkeypatch.setattr(speculative, "AsyncOutput", lambda res, *args: res)
    monkeypatch.setattr(GPUModelRunner, "sample_tokens", lambda *a, **kw: pytest.fail("native ran"))

    def execute_group(step, *_, single_group):
        assert single_group
        w = step.spans[0].token_count
        batch = _ordinary_state(slots=(1, 0), counts=(w, w), req_ids=("b", "a"))
        batch.num_reqs, batch.idx_mapping = 2, torch.from_numpy(batch.idx_mapping_np)
        batch.query_start_loc = torch.tensor([0, w, 2 * w], dtype=torch.int32)
        batch.positions = torch.zeros(2 * w + (2 if w > 1 else 0), dtype=torch.long)
        batch.input_ids = torch.tensor([1, 2]) if w == 1 else torch.zeros_like(batch.positions)
        runner._loop_input_builder._order_spans_and_apply_drafts(runner, step, batch, None)
        ctx = loop_execution.set(step)
        try:
            hidden = model(batch.input_ids, batch.positions)
        finally:
            loop_execution.reset(ctx)
        runner.execute_model_state = SimpleNamespace(
            input_batch=batch, hidden_states=hidden, cudagraph_stats=None
        )

    monkeypatch.setattr(runner, "_execute_loop_group", execute_group)
    pairs = (("a", 10), ("b", 20))
    steps = [
        [LoopSpan(r, s + o, 1, 0, block_start=s, propose_draft=o < 2) for r, s in pairs]
        for o in range(3)
    ] + [
        [
            LoopSpan(
                r,
                s,
                3,
                d,
                block_start=s,
                last_core=d + 1 == target_depth,
                sample=d + 1 == target_depth,
            )
            for r, s in pairs
        ]
        for d in range(1, target_depth)
    ]
    for spans in steps:
        runner.execute_model(LoopSchedulerOutput.for_step(LoopOp.CORE, spans))
        receipt = runner.sample_tokens(None)
        assert runner.execute_model_state is None and receipt is not None
    assert receipt.req_ids == ["b", "a"] and draft_calls == [([1, 0], [0, 0]), ([1, 0], [1, 1])]
    assert runner._block_draft_token_ids.tolist() == [[11, 12], [21, 22]]
    assert len(seen_d1) == 1 and seen_d1[0][:, 0].tolist() == [2, 22, 23, 3, 12, 13, 0, 0]
    assert verify_calls == [(["b", "a"], (6, 4), [0, 3, 6], 3)] and len(postprocessed) == 1


@pytest.fixture
def ordinary_inputs(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.utils import torch_utils

    from vllm_rlt.worker import input_batch

    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    if not hasattr(input_batch.triton, "next_power_of_2"):
        monkeypatch.setattr(input_batch.triton, "next_power_of_2", _next_power_of_2, raising=False)
    return _ordinary_inputs_fixture()


def _next_power_of_2(size):
    return 1 << (size - 1).bit_length()


def _ordinary_inputs_fixture():
    from vllm_rlt.worker.input_batch import SingleLogitInputBuilder

    buffers = SimpleNamespace(
        max_num_reqs=4,
        device=torch.device("cpu"),
        input_ids=torch.empty(8, dtype=torch.int32),
        positions=torch.empty(8, dtype=torch.long),
        seq_lens=torch.empty(4, dtype=torch.int32),
        query_start_loc=torch.empty(5, dtype=torch.int32),
        is_padding=torch.empty(8, dtype=torch.bool),
    )
    computed = np.array([10, 11, 12, 13], dtype=np.int32)
    requests = SimpleNamespace(
        num_computed_tokens_np=computed,
        num_computed_tokens=SimpleNamespace(gpu=torch.from_numpy(computed)),
        prefill_len=SimpleNamespace(gpu=torch.ones(4, dtype=torch.int32)),
        all_token_ids=SimpleNamespace(gpu=torch.zeros((4, 16), dtype=torch.int32)),
        last_sampled_tokens=torch.zeros(4, dtype=torch.int32),
        next_prefill_tokens=torch.zeros((1, 4), dtype=torch.int32),
    )
    builder = SingleLogitInputBuilder(buffers, requests, object())
    output = SimpleNamespace(has_structured_output_requests=False)
    return builder, output, requests


def _ordinary_state(slots=(3, 1), counts=(1, 1), *, prefill=False, req_ids=("a", "b")):
    return SimpleNamespace(
        req_ids=list(req_ids),
        num_tokens=sum(counts),
        idx_mapping_np=np.asarray(slots, dtype=np.intp),
        num_scheduled_tokens=np.asarray(counts, dtype=np.int32),
        num_draft_tokens_np=None,
        prefill_len_np=np.ones(len(slots), dtype=np.int32),
        num_computed_prefill_tokens_np=np.ones(len(slots), dtype=np.int32),
        is_prefilling_np=np.full(len(slots), prefill),
        has_prefill=prefill,
        decode_graph_eligible=not prefill,
        prefill_runs_as_decode_np=None,
        max_seq_len_np=None,
    )


@pytest.fixture
def ordinary_runner(monkeypatch, ordinary_inputs):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_rlt.models.inkling2.model_state import LoopInklingModelState
    from vllm_rlt.worker import input_batch

    runner = _make_runner()
    runner._loop_input_builder.single_logit_builder, _, states = ordinary_inputs
    runner.req_states = states
    states.req_id_to_index = {"a": 0, "b": 1}
    states.prefill_len.np = states.prefill_len.gpu.numpy()
    states.num_computed_prefill_tokens = np.zeros_like(states.num_computed_tokens_np)
    runner.model = SimpleNamespace(rlt_loop_ops=True)
    runner.model_state = object.__new__(LoopInklingModelState)
    runner.model_config = SimpleNamespace(rswa_window=None)
    runner.parallel_config = SimpleNamespace(world_size=1)
    runner._loop_states, runner._draft_states = {}, {}
    runner._loop_cudagraph_manager = runner._pending_loop_output = None
    runner.speculator = runner.pcp_manager = runner.ubatch_runner = runner.fast_prefill = None
    runner._decode_pipeline = runner._prefill_pipeline = False
    runner._coda_tail_moe = runner._trace_steps = runner.use_pp = False
    runner.dcp_size = runner.decode_query_len = 1
    runner._early_uva_release = True
    pages = {}
    runner.block_tables = SimpleNamespace(
        append_block_ids=lambda slot, blocks, *, overwrite: pages[slot].extend(blocks[0])
    )
    monkeypatch.setattr(input_batch, "_prepare_rows", MagicMock())
    monkeypatch.setattr(
        GPUModelRunner,
        "prepare_attn",
        lambda self, batch: (
            tuple(tuple(pages[i]) for i in batch.idx_mapping_np),
            batch.idx_mapping,
        ),
    )
    monkeypatch.setattr(
        DefaultModelState, "prepare_attn", lambda self, batch, mode, tables, *args: {"kv": tables}
    )

    def submit(output):
        # Observe invalidation before MRv2 updates any slots or checks the new row geometry.
        incoming = runner._loop_input_builder.prepared_batch
        for new in output.scheduled_new_reqs:
            slot = states.req_id_to_index[new.req_id]
            states.num_computed_tokens_np[slot] = new.num_computed_tokens
            states.prefill_len.np[slot] = len(new.prefill_token_ids)
            pages[slot] = list(new.block_ids[0])
        runner.update_requests(output)
        state, _ = runner.gather_batch_req_state(output, False)
        mode = CUDAGraphMode.NONE if state.has_prefill else CUDAGraphMode.FULL
        desc = BatchExecutionDescriptor(mode, state.num_tokens, len(state.req_ids))
        inputs = runner.prepare_inputs(output, state, desc, 0)
        tables, slots = runner.prepare_attn(inputs)
        runner.model_state.prepare_attn(inputs, mode, tables, slots, (), None)
        return incoming, runner._loop_input_builder.prepared_batch

    # Stop at input preparation so sampling cannot mask a missing scheduler invalidation.
    runner._submit_forward = submit
    return runner


def test_ordinary_decode_prepared_batch_tracks_kv_and_membership(
    scheduler_factory, ordinary_runner
):
    scheduler = scheduler_factory()
    scheduler.add_request(request("a", prompt=[1, 2], max_tokens=8))

    def run_until(op):
        for _ in range(scheduler.layout.num_loops + 2):
            output = scheduler.schedule()
            incoming, prepared = ordinary_runner.execute_model(output)
            complete(scheduler, output)
            if output.op is op:
                return output, incoming, prepared
        pytest.fail(f"scheduler did not reach {op}")

    run_until(LoopOp.PRELUDE)  # Admit the prompt.
    prelude, _, first = run_until(LoopOp.PRELUDE)
    first_metadata = first.attn_metadata
    core, incoming, reused = run_until(LoopOp.CORE)
    assert (
        prelude.scheduled_cached_reqs.new_block_ids
        == core.scheduled_cached_reqs.new_block_ids
        == [None]
    )
    assert incoming is reused is first
    assert reused.attn_metadata is first_metadata
    assert first.input_batch.num_computed_tokens_np.tolist() == [2]
    (original_page,) = scheduler._kv_cache_manager.get_block_ids("a")[0]
    assert first.attn_metadata == {"kv": ((original_page,),)}

    # A new position on the same page rebuilds live inputs, retaining the immutable slot pack.
    within_page, incoming, advanced = run_until(LoopOp.PRELUDE)
    assert within_page.scheduled_cached_reqs.new_block_ids == [None]
    assert incoming is first and advanced is not first
    assert advanced.attn_metadata is not first_metadata
    assert advanced.input_batch.num_computed_tokens_np.tolist() == [3]
    assert advanced.input_batch.idx_mapping.data_ptr() == first.input_batch.idx_mapping.data_ptr()

    packed = advanced.packed_state = MagicMock()
    boundary, incoming, grown = run_until(LoopOp.PRELUDE)
    new_page = scheduler._kv_cache_manager.get_block_ids("a")[0][1]
    assert boundary.scheduled_cached_reqs.new_block_ids == [([new_page],)]
    assert incoming is None and grown is not advanced
    packed.unpack.assert_called_once_with()
    assert grown.attn_metadata == {"kv": ((original_page, new_page),)}
    assert grown.input_batch.idx_mapping.data_ptr() == advanced.input_batch.idx_mapping.data_ptr()
    assert grown.input_batch.num_computed_tokens_np.tolist() == [4]

    run_until(LoopOp.CODA)
    scheduler.add_request(request("b", prompt=[1], max_tokens=1))
    joined, incoming, pair = run_until(LoopOp.PRELUDE)
    assert [new.req_id for new in joined.scheduled_new_reqs] == ["b"]
    assert joined.scheduled_cached_reqs.new_block_ids == [None]
    assert incoming is None and set(pair.input_batch.req_ids) == {"a", "b"}

    finished, incoming, survivor = run_until(LoopOp.PRELUDE)
    assert finished.finished_req_ids == {"b"}
    assert finished.scheduled_cached_reqs.new_block_ids == [None]
    assert incoming is None and survivor.input_batch.req_ids == ["a"]
    assert survivor.attn_metadata == grown.attn_metadata


def test_ordinary_decode_pack_survives_replacement_with_an_in_flight_reader(
    monkeypatch, ordinary_inputs
):
    from vllm_rlt.worker import input_batch

    launches = []

    class PrepareRows:
        def __getitem__(self, grid):
            def launch(indices, offsets, computed, *args):
                launches.append((indices, offsets, computed.clone()))

            return launch

    monkeypatch.setattr(input_batch, "_prepare_rows", PrepareRows())
    builder, output, requests = ordinary_inputs
    narrow = SimpleNamespace(num_tokens=2, num_reqs=2)
    wide = SimpleNamespace(num_tokens=8, num_reqs=4)

    first = builder.prepare(output, _ordinary_state(), narrow)
    deeper = builder.prepare(output, _ordinary_state(slots=(1, 3)), narrow, decode_depth=2)
    requests.num_computed_tokens_np[:] += 5
    reused = builder.prepare(output, _ordinary_state(req_ids=("new-a", "new-b")), wide)
    reordered = builder.prepare(output, _ordinary_state(slots=(1, 3)), narrow)

    assert reused.idx_mapping.data_ptr() == first.idx_mapping.data_ptr()
    assert reused.req_ids == ["new-a", "new-b"]
    assert reused.num_computed_tokens_np.tolist() == [18, 16]
    assert reused.query_start_loc_np.tolist() == [0, 1, 2, 2, 2]
    assert reused.query_start_loc_np.dtype == np.int32
    assert deeper.idx_mapping.tolist() == [1, 3]
    assert reordered.idx_mapping.data_ptr() != first.idx_mapping.data_ptr()
    assert reordered.idx_mapping.tolist() == [1, 3]
    # Read the first launch's arguments only after replay and replacement.
    assert launches[0][0].tolist() == [3, 1, 0, 0, 0]
    assert launches[0][1].tolist() == [0, 1, 2, 2, 2]
    assert launches[0][0].dtype == launches[0][1].dtype == torch.int64
    assert launches[0][2].tolist() == [10, 11, 12, 13]
    assert launches[2][2].tolist() == [15, 16, 17, 18]
    assert first.idx_mapping.tolist() == [3, 1]
    assert first.query_start_loc_np.tolist() == [0, 1, 2]
    wide2 = SimpleNamespace(num_tokens=4, num_reqs=2)
    v1 = builder.prepare(output, _ordinary_state(counts=(2, 2)), wide2)
    v2 = builder.prepare(output, _ordinary_state(counts=(2, 2)), wide2)
    v_back = builder.prepare(output, _ordinary_state(counts=(1, 1)), narrow)
    assert v2.idx_mapping.data_ptr() == v1.idx_mapping.data_ptr() != v_back.idx_mapping.data_ptr()
    assert launches[4][1].tolist() == [0, 2, 4, 4, 4] and launches[6][1].tolist() == [0, 1, 2, 2, 2]


@pytest.mark.parametrize("interleave", ["prefill", "positions", "draft", "multiple_tokens"])
def test_ordinary_decode_pack_rebuilds_after_ineligible_inputs(
    monkeypatch, ordinary_inputs, interleave
):
    from vllm_rlt.worker import input_batch

    class PrepareRows:
        def __getitem__(self, grid):
            return lambda *args: None

    monkeypatch.setattr(input_batch, "_prepare_rows", PrepareRows())
    builder, output, _ = ordinary_inputs
    descriptor = SimpleNamespace(num_tokens=4, num_reqs=4)
    ordinary = _ordinary_state()
    first = builder.prepare(output, ordinary, descriptor)
    state = ordinary
    kwargs = {}
    if interleave == "prefill":
        state = _ordinary_state(prefill=True)
    elif interleave == "positions":
        kwargs["positions"] = np.array([2, 5], dtype=np.int32)
    elif interleave == "draft":
        kwargs["draft_inputs"] = (torch.zeros((4, 2), dtype=torch.long), [0, -1])
    else:
        state = _ordinary_state(counts=(2, 1))

    intervening = builder.prepare(output, state, descriptor, **kwargs)
    after = builder.prepare(output, ordinary, descriptor)
    assert (
        len(
            {
                first.idx_mapping.data_ptr(),
                intervening.idx_mapping.data_ptr(),
                after.idx_mapping.data_ptr(),
            }
        )
        == 3
    )
    assert first.idx_mapping.tolist() == after.idx_mapping.tolist() == [3, 1]
    assert after.query_start_loc_np.tolist() == [0, 1, 2, 2, 2]


@pytest.mark.parametrize("depth", [0, 2])
def test_solo_async_core_matches_general_group_and_receipt(ordinary_runner, monkeypatch, depth):
    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.worker.loop_execution import loop_execution

    runner = ordinary_runner
    runner._prefill_pipeline = runner.model.rlt_partition_core_variants = True
    runner.max_model_len = 64
    span = LoopSpan("a", 9, 1, depth, last_core=depth == 2)
    plan = LoopSchedulerOutput.for_step(LoopOp.CORE, [span])
    groups = MagicMock(wraps=runner._build_execution_groups)
    monkeypatch.setattr(runner, "_build_execution_groups", groups)
    steps = []

    def submit(output):
        assert output is plan
        steps.append(loop_execution.get())
        runner.execute_model_state = object()

    monkeypatch.setattr(runner, "_submit_forward", submit)
    receipts = []
    for asynchronous in (False, True):
        runner._async_scheduling = asynchronous
        assert runner.execute_model(plan) is None
        assert runner.execute_model_state is None
        assert loop_execution.get() is None
        receipts.append(runner.sample_tokens(None))
    assert groups.call_count == 1
    assert steps[0] == steps[1] and steps[1].decode_slot_capacity == runner.max_num_reqs
    assert receipts[0] == receipts[1] and receipts[1].req_ids == ["a"]


@pytest.mark.parametrize("eplb", [False, True])
@pytest.mark.parametrize("queue_depth", [1, 2, 3])
@pytest.mark.parametrize("partition_core", [False, True])
def test_decode_core_replay_follows_real_scheduler_plans(
    scheduler_factory, ordinary_runner, queue_depth, eplb, partition_core
):
    """Use actual scheduler deltas, row preparation and forward context on CPU."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvBackend
    from vllm.models.inkling2.nvidia.attention import Inkling2AttentionBackend
    from vllm.v1.worker.gpu.async_utils import StepTimingCollector
    from vllm.v1.worker.gpu.ec_connector import NO_OP_EC_CONNECTOR
    from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR
    from vllm.v1.worker.gpu.model_runner import ExecuteModelState

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

    scheduler = scheduler_factory(
        async_scheduling=queue_depth > 1,
        async_scheduling_depth=max(queue_depth, 2),
        decode_graph_sizes=(1, 4),
    )
    scheduler.add_request(request("a", prompt=[1, 2], max_tokens=8))
    runner = ordinary_runner
    runner._async_scheduling = queue_depth > 1
    runner._prefill_pipeline = partition_core
    runner.parallel_config.data_parallel_size = runner.parallel_config.tensor_parallel_size = 1
    runner.block_tables.cp_size = 1
    runner.block_tables.num_kv_cache_groups = 0
    runner.uses_inputs_embeds = runner.use_aux_hidden_state_outputs = False
    runner.kv_connector, runner.ec_connector = NO_OP_KV_CONNECTOR, NO_OP_EC_CONNECTOR
    runner.aux_output_connector = None
    runner.observability_config = SimpleNamespace(cudagraph_metrics=False)
    runner.parallel_config.enable_eplb = eplb
    runner.parallel_config.use_sequence_parallel_moe = False
    runner.vllm_config = runner.model_state.vllm_config = SimpleNamespace(
        parallel_config=runner.parallel_config,
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(loop_share_cache=False)),
        compilation_config=SimpleNamespace(fast_moe_cold_start=False, static_forward_context={}),
    )
    runner.model_state.rope_state = None
    runner.attn_groups = [
        [SimpleNamespace(backend=Inkling2AttentionBackend)],
        [SimpleNamespace(backend=InklingSconvBackend)],
    ]
    runner.step_timing = StepTimingCollector()
    graphs = runner._loop_cudagraph_manager = object.__new__(LoopCudaGraphManager)
    graphs.mode = CUDAGraphMode.FULL_DECODE_ONLY
    graphs.full_decode_sizes = (1, 4)
    prepare = runner._submit_forward
    slots = {}

    def forward(input_ids, positions):
        ctx = get_forward_context()
        assert ctx.slot_mapping is slots
        assert ctx.attn_metadata is runner._loop_input_builder.prepared_batch.attn_metadata
        assert ctx.batch_descriptor.num_tokens == len(input_ids)

    runner.model = MagicMock(
        rlt_loop_ops=True,
        rlt_core_samples=False,
        rlt_partition_core_variants=partition_core,
        side_effect=forward,
    )
    runner._loop_input_builder.configure_core_replay(runner)

    def submit(output):
        nonlocal slots
        slots = {"kv": torch.tensor([len(output.spans)])}
        _, prepared = prepare(output)
        prepared.packed_state = MagicMock()
        runner.execute_model_state = ExecuteModelState(
            prepared.input_batch,
            prepared.attn_metadata,
            slots,
            None,
            None,
            None,
            set(),
            None,
            None,
            0,
        )

    runner._submit_forward = MagicMock(side_effect=submit)
    # A prompt, two ordinary decode tokens and a token requiring another KV page.
    pending = []
    for _ in range(4 * (scheduler.layout.num_loops + 2)):
        plan = scheduler.schedule()
        assert runner.execute_model(plan) is None
        if plan.op is not LoopOp.CODA:
            assert runner.sample_tokens(None).req_ids == ["a"]
        pending.append(plan)
        # Drain prefill before decode. During decode, collect only the oldest
        # receipt once the queue fills, including across page boundaries.
        if plan.spans[0].prefill or len(pending) == queue_depth:
            complete(scheduler, pending.pop(0))
        assert not is_forward_context_available()
    for plan in pending:
        complete(scheduler, plan)
    replays = 0 if eplb else 3 * scheduler.layout.num_loops
    assert runner.model.call_count == replays
    assert runner._submit_forward.call_count == 4 * (scheduler.layout.num_loops + 2) - replays
