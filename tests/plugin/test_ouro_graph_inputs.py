from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.plugin._runner_helpers import _make_runner
from tests.plugin.test_ordinary_inputs import _ordinary_state
from vllm_rlt.core.loop_types import LoopOp, LoopSpan


def test_ouro_pads_and_reuses_native_decode_inputs(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_rlt.models.ouro import _OuroModelState
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    runner = _make_runner()
    runner.model = SimpleNamespace(rlt_core_samples=True, rlt_core_fast_path=True)
    runner.req_states = SimpleNamespace(num_computed_tokens_np=np.array([8, 10, 12]))
    runner.parallel_config = SimpleNamespace(tensor_parallel_size=1, world_size=1)
    runner.model_state = object.__new__(_OuroModelState)
    runner._decode_pipeline = False
    runner._early_uva_release = False
    runner.pcp_manager = runner.ubatch_runner = runner.speculator = runner.fast_prefill = None
    runner.dcp_size = 1
    runner._loop_cudagraph_manager = SimpleNamespace(
        mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        padded_decode_size=lambda tokens: tokens + 1,
    )
    prepared, metadata_modes = [], []

    def native_inputs(runner, output, state, descriptor, loras):
        prepared.append(descriptor)
        return SimpleNamespace(
            req_ids=state.req_ids,
            num_tokens=state.num_tokens,
            input_ids=torch.ones(descriptor.num_tokens),
            positions=torch.ones(descriptor.num_tokens),
        )

    def native_metadata(model_state, batch, mode):
        metadata_modes.append(mode)
        return {}

    monkeypatch.setattr(GPUModelRunner, "prepare_inputs", native_inputs)
    monkeypatch.setattr(DefaultModelState, "prepare_attn", native_metadata)
    state = _ordinary_state(slots=(0, 1, 2), counts=(1, 1, 1), req_ids=("a", "b", "c"))
    state.num_draft_tokens_np = None
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, 3, 3)
    for depth in (0, 1):
        spans = tuple(
            LoopSpan(req, start, 1, depth)
            for req, start in zip(state.req_ids, (8, 10, 12), strict=True)
        )
        context = loop_execution.set(LoopExecution(LoopOp.CORE, spans, {}, {}))
        try:
            batch = runner.prepare_inputs(None, state, desc, 0)
            assert batch.positions.tolist() == [1, 1, 1, 0]
            runner.model_state.prepare_attn(batch, desc.cg_mode)
        finally:
            loop_execution.reset(context)

    assert len(prepared) == 1
    assert (prepared[0].num_tokens, prepared[0].num_reqs) == (4, 4)
    assert metadata_modes == [CUDAGraphMode.FULL]


@pytest.mark.parametrize("case", ["uncaptured-size", "lora-enabled"])
def test_ouro_graph_miss_and_lora_use_eager_without_kv_capture_or_clone(monkeypatch, case):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.models import ouro
    from vllm_rlt.worker import cuda_graph
    from vllm_rlt.worker.loop_execution import LoopExecution

    model = ouro.LoopOuroForCausalLM.__new__(ouro.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=4)
    buf = torch.ones(3, 4)
    model.model = SimpleNamespace(embed_input_ids=lambda ids: buf)

    graphs = cuda_graph.LoopCudaGraphManager.__new__(cuda_graph.LoopCudaGraphManager)
    graphs.mode = CUDAGraphMode.FULL_AND_PIECEWISE
    graphs.warming_up = False
    graphs.sizes = frozenset({1, 2} if case == "uncaptured-size" else {3})
    graphs.config = SimpleNamespace(lora_config=object() if case == "lora-enabled" else None)

    spans = tuple(LoopSpan(f"r{i}", 1, 1, 0) for i in range(3))
    step = LoopExecution(LoopOp.CORE, spans, {}, {}, graphs)
    step.ordered_spans = spans
    capture_calls = []

    def fake_run_pass(positions, hidden_states, depth, *, capture_kv):
        capture_calls.append(capture_kv)
        return buf, []

    monkeypatch.setattr(
        cuda_graph, "get_forward_context", lambda: SimpleNamespace(attn_metadata={})
    )
    monkeypatch.setattr(model, "_run_pass", fake_run_pass)
    context = ouro.loop_execution.set(step)
    try:
        model(torch.arange(3), torch.arange(3))
    finally:
        ouro.loop_execution.reset(context)

    assert capture_calls == [False]
    kept = step.states_by_request["r0"][1].hidden_states
    assert kept.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr()


def test_ouro_padded_replay_isolates_continuing_hidden_and_backfill_masks_padding(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.models import ouro
    from vllm_rlt.worker.loop_execution import LoopExecution

    model = ouro.LoopOuroForCausalLM.__new__(ouro.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=4)
    replayed_out = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    replayed_kv = [(torch.zeros(4, 2), torch.zeros(4, 2))]

    masked_slot_writes = []
    fake_layer = SimpleNamespace(
        pass_caches=[
            SimpleNamespace(num_kv_heads=1, head_size=2, head_size_v=2, layer_name=f"d{d}")
            for d in range(1, 4)
        ]
    )
    model.model = SimpleNamespace(layers=[fake_layer])
    context_holder = {"ctx": SimpleNamespace(slot_mapping={"attn": torch.tensor([10, 11, 12, -1])})}

    captured_inputs = []

    def fake_run(variant, step, fn, stack, pos, **kwargs):
        assert kwargs["positions_index"] == 1
        captured_inputs.append(stack[0])
        return (replayed_out, replayed_kv), True

    graphs = SimpleNamespace(
        config=SimpleNamespace(lora_config=None),
        warming_up=False,
        mode_for=lambda step: CUDAGraphMode.FULL,
        run=fake_run,
    )
    spans = (
        LoopSpan("fixed-a", 4, 1, 1),
        LoopSpan("gated-b", 4, 1, 1, exit_threshold=0.5, min_loops=1),
        LoopSpan("fixed-c", 4, 1, 1),
    )
    states = {
        span.request_id: {4: ouro._OuroState(torch.full((1, 4), float(idx + 1)))}
        for idx, span in enumerate(spans)
    }
    step = LoopExecution(LoopOp.CORE, spans, states, {}, graphs)
    step.ordered_spans = spans

    monkeypatch.setattr(ouro, "get_forward_context", lambda: context_holder["ctx"])
    monkeypatch.setattr(
        ouro,
        "unified_kv_cache_update",
        lambda k, v, layer_name: masked_slot_writes.append(
            (layer_name, context_holder["ctx"].slot_mapping["attn"].tolist())
        ),
    )
    monkeypatch.setattr(model, "_adaptive_exits", lambda *args: {"gated-b"})
    context = ouro.loop_execution.set(step)
    try:
        model(torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long))
    finally:
        ouro.loop_execution.reset(context)

    assert captured_inputs[0].tolist() == [
        [1.0, 1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0, 2.0],
        [3.0, 3.0, 3.0, 3.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    # Overwrite the graph's persistent output buffer as a later replay would.
    replayed_out.fill_(-99.0)
    assert step.exit_depths == {"gated-b": 1}
    assert "gated-b" not in step.states_by_request or 4 not in step.states_by_request["gated-b"]
    saved_a = step.states_by_request["fixed-a"][4].hidden_states
    saved_c = step.states_by_request["fixed-c"][4].hidden_states
    assert saved_a.tolist() == [[0.0, 1.0, 2.0, 3.0]]
    assert saved_c.tolist() == [[8.0, 9.0, 10.0, 11.0]]
    # Mixed exit clones only continuing spans, without pinning finished rows alive.
    assert saved_a.untyped_storage().nbytes() == saved_a.numel() * saved_a.element_size()
    assert saved_c.untyped_storage().nbytes() == saved_c.numel() * saved_c.element_size()
    assert saved_a.untyped_storage().data_ptr() != saved_c.untyped_storage().data_ptr()
    # Backfill wrote only the exiting row (index 1) for skipped depths d2/d3; others are -1.
    assert masked_slot_writes == [("d2", [-1, 11, -1, -1]), ("d3", [-1, 11, -1, -1])]


def test_ouro_pack_hidden_states_preserves_single_unpadded_and_pads_once():
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro import LoopOuroForCausalLM, _OuroState

    single = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert LoopOuroForCausalLM._pack_hidden_states([_OuroState(single)], 2) is single

    padded_single = LoopOuroForCausalLM._pack_hidden_states([_OuroState(single)], 3)
    assert padded_single.tolist() == [[1.0, 2.0], [3.0, 4.0], [0.0, 0.0]]

    multi = [_OuroState(torch.tensor([[1.0, 2.0]])), _OuroState(torch.tensor([[3.0, 4.0]]))]
    padded_multi = LoopOuroForCausalLM._pack_hidden_states(multi, 4)
    assert padded_multi.tolist() == [[1.0, 2.0], [3.0, 4.0], [0.0, 0.0], [0.0, 0.0]]
