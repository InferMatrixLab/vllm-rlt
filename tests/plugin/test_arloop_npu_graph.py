"""CPU checks of ARLoop decode selection and persistent ACLGraph buffers."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution


def test_arloop_npu_accepts_only_exact_decode_batches():
    pytest.importorskip("vllm")
    from vllm.config import CUDAGraphMode

    from vllm_rlt.models.arloop.npu_graph import ARLoopAscendGraphManager

    manager = object.__new__(ARLoopAscendGraphManager)
    manager._trace = False
    manager._num_loops = 3
    manager.full_decode_sizes = (1, 2)
    manager.graphs = {(d, n): object() for d in range(3) for n in (1, 2)}

    span = LoopSpan("r0", 17, 1, 0)
    other = replace(span, request_id="r1")

    def check(*spans):
        step = LoopExecution(LoopOp.CORE, spans, {}, {}, manager)
        step.ordered_spans = spans
        step.cudagraph_mode_override = CUDAGraphMode.FULL
        return manager.mode_for(step) is CUDAGraphMode.FULL

    assert check(span)
    assert check(span, other)
    assert not check(span, other, replace(span, request_id="r2"))
    assert not check(span, replace(other, depth=1))
    assert not check(replace(span, prefill=True))
    assert not check(replace(span, token_count=2))
    assert not check(replace(span, depth=3))
    assert not check(replace(span, input_token=123))
    assert not check(replace(span, exit_threshold=0.5))
    assert not check(replace(span, block_start=17))

    # A captured batch of two cannot serve one request, even with two tokens.
    manager.full_decode_sizes = (2,)
    assert manager.get_padded_num_reqs(2) == 2
    assert manager.get_padded_num_reqs(1) is None
    assert manager.get_padded_num_reqs(1, 2) is None
    assert manager.get_padded_num_reqs(2, query_len=2) is None
    assert not check(span)
    assert check(span, other)


def test_arloop_fusion_requires_a_complete_single_token_npu_decode(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.models.arloop import model as model_module

    eligible = model_module._single_step_decode
    single = LoopSpan("r0", 17, 1, 0, fused_loops=3, last_core=True, sample=True)
    monkeypatch.setattr(model_module, "current_platform", SimpleNamespace(device_type="cuda"))
    assert not eligible((single,))
    monkeypatch.setattr(model_module, "current_platform", SimpleNamespace(device_type="npu"))
    assert eligible((single,))
    assert not eligible((single, replace(single, request_id="r1")))
    for change in (
        dict(fused_loops=2),
        dict(depth=1),
        dict(sample=False),
        dict(last_core=False),
        dict(prefill=True),
        dict(token_count=2),
        dict(input_token=123),
        dict(exit_threshold=0.5),
        dict(explicit_position=True),
        dict(block_start=17),
    ):
        assert not eligible((replace(single, **change),))


def test_arloop_npu_replay_updates_tasks_and_isolates_state(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.models.arloop import npu_graph as module
    from vllm_rlt.models.arloop.model import LoopARLoopForCausalLM
    from vllm_rlt.worker.input_batch import LoopInputBuilder
    from vllm_rlt.worker.loop_execution import PreparedBatch

    events = []
    messages = []

    class Graph:
        def resolve_tasks(self, source):
            events.append(("resolve", source))
            return "tasks"

        def replay(self):
            events.append("replay")

        def update(self, stream, tasks):
            events.append(("update", stream, tasks))

    acl = module.acl
    patch = monkeypatch.setattr
    npu = SimpleNamespace(
        current_stream=lambda: "current",
        graph_pool_handle=object,
        graph=lambda *a, **kw: nullcontext(),
        synchronize=lambda: None,
    )
    patch(acl, "_torch_npu", lambda: npu)
    patch(acl, "UpdatableGraph", Graph)
    patch(acl, "ContextSource", lambda metadata: metadata)
    patch(acl, "_EXTRA_CTX", SimpleNamespace(capturing=False))
    patch(acl, "communicator_switch", nullcontext)
    patch(acl, "AscendInputBatch", SimpleNamespace(make_dummy=_dummy_batch))
    patch(module, "set_forward_context", lambda *a, **kw: nullcontext())
    patch(module, "set_current_vllm_config", lambda *_: nullcontext())
    patch(module, "build_slot_mappings_by_layer", lambda *_: {})
    patch(module, "get_forward_context", lambda: SimpleNamespace(attn_metadata="live"))
    patch(module.logger, "info", lambda fmt, *args: messages.append(fmt % args))
    stream = SimpleNamespace(wait_stream=lambda main: events.append(("wait", main)))
    config = SimpleNamespace(
        additional_config={"rlt_trace_steps": True},
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=[1, 2],
            max_cudagraph_capture_size=2,
            max_decode_cudagraph_capture_tokens=None,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=16),
    )
    manager = module.ARLoopAscendGraphManager(config, CUDAGraphMode.FULL_DECODE_ONLY, stream)
    model = SimpleNamespace(
        _get_scratch_slots=lambda size, ref: torch.zeros((size, 4, 8)),
        _get_scratch_ve=lambda size, ref: torch.ones((size, 4)),
        _core_graph_fns=(
            lambda slots, ve, ids, positions: ve,
            lambda slots, ve, ids, positions: slots[:, -1],
            lambda slots, ve, ids, positions: slots[:, 0],
        ),
    )
    runner = SimpleNamespace(
        get_model=lambda: model,
        model_state=SimpleNamespace(
            create_loop_graph_capture=lambda *a, **kw: True,
            prepare_attn=lambda *a, **kw: {},
        ),
        input_buffers=None,
        kv_cache_config=None,
        attn_groups=[],
        prepare_dummy_attn=lambda batch: ((), torch.empty_like(batch.input_ids)),
    )
    layout = LoopLayout(3, False, False, False)
    manager.warmup(runner, layout, profile_only=True)
    assert not manager.warmed_up
    assert manager.get_padded_num_reqs(1) is None
    manager.discard_profile_captures()
    assert not manager.graphs and not manager._inputs
    manager.warmup(runner, layout)
    assert manager.full_decode_sizes == (1, 2)
    assert manager.get_padded_num_reqs(3) is None
    assert set(manager.graphs) == {(d, n) for d in range(3) for n in (1, 2)}
    step = LoopExecution(LoopOp.CORE, (LoopSpan("test", 5, 1, 0),), {}, {}, manager)
    step.ordered_spans = step.spans
    assert manager.mode_for(step) is CUDAGraphMode.NONE
    step.cudagraph_mode_override = CUDAGraphMode.FULL
    assert manager.mode_for(step) is CUDAGraphMode.FULL
    buffers = manager._inputs[1]
    slots = buffers.slots
    args = (step, None, slots, None, torch.tensor([9]), torch.tensor([5]))
    output, _ = manager.run(("core", 0), *args)
    assert events == [
        ("resolve", "live"),
        ("wait", "current"),
        "replay",
        ("update", stream, "tasks"),
    ]
    assert buffers.input_ids.tolist() == [9] and buffers.positions.tolist() == [5]
    assert step.graph_stack is slots and output is buffers.ve
    prepared = PreparedBatch((), None, None)
    LoopARLoopForCausalLM._stash_nonterminal_state(
        step, prepared, step.graph_stack, output, from_graph=True
    )
    assert prepared.packed_state.slots is slots and not step.states_by_request
    prepared.unpack_state()
    buffers.slots.fill_(7)
    buffers.ve.fill_(3)
    saved = step.states_by_request["test"][5]
    assert torch.all(saved.ve == 1) and torch.all(saved.slots == 0)
    assert "rlt arloop aclgraph replay depth=0 batch=1 request_ids=['test']" in messages
    messages.clear()

    single = replace(step.spans[0], fused_loops=3, last_core=True, sample=True)
    step = LoopExecution(LoopOp.CORE, (single,), {}, {}, manager)
    step.ordered_spans = step.spans
    # The input builder must decide before preparing FULL attention metadata.
    runner.dp_size = 1
    runner.parallel_config = SimpleNamespace(tensor_parallel_size=1)
    runner._loop_cudagraph_manager = manager
    inputs = LoopInputBuilder()
    batch = SimpleNamespace(num_tokens=1, has_prefill=False)
    rows = (("test", 0, 5, 1, False),)
    eager = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_reqs=1, num_tokens=1, uniform_token_count=1, max_query_len=1
    )
    mid = manager.graphs.pop((1, 1))
    assert manager.get_padded_num_reqs(1) is None
    assert inputs._pad_graph_inputs(runner, step, batch, eager, rows) is eager
    assert step.cudagraph_mode_override is None
    assert manager.mode_for(step) is CUDAGraphMode.NONE
    manager.graphs[(1, 1)] = mid
    assert manager.get_padded_num_reqs(1) == 1
    assert inputs._pad_graph_inputs(runner, step, batch, eager, rows).cg_mode is CUDAGraphMode.FULL
    assert manager.mode_for(step) is CUDAGraphMode.FULL
    messages.clear()
    events.clear()

    def replay(depth):
        events.append(("replay", depth))
        slots.add_(depth + 1)

    for depth in range(3):
        patch(manager.graphs[(depth, 1)].graph, "replay", lambda d=depth: replay(d))
    args = (step, None, slots, None, torch.tensor([6]), torch.tensor([5]))
    result, _ = manager.run(("core", 0), *args)
    assert step.graph_stack is None
    assert buffers.input_ids.tolist() == [6]
    slots.zero_()
    assert torch.all(result == 7 + 1 + 2 + 3)
    assert events == [
        event
        for depth in range(3)
        for event in (
            ("resolve", "live"),
            ("wait", "current"),
            ("replay", depth),
            ("update", stream, "tasks"),
        )
    ]
    assert messages == [
        f"rlt arloop aclgraph replay depth={depth} batch=1 request_ids=['test']"
        for depth in range(3)
    ]
    messages.clear()

    def fail():
        raise RuntimeError("device replay failed")

    patch(manager.graphs[(0, 1)].graph, "replay", fail)
    with pytest.raises(RuntimeError, match="device replay failed"):
        manager.run(("core", 0), *args)
    assert not messages


def _dummy_batch(num_reqs, num_tokens, input_buffers, max_query_len):
    return SimpleNamespace(
        input_ids=torch.zeros(num_tokens, dtype=torch.long),
        positions=torch.zeros(num_tokens, dtype=torch.long),
    )
