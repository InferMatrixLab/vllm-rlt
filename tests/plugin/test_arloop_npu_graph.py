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
    manager._packed = {}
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

    # Missing packed captures must not request FULL metadata on an eager fallback.
    from vllm_rlt.worker.loop_execution import loop_execution

    mixed = LoopExecution(LoopOp.CORE, (span, replace(other, depth=1)), {}, {}, manager)
    mixed.packed_core = True
    token = loop_execution.set(mixed)
    try:
        assert manager.get_padded_num_reqs(2) is None
        manager._packed[2] = object()
        assert manager.get_padded_num_reqs(2) == 2
        mixed.explicit_positions = True
        assert manager.get_padded_num_reqs(2) is None
    finally:
        loop_execution.reset(token)

    # A captured batch of two cannot serve one request, even with two tokens.
    manager.full_decode_sizes = (2,)
    assert manager.get_padded_num_reqs(2) == 2
    assert manager.get_padded_num_reqs(1) is None
    assert manager.get_padded_num_reqs(1, 2) is None
    assert manager.get_padded_num_reqs(2, query_len=2) is None
    assert not check(span)
    assert check(span, other)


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
    patch(acl, "set_forward_context", lambda *a, **kw: nullcontext())
    patch(acl, "set_current_vllm_config", lambda *_: nullcontext())
    patch(acl, "build_slot_mappings_by_layer", lambda *_: {})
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
        can_pack_decode=lambda groups: False,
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

    single = step.spans[0]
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

    # Each CORE submission issues exactly one replay. Only the final
    # submission returns a detached output that survives buffer reuse.
    for depth in range(3):
        patch(manager.graphs[(depth, 1)].graph, "replay", lambda d=depth: replay(d))
        span = replace(single, depth=depth, last_core=depth == 2, sample=depth == 2)
        step = LoopExecution(LoopOp.CORE, (span,), {}, {}, manager)
        step.ordered_spans = step.spans
        inputs._pad_graph_inputs(runner, step, batch, eager, rows)
        assert manager.mode_for(step) is CUDAGraphMode.FULL
        ids, ve = (torch.tensor([6]), None) if depth == 0 else (None, buffers.ve)
        args = (step, None, slots, ve, ids, torch.tensor([5]))
        result, _ = manager.run(("core", depth), *args)
        assert step.graph_stack is (None if depth == 2 else slots)
        assert len(messages) == depth + 1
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

    patch(manager.graphs[(2, 1)].graph, "replay", fail)
    with pytest.raises(RuntimeError, match="device replay failed"):
        manager.run(("core", 2), *args)
    assert not messages


def _dummy_batch(num_reqs, num_tokens, input_buffers, max_query_len):
    return SimpleNamespace(
        input_ids=torch.zeros(num_tokens, dtype=torch.long),
        positions=torch.zeros(num_tokens, dtype=torch.long),
    )


def test_arloop_packed_replay_refreshes_depth_and_attention(monkeypatch):
    from vllm.config import CUDAGraphMode

    from vllm_rlt.models.arloop import npu_graph as module
    from vllm_rlt.models.arloop.npu_kv import AscendPackedKV

    manager = object.__new__(module.ARLoopAscendGraphManager)
    manager._packed = {}
    manager._trace = False
    kv = object.__new__(AscendPackedKV)
    kv.num_blocks, kv.block_size = 4, 128
    kv._layers = [(SimpleNamespace(layer_name="a"), None, None)]
    buffers = module._Inputs(
        torch.zeros(3, dtype=torch.long),
        torch.zeros(3, dtype=torch.long),
        torch.zeros(3, 4, 8),
        torch.zeros(3, 4),
    )
    meta = SimpleNamespace(
        block_tables=torch.zeros(3, 2, dtype=torch.int32),
        slot_mapping=torch.zeros(3, dtype=torch.long),
        seq_lens_list=[1, 1, 1],
    )
    ctx = SimpleNamespace(attn_metadata={"a": meta})
    monkeypatch.setattr(module, "get_forward_context", lambda: ctx)
    captured = {}

    def capture(forward, size, metadata, by_layer):
        assert size == 3 and metadata["a"].slot_mapping is by_layer["a"]
        captured["meta"] = metadata["a"]
        return object(), forward()

    def compute(ids, positions, depths, slots, ve):
        captured["depths"] = depths
        return slots[:, -1], slots, ve

    monkeypatch.setattr(manager, "_capture_graph", capture)
    packed = SimpleNamespace(kv=kv, compute=compute)
    manager._capture_packed(packed, buffers, ctx.attn_metadata, False)
    rows = (LoopSpan("a", 4, 1, 2), LoopSpan("b", 8, 1, 1), LoopSpan("c", 12, 1, 0))
    step = LoopExecution(LoopOp.CORE, rows, {}, {}, manager)
    step.ordered_spans = rows
    step.packed_core = True
    assert not manager.can_replay_packed(step, 3)
    step.cudagraph_mode_override = CUDAGraphMode.FULL
    assert manager.can_replay_packed(step, 3)
    assert not manager.can_replay_packed(step, 2)
    seen = []

    def replay(entry, routed):
        live = routed["a"]
        assert live.seq_lens_list is meta.seq_lens_list
        assert live.slot_mapping is captured["meta"].slot_mapping
        assert live.block_tables is captured["meta"].block_tables
        seen.append(captured["depths"].clone())

    monkeypatch.setattr(manager, "_replay_updatable", replay)
    for tick in (0, 1):
        depths = torch.tensor([2, 1, 0]).roll(tick)
        ids = torch.arange(3) + tick * 100
        positions = torch.tensor([4, 8, 12]) + tick
        meta.seq_lens_list = (positions + 1).tolist()
        meta.block_tables[:, 0] = torch.arange(3) + tick
        meta.slot_mapping = meta.block_tables[:, 0] * 128 + positions
        slots = torch.full_like(buffers.slots, tick + 1)
        ve = torch.full_like(buffers.ve, tick + 2)
        hidden, state, values = manager.run_packed(step, ids, positions, depths, slots, ve)
        assert torch.equal(seen[-1], depths)
        assert torch.equal(buffers.input_ids, ids) and torch.equal(buffers.positions, positions)
        assert torch.equal(hidden, slots[:, -1])
        assert torch.equal(state, slots) and torch.equal(values, ve)
        assert torch.equal(captured["meta"].slot_mapping, meta.slot_mapping + depths * 512)
        assert torch.equal(captured["meta"].block_tables, meta.block_tables + depths[:, None] * 4)
