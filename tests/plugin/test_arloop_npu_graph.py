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
    from vllm_rlt.models.arloop.model import LoopARLoopForCausalLM

    eligible = LoopARLoopForCausalLM.rlt_can_replay_decode_graph
    manager = SimpleNamespace(full_decode_sizes=(1, 2))
    span = LoopSpan("r0", 17, 1, 0)
    other = replace(span, request_id="r1")

    def check(*spans):
        return eligible(LoopExecution(LoopOp.CORE, spans, {}, {}, manager))

    assert check(span)
    assert check(span, other)
    assert not check(span, other, replace(span, request_id="r2"))
    assert not check(span, replace(other, depth=1))
    assert not check(replace(span, prefill=True))
    assert not check(replace(span, token_count=2))
    assert not check(replace(span, fused_loops=3))
    assert not check(replace(span, input_token=123))
    assert not eligible(LoopExecution(LoopOp.CORE, (span,), {}, {}))


def test_arloop_npu_replay_updates_tasks_and_isolates_state(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config import CUDAGraphMode

    from vllm_rlt.models.arloop import npu_graph as module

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
    assert manager.padded_decode_size(1) is None
    manager.discard_profile_captures()
    assert not manager.graphs and not manager._inputs
    manager.warmup(runner, layout)
    assert manager.full_decode_sizes == (1, 2)
    assert manager.padded_decode_size(3) is None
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
    buffers.slots.fill_(7)
    buffers.ve.fill_(3)
    assert torch.all(output == 1) and torch.all(step.graph_stack == 0)
    assert "rlt arloop aclgraph replay depth=0 batch=1 request_ids=['test']" in messages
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
