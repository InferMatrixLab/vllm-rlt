"""Offline checks for the bounded FULL prefill dispatch and rebinding contract."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from tests.plugin._runner_helpers import _make_runner
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.models.inkling2.packed_core_graph import InklingGraphCapture
from vllm_rlt.worker import cuda_graph as cg
from vllm_rlt.worker.loop_execution import LoopExecution


def _shape(tokens, requests):
    return BatchExecutionDescriptor(CUDAGraphMode.FULL, tokens, requests, max_query_len=tokens)


def _case(tp, lengths, start=0):
    runner = _make_runner()
    runner.parallel_config = SimpleNamespace(tensor_parallel_size=tp, data_parallel_size=1)
    runner.vllm_config = SimpleNamespace(
        parallel_config=runner.parallel_config, kv_transfer_config=None
    )
    builder = runner._loop_input_builder
    builder.tp_graph_padding = tp > 1
    graphs = runner._loop_cudagraph_manager = object.__new__(cg.LoopCudaGraphManager)
    graphs.mode = CUDAGraphMode.FULL_AND_PIECEWISE
    graphs._supports_prefill_batch = InklingGraphCapture.supports_prefill_batch
    graphs.piecewise_sizes = (8, 64, 72, 128, 192, 256, 320, 512)
    graphs.full_decode_sizes = (1, 2, 4)
    graphs.full_prefill_shapes = (_shape(64, 1), _shape(128, 2), _shape(256, 2), _shape(512, 4))
    graphs.prefill_plans = {}
    spans = tuple(LoopSpan(str(i), start, n, 0, prefill=n > 1) for i, n in enumerate(lengths))
    step = LoopExecution(LoopOp.PRELUDE, spans, {}, {}, graphs)
    runner.model = SimpleNamespace()
    runner._decode_pipeline = False
    runner.pcp_manager = runner.ubatch_runner = runner.speculator = runner.fast_prefill = None
    runner.dcp_size = 1
    runner.req_states = SimpleNamespace(num_computed_tokens_np=[start] * len(spans))
    state = SimpleNamespace(
        num_tokens=sum(lengths),
        has_prefill=max(lengths) > 1,
        req_ids=[s.request_id for s in spans],
        idx_mapping_np=range(len(spans)),
        num_scheduled_tokens=lengths,
        is_prefilling_np=np.array([s.prefill for s in spans]),
        num_draft_tokens_np=None,
    )
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, sum(lengths), None)
    return runner, step, state, desc


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize(
    "lengths,start,mode,width,slots",
    [
        ([65], 0, "PIECEWISE", 72, None),
        ([72], 0, "PIECEWISE", 72, None),
        ([127], 0, "FULL", 128, 2),
        ([43, 73], 0, "FULL", 128, 2),
        ([63, 65], 0, "FULL", 128, 2),
        ([32, 96], 0, "FULL", 128, 2),
        ([31, 32, 40, 188], 0, "PIECEWISE", 320, None),
        ([150, 80, 90, 101], 0, "FULL", 512, 4),
        ([129], 0, "PIECEWISE", 192, None),
        ([127], 1, "PIECEWISE", 128, None),
        ([1, 126], 0, "PIECEWISE", 128, None),
        ([32], 0, "FULL", 64, 1),
        ([31], 0, "PIECEWISE", 64, None),
        ([123], 0, "FULL", 128, 2),
        ([64, 64], 0, "FULL", 128, 2),
        ([121, 2, 3], 0, "PIECEWISE", 128, None),
    ],
)
def test_capacity_dispatch(tp, lengths, start, mode, width, slots):
    runner, step, state, desc = _case(tp, lengths, start)
    graphs = runner._loop_cudagraph_manager
    builder = runner._loop_input_builder
    spans = step.spans
    actual, rows, ordered = builder._prepare_input_layout(runner, step, state, desc, 0)
    assert rows is not None and ordered == spans
    if not state.has_prefill or mode != "FULL":
        assert step.prefill_capacity is None
    if tp == 1 and mode == "PIECEWISE" and width == desc.num_tokens:
        assert actual is desc and step.prefill_capacity is None
        return
    assert step.cudagraph_mode_override.name == mode
    assert actual.num_tokens == width and actual.num_reqs == slots
    if mode == "FULL" and state.has_prefill:
        assert actual.max_query_len == width and actual.uniform_token_count is None
        assert step.prefill_capacity is actual
        assert any(shape is actual for shape in graphs.full_prefill_shapes)


def test_capacity_capture_restores_attention_after_error():
    pytest.importorskip("vllm")
    from vllm.models.inkling2.nvidia.attention import Inkling2Attention

    from vllm_rlt.models.inkling2.capacity_prefill import attention_error, guard_attention_tail

    class Attention:
        num_heads = 8
        num_kv_heads = 4

        _fa4_attention = Inkling2Attention._fa4_attention

    a, b = Attention(), Attention()
    layers = [SimpleNamespace(attn=attn) for attn in (a, b)]
    model = SimpleNamespace(model=SimpleNamespace(layers=layers))
    assert attention_error(a) is None
    query = torch.tensor([0, 128], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="injected"), guard_attention_tail(model, query):
        assert all("_fa4_attention" in vars(x) for x in (a, b))
        raise RuntimeError("injected")
    assert all("_fa4_attention" not in vars(x) for x in (a, b))
    b._fa4_attention = previous = object()
    with pytest.raises(ValueError, match="already overridden"), guard_attention_tail(model, query):
        pytest.fail("must not overwrite a preexisting adapter")
    assert b._fa4_attention is previous
    assert "_fa4_attention" not in vars(a)
    Attention._fa4_attention = lambda self, old_api: None
    assert "signature" in attention_error(a)


def test_guard_tail_uses_static_capacity_and_device_length(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling2 import capacity_prefill as cp

    order = []
    q = torch.tensor([0, 66, 66], dtype=torch.int32)
    out = torch.empty(128, 4, 64)
    lse = torch.empty(4, 128)

    class Grid:
        def __getitem__(self, grid):
            order.append(grid)

            def check(output, log_norm, length, row, d, t, block):
                assert output is out and log_norm is lse and length.data_ptr() == q[-1:].data_ptr()
                assert (row, d, t, block) == (256, 64, 128, 256)
                order.append(length.item())

            return check

    monkeypatch.setattr(cp, "_clear_unused", Grid())
    call = cp._guard_tail(lambda *args: order.append("native"), q)
    for n in (66, 128, 64):
        q[-1] = n
        call(None, None, None, None, out, lse, None, None, 0)
        assert order == ["native", (128,), n]
        order.clear()
    with pytest.raises(RuntimeError):
        call(None, None, None, None, out, lse, None, None, 1)
    assert not order


def test_attention_tail_clears_all_head_tiles_on_cpu(monkeypatch):
    interpreter = pytest.importorskip("triton.runtime.interpreter")
    from vllm.models.inkling2.nvidia.attention import Inkling2Attention

    from vllm_rlt.models.inkling2 import capacity_prefill as cp

    class Attention:
        num_heads = 260
        num_kv_heads = 130
        _fa4_attention = Inkling2Attention._fa4_attention

    assert cp.attention_error(Attention()) is None
    # Execute the kernel through Triton's CPU interpreter, including a partial last tile.
    kernel = interpreter.InterpretedFunction(cp._clear_unused.fn)
    monkeypatch.setattr(cp, "_clear_unused", kernel)
    out = torch.ones(4, Attention.num_heads, 64)
    lse = torch.ones(Attention.num_heads, 4)
    query = torch.tensor([0, 2], dtype=torch.int32)
    call = cp._guard_tail(lambda *_: None, query)
    call(None, None, None, None, out, lse, None, None, 0)
    assert (out[:2] == 1).all() and (lse[:, :2] == 1).all()
    assert not out[2:].any() and not lse[:, 2:].any()
    with pytest.raises(RuntimeError, match="LSE layout"):
        call(None, None, None, None, out, lse[:-1], None, None, 0)


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("bad", ["id", "start", "length", "total", "prefill"])
def test_prefill_row_mismatch(tp, bad):
    runner, step, state, desc = _case(tp, [43, 73])
    if bad == "id":
        state.req_ids[0] = "stale"
    elif bad == "start":
        runner.req_states.num_computed_tokens_np[0] = 1
    elif bad == "length":
        state.num_scheduled_tokens = [44, 72]
    elif bad == "total":
        state.num_tokens -= 1
    else:
        state.is_prefilling_np[0] = False
    prepare = runner._loop_input_builder._prepare_input_layout
    if tp > 1:
        with pytest.raises(SystemExit):
            prepare(runner, step, state, desc, 0)
        assert step.prefill_capacity is not None
    else:
        assert prepare(runner, step, state, desc, 0)[0] is desc
        assert step.prefill_capacity is None


def test_prefill_shapes_use_attention_plan_for_every_layer(monkeypatch):
    from vllm.models.inkling2.nvidia.attention import Inkling2Attention
    from vllm.models.inkling2.nvidia.ops import attention

    from vllm_rlt.models.inkling2 import capacity_prefill as cp

    class Attention:
        num_heads = 8
        num_kv_heads = 2
        is_local = False
        rel_extent = 512
        _fa4_attention = Inkling2Attention._fa4_attention

    monkeypatch.setattr(cp, "supports_triton_attention", lambda _: True)
    monkeypatch.setattr(attention, "num_compute_units", lambda: 132)
    runner, *_ = _case(1, [32])
    runner.device = torch.device("cpu")
    runner.model_config = runner.vllm_config.model_config = SimpleNamespace(
        architecture="Inkling2LoopForConditionalGeneration",
        dtype=torch.bfloat16,
        hf_text_config=SimpleNamespace(num_loop_passes=3, loop_config={"is_varloop": True}),
        runner_type="generate",
    )
    runner.extensible_kv_cache = None
    runner.vllm_config.cache_config = SimpleNamespace(enable_prefix_caching=False)
    a, b = Attention(), Attention()
    b.is_local = True
    runner.model.model = SimpleNamespace(layers=[SimpleNamespace(attn=x) for x in (a, b)])
    sizes = (1, 32, 64, 65, 128)
    assert cp.prefill_shapes(runner, sizes, 4) == (
        _shape(32, 4),
        _shape(64, 4),
        _shape(65, 1),
        _shape(128, 4),
    )
    # One local layer choosing the split decode kernel vetoes the entire shape.
    b.num_kv_heads = 4
    assert cp.prefill_shapes(runner, sizes, 4) == (_shape(64, 4), _shape(65, 1), _shape(128, 4))
    assert cp.prefill_shapes(runner, (64,), 1) == (_shape(64, 1),)
    runner.vllm_config.cache_config.enable_prefix_caching = True
    assert not cp.prefill_shapes(runner, sizes, 4)


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_prefill_plan_before_capture(monkeypatch, tp):
    from tests.plugin.test_cuda_graph_execution import _tp_runner
    from vllm_rlt.worker import parallel_graph as pg

    runner = _tp_runner(tp)
    runner.device = torch.device("cpu")
    runner.model_config = SimpleNamespace(max_model_len=128)
    runner.vllm_config.scheduler_config = SimpleNamespace(max_num_seqs=4)
    shapes = (_shape(128, 4),)

    def plan(sizes, limit):
        assert sizes == (64, 128) and limit == 4
        return shapes

    adapter = SimpleNamespace(supports_piecewise=True, prefill_shapes=plan)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    monkeypatch.setattr(pg, "get_tp_group", lambda: SimpleNamespace(cpu_group="cpu"))
    votes = []

    def vote(results, local, group):
        assert group == "cpu" and tp > 1
        votes.append(local)
        results[:] = [local] * tp
        if len(votes) == 2:
            results[-1] = (local[0], (), None, None)
        elif len(votes) == 3:
            results[-1] = ((64,), *local[1:])

    monkeypatch.setattr(torch.distributed, "all_gather_object", vote)
    sizes = (64, 128, 256)
    if tp == 1:
        runner.parallel_config.distributed_executor_backend = "uni"
    assert pg.plan_full_prefill(runner, adapter, sizes) == shapes
    if tp == 1:
        assert not votes
    else:
        assert not pg.plan_full_prefill(runner, adapter, sizes)

        with pytest.raises(RuntimeError, match="PIECEWISE capture grid"):
            pg.plan_full_prefill(runner, adapter, sizes)

        def broken(*args):
            raise ValueError("local validation failed")

        adapter.prefill_shapes = broken
        with pytest.raises(RuntimeError, match="local validation failed"):
            pg.plan_full_prefill(runner, adapter, sizes)
        assert len(votes) == 4


@pytest.mark.parametrize("lengths", [[64, 64], [43, 73], [123], [32]])
def test_native_input_offsets_and_unused_rows(monkeypatch, lengths):
    from unittest.mock import Mock

    from vllm.v1.worker.gpu import model_runner as native
    from vllm.v1.worker.gpu.input_batch import InputBuffers

    from vllm_rlt.worker.loop_execution import loop_execution

    runner, step, state, desc = _case(1, lengths)
    runner.device = torch.device("cpu")
    runner.max_num_reqs = 4
    runner.input_buffers = InputBuffers(4, 128, runner.device)
    runner.model_state = SimpleNamespace(num_new_sampled_tokens_per_step=1)
    runner.model_config = SimpleNamespace(rswa_window=None)
    runner.req_states = Mock(num_computed_tokens_np=np.zeros(4, dtype=np.int32))
    state.idx_mapping_np = np.arange(len(lengths))
    state.num_scheduled_tokens = state.prefill_len_np = np.array(lengths, dtype=np.int32)
    state.num_computed_prefill_tokens_np = np.zeros_like(state.prefill_len_np)
    state.prefill_runs_as_decode_np = np.zeros_like(state.prefill_len_np, dtype=bool)
    state.decode_graph_eligible = False
    state.max_seq_len_np = state.prefill_len_np

    def copy(array, out=None, **kwargs):
        t = torch.as_tensor(array, **kwargs)
        return t if out is None else out.copy_(t)

    # Keep MRv2's actual row construction, replacing just CUDA copies and kernels.
    monkeypatch.setattr(native, "async_tensor_h2d", copy)
    monkeypatch.setattr(native, "prepare_prefill_inputs", lambda *_: None)
    monkeypatch.setattr(native, "prepare_pos_seq_lens", lambda *_: None)
    monkeypatch.setattr(native, "combine_sampled_and_draft_tokens", lambda *a: a[3][1:] - 1)
    output = SimpleNamespace(scheduled_spec_decode_tokens={}, has_structured_output_requests=False)
    context = loop_execution.set(step)
    try:
        batch = runner._loop_input_builder.prepare_inputs(runner, output, state, desc, 0)
    finally:
        loop_execution.reset(context)
    padding = batch.num_reqs_after_padding - len(lengths)
    assert batch.query_start_loc.tolist() == [0, *np.cumsum(lengths), *([sum(lengths)] * padding)]
    assert batch.seq_lens_cpu_upper_bound.tolist() == lengths + [0] * padding
    assert batch.max_query_len == (64 if lengths == [32] else 128)
    assert batch.num_tokens == sum(lengths)


def test_tp_prefill_inventory_is_separate_from_same_width_decode():
    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.worker.parallel_graph import _intersect_inventories

    runner, *_ = _case(2, [123])
    graphs = runner._loop_cudagraph_manager
    shape = _shape(128, 2)
    full = CUDAGraphMode.FULL
    layout = LoopLayout(1, True, True, False)
    graphs.full_decode_sizes = (128,)
    graphs.full_prefill_shapes = (shape,)
    graphs.prefill_plans = {shape: object()}
    graphs.warmed_up = True
    graphs.entries = {}
    for op in ((LoopOp.PRELUDE, 0), (LoopOp.CORE, 0), (LoopOp.CODA, 0)):
        for bucket, query_len in ((128, 1), (shape, None)):
            key = full, op, bucket, query_len, (), 0, None
            graphs.entries[key] = SimpleNamespace(operation=op, metadata_layout=())
    inventory = graphs.capture_inventory(layout)
    assert set(inventory) == {(full, 128), (full, shape)}
    local = (graphs.mode, inventory)
    peer = (graphs.mode, {(full, 128): inventory[full, 128]})
    _intersect_inventories(graphs, local, [local, peer])
    assert graphs.full_decode_sizes == (128,)
    assert not graphs.full_prefill_shapes and not graphs.prefill_plans
    assert set(graphs.capture_inventory(layout)) == {(full, 128)}
    assert len(graphs.entries) == 3


def test_partial_prefill_capture_clears_all_owners(monkeypatch):
    from contextlib import nullcontext

    from vllm_rlt.core.loop_types import LoopLayout

    runner, *_ = _case(1, [123])
    config = runner.vllm_config
    config.compilation_config = SimpleNamespace(
        decode_cudagraph_capture_request_sizes=[],
        prefill_cudagraph_capture_token_sizes=[128],
        max_cudagraph_capture_size=128,
        max_decode_cudagraph_capture_tokens=None,
    )
    config.scheduler_config = SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=128)
    config.model_config = SimpleNamespace(max_model_len=128)
    adapter = cg.LoopGraphCapture()
    adapter.supports_full_prefill = True
    runner.model_state = SimpleNamespace(create_loop_graph_capture=lambda *a, **kw: adapter)
    runner.device = torch.device("cpu")
    shape = _shape(128, 4)
    monkeypatch.setattr(torch.cuda, "Stream", object)
    graphs = cg.LoopCudaGraphManager(config, CUDAGraphMode.FULL_AND_PIECEWISE)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: graphs.capture_stream)
    monkeypatch.setattr(cg, "_configure_full_graph_builders", lambda *args: None)
    monkeypatch.setattr(cg, "plan_full_prefill", lambda *args: (shape,))
    monkeypatch.setattr(cg, "graph_capture", lambda *args: nullcontext())

    def partial(_runner, _capture, _layout, desc, _prefill, _targets):
        if desc == shape:
            graphs.prefill_plans[desc] = object()
            graphs.entries[desc.cg_mode, "partial", desc] = object()
        return True

    monkeypatch.setattr(graphs, "_warm_shape", partial)
    with pytest.raises(RuntimeError, match="Incomplete FULL prefill"):
        graphs.warmup(runner, LoopLayout(3, True, True, True))
    assert not graphs.warmed_up and not graphs.warming_up
    assert not graphs.full_prefill_shapes and not graphs.prefill_plans and not graphs.entries
