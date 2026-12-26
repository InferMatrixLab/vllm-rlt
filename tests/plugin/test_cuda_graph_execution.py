from collections import deque
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.plugin._runner_helpers import _make_runner
from vllm_rlt.config import PrefillCapacity
from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan


def test_block_verify_graphs_respect_the_decode_token_limit(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

    monkeypatch.setattr(torch.cuda, "Stream", object)
    config = SimpleNamespace(
        additional_config={
            "rlt_self_speculation": True,
            "rlt_speculative_tokens": 8,
        },
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=[1, 2, 4, 8],
            prefill_cudagraph_capture_token_sizes=[8, 16, 32, 64],
            max_cudagraph_capture_size=128,
            max_decode_cudagraph_capture_tokens=40,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=128),
        model_config=SimpleNamespace(max_model_len=200),
    )
    graphs = LoopCudaGraphManager(config, CUDAGraphMode.FULL_AND_PIECEWISE)
    assert graphs.verify_sizes[9] == (1, 2, 4) and graphs.verify_sizes[5] == (1, 2, 4, 8)
    assert {9, 18, 36, 40} <= graphs.sizes and 72 not in graphs.sizes
    assert graphs._max_full_tokens == 40  # PIECEWISE prefill 64 is excluded.
    assert LoopCudaGraphManager(config, CUDAGraphMode.PIECEWISE)._max_full_tokens == 0
    assert graphs.get_padded_num_reqs(2, 9) is None
    graphs.full_verify_sizes = {9: (1, 4), 5: (1, 2, 8)}
    assert graphs.get_padded_num_reqs(2, 9) == 4
    assert graphs.get_padded_num_reqs(2, 5) == 2
    assert graphs.get_padded_num_reqs(5, 9) is None
    assert graphs.get_padded_num_reqs(2, 6) is None


def test_block_verification_reads_device_slots_and_masks_short_requests(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import speculative

    runner = _make_runner()
    runner.sampler = SimpleNamespace(
        sampling_states=SimpleNamespace(temperature=SimpleNamespace(np=np.array([0, 0.7, 0]))),
        compute_nans=False,
    )
    batch = SimpleNamespace(
        req_ids=["short", "long"],
        num_reqs=2,
        num_tokens=6,
        num_scheduled_tokens=torch.tensor([2, 4]),
        idx_mapping=torch.tensor([2, 0], dtype=torch.int32),
        idx_mapping_np=np.array([2, 0], dtype=np.int32),
        query_start_loc=torch.tensor([0, 2, 6], dtype=torch.int32),
    )
    runner.execute_model_state = SimpleNamespace(
        input_batch=batch,
        hidden_states=torch.tensor([7, 8, 11, 12, 13, 14]),
        cudagraph_stats=None,
    )
    runner._block_draft_token_ids = torch.tensor([[11, 99, 42], [0, 0, 0], [7, 8, 11]])
    monkeypatch.setattr(
        speculative,
        "_block_logits",
        lambda runner, hidden: torch.nn.functional.one_hot(hidden, 16).float(),
    )
    runner.main_stream = runner.output_copy_stream = None
    runner.check_ep_fault = False
    updates = []
    runner.postprocess_sampled = lambda *args: updates.append(args)
    monkeypatch.setattr(speculative, "AsyncOutput", lambda _, sampler, *args: sampler)

    output = speculative.verify_speculative_block(runner)
    assert output.num_sampled.tolist() == [2, 2]
    assert output.num_rejected.tolist() == [0, 2]
    assert output.sampled_token_ids[:, :2].tolist() == [[7, 8], [11, 12]]
    assert updates[0][0] is batch.idx_mapping
    assert runner.execute_model_state is None


def test_block_prepared_state_uses_the_corresponding_coda_route(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    monkeypatch.setattr(
        GPUModelRunner,
        "prepare_inputs",
        lambda self, output, state, *args: SimpleNamespace(req_ids=state.req_ids),
    )
    runner = _make_runner()
    runner._loop_cudagraph_manager = None
    runner._decode_pipeline = False
    runner.model = object()
    runner.pcp_manager = runner.ubatch_runner = runner.speculator = runner.fast_prefill = None
    runner.dcp_size = 1
    runner.req_states = SimpleNamespace(num_computed_tokens_np=[8])
    descriptor = object()
    span = LoopSpan("decode", 8, 1, 0, block_start=8)

    def prepare(op, span):
        batch = SimpleNamespace(
            req_ids=["decode"],
            idx_mapping_np=[0],
            num_scheduled_tokens=[span.token_count],
            is_prefilling_np=[False],
            has_prefill=False,
            num_draft_tokens_np=None,
        )
        step = LoopExecution(op, (span,), {}, {})
        step.explicit_positions = True
        token = loop_execution.set(step)
        try:
            return runner.prepare_inputs(None, batch, descriptor, 0)
        finally:
            loop_execution.reset(token)

    prepare(LoopOp.PRELUDE, span)
    assert not runner._loop_input_builder.prepared_batch.keep_model_state
    runner._loop_input_builder.self_speculation = True
    runner._loop_input_builder.clear_prepared_batch()

    entry = prepare(LoopOp.PRELUDE, span)
    prepared = runner._loop_input_builder.prepared_batch
    assert prepared.keep_model_state
    assert prepare(LoopOp.CORE, replace(span, propose_draft=True)) is entry
    continuation = Mock()
    prepared.packed_state = continuation
    assert prepare(LoopOp.CODA, replace(span, draft_coda=True)) is entry
    continuation.unpack.assert_called_once()
    assert prepared.packed_state is None

    verify = replace(span, token_count=3, depth=1)
    deep = prepare(LoopOp.CORE, verify)
    assert runner._loop_input_builder.prepared_batch.keep_model_state
    assert prepare(LoopOp.CODA, replace(verify, depth=2)) is deep
    assert prepare(LoopOp.PRELUDE, span) is not deep


def test_full_graph_replay_distinguishes_equal_token_widths_and_padded_verify(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor as Desc

    from vllm_rlt.worker.loop_execution import LoopExecution

    graphs, _, _, _, _ = _ordinary_tau_fixture(monkeypatch)
    graphs.sizes, runner = {10}, _make_runner()
    runner.parallel_config = SimpleNamespace(tensor_parallel_size=1, data_parallel_size=1)
    runner._loop_cudagraph_manager = graphs
    hidden, positions = torch.zeros((10, 4)), torch.arange(10)
    pad = runner._loop_input_builder._pad_graph_inputs
    kw = dict(stack_input_blocks=1, stack_output_blocks=0, positions_index=1)

    def run(reqs, width):
        spans = tuple(
            LoopSpan(str(i), 8, width, 1, block_start=8 if width > 1 else None) for i in range(reqs)
        )
        step = LoopExecution(LoopOp.CORE, spans, {}, {}, graphs)
        step.ordered_spans = spans
        if graphs.warming_up:
            step.is_uniform_decode = True
        else:
            live = reqs * width
            state = SimpleNamespace(num_tokens=live, has_prefill=False)
            in_desc = Desc(
                CUDAGraphMode.FULL if live == 10 and width == 1 else CUDAGraphMode.NONE, live, reqs
            )
            desc = pad(runner, step, state, in_desc, spans)
            if live == 10 and width == 1 and graphs.full_decode_sizes:
                assert desc is in_desc and step.cudagraph_mode_override is CUDAGraphMode.FULL
            if live < 10:
                assert (step.num_tokens_after_padding, desc.num_reqs, desc.max_query_len) == (
                    10,
                    5,
                    2,
                )
        args = (("core", 1), step, lambda *_: width, hidden, positions)
        return graphs.run(*args, mode=graphs.mode_for(step), **kw)

    assert [run(10 // w, w) for w in (1, 2, 5)] == [(1, True), (2, True), (5, True)]
    assert len(graphs.entries) == 3
    graphs.warming_up, graphs.warmed_up = False, True
    graphs.full_decode_sizes, graphs.full_verify_sizes = (10,), {2: (5,), 5: (2,)}
    assert [run(10, 1), run(4, 2), run(2, 5)] == [(1, True), (2, True), (5, True)]
    graphs.full_decode_sizes = ()
    assert run(10, 1) == (1, False)


def test_piecewise_graph_keeps_fixed_conv_addresses_and_live_attention():
    pytest.importorskip("vllm")
    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadata

    from vllm_rlt.models.inkling2.metadata import SconvGraphMetadata

    def conv(blocks):
        return InklingSconvMetadata(
            block_table=torch.tensor(blocks),
            slot_mapping=torch.tensor([1, 2, 3, 4]),
            seq_idx=torch.tensor([0, 0, 0, len(blocks) - 1]),
            query_start=torch.tensor([0, 0, 0, 3]),
        )

    single = conv([[1, 2]])
    bindings = SconvGraphMetadata({"conv": single, "alias": single}, max_reqs=3)
    fixed = bindings.stage({"conv": single, "alias": single})["conv"]

    mixed = conv([[5, 6], [7, 8]])
    attention = object()
    metadata = {"conv": mixed, "alias": mixed, "attention": attention}
    result = bindings.stage(metadata)
    assert result["conv"] is fixed and result["alias"] is fixed
    assert result["attention"] is attention
    assert bindings.stage(metadata) is result
    assert fixed.block_table.tolist() == [[5, 6], [7, 8], [0, 0]]
    assert fixed.seq_idx.tolist() == [0, 0, 0, 1]
    invalid = conv([[1], [2]])
    assert bindings.stage({"conv": invalid, "alias": invalid}) is None


def test_piecewise_graph_borrows_mrv2_table_rows_with_stable_addresses():
    pytest.importorskip("vllm")
    from dataclasses import replace

    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadata

    from vllm_rlt.models.inkling2.metadata import SconvGraphMetadata

    table = torch.arange(6).reshape(3, 2)
    offsets = torch.tensor([0, 0, 0, 3])
    slots = torch.arange(4)
    sequence = torch.zeros(4, dtype=torch.int32)
    captured = InklingSconvMetadata(table[:1], slots, sequence, offsets)
    storage = frozenset(
        tensor.untyped_storage().data_ptr() for tensor in (table, slots, sequence, offsets)
    )
    bindings = SconvGraphMetadata({"conv": captured}, max_reqs=3, persistent_storage=storage)

    live = replace(captured, block_table=table[:2])
    runtime = {"conv": live, "attn": object()}
    assert bindings.stage(runtime) is runtime
    assert bindings.stage({"conv": replace(live, block_table=table[1:])}) is None
    assert bindings.stage({"conv": replace(live, slot_mapping=slots.clone())}) is None


def test_worker_preserves_engine_graph_mode_for_scheduler(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config import get_current_vllm_config
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker import gpu_worker
    from vllm_rlt.worker.gpu_worker import LoopWorker

    selected_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=selected_mode),
        parallel_config=SimpleNamespace(data_parallel_size=1, pipeline_parallel_size=1),
        cache_config=object(),
    )

    def runner(worker_config, device, mode):
        assert get_current_vllm_config() is worker_config
        assert worker_config.compilation_config.cudagraph_mode is CUDAGraphMode.NONE
        assert worker_config.cache_config is config.cache_config
        assert mode is selected_mode
        return worker_config

    monkeypatch.setattr(gpu_worker, "LoopModelRunner", runner)
    worker = object.__new__(LoopWorker)
    worker.vllm_config = config
    worker.compilation_config = config.compilation_config
    worker.parallel_config = config.parallel_config
    worker.device = None

    assert worker._make_model_runner() is worker.vllm_config
    assert worker.compilation_config is worker.vllm_config.compilation_config
    assert config.compilation_config.cudagraph_mode is selected_mode


@pytest.mark.parametrize("variable", (True, False))
def test_warmup_shares_ordinary_graphs_and_covers_verification_depths(monkeypatch, variable):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager, LoopGraphCapture

    monkeypatch.setattr(torch.cuda, "Stream", object)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=[1, 2, 4, 8, 16],
            prefill_cudagraph_capture_token_sizes=[1, 64, 128, 256],
            max_cudagraph_capture_size=128,
            max_decode_cudagraph_capture_tokens=6,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=128),
        model_config=SimpleNamespace(max_model_len=100),
    )
    graphs = LoopCudaGraphManager(config, CUDAGraphMode.FULL_AND_PIECEWISE)
    graphs.verify_sizes = {9: (1, 2), 5: (1, 2)}
    shapes = []

    def warm_shape(runner, model_capture, layout, requests, tokens, prefill, loop_targets):
        assert model_capture is capture
        assert layout.has_prelude and layout.has_coda
        shapes.append((requests, tokens, prefill, loop_targets))
        is_verify = not prefill and tokens > requests
        entries = (
            max(loop_targets) - 1 + len(loop_targets)
            if is_verify
            else max(loop_targets) + 1 + len(loop_targets)
        )
        if not prefill and tokens in (4, 18):
            entries -= 1  # An incomplete bucket must not be used for FULL padding.
        mode = CUDAGraphMode.PIECEWISE if prefill else CUDAGraphMode.FULL
        for index in range(entries):
            graphs.entries[mode, index, tokens] = object()

    monkeypatch.setattr(graphs, "_warm_shape", warm_shape)
    from vllm_rlt.worker import cuda_graph

    monkeypatch.setattr(cuda_graph, "graph_capture", lambda *args: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: graphs.capture_stream)

    class VerifyCapture(LoopGraphCapture):
        def supports_verify(self, requests, query_len):
            return True

    capture = VerifyCapture()
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        model_state=SimpleNamespace(create_loop_graph_capture=lambda *args, **kwargs: capture),
    )
    graphs.warmup(runner, LoopLayout(3, True, True, variable))

    verify_targets = (3, 2) if variable else (3,)
    assert shapes == [(n, n, False, (3,)) for n in (6, 4, 2, 1)] + [
        (2, 128, True, (3,)),
        (1, 64, True, (3,)),
        (1, 1, True, (3,)),
    ] + [(n, n * width, False, verify_targets) for width in (9, 5) for n in (1, 2)]
    assert graphs.full_verify_sizes == {9: (1,), 5: (1, 2)}
    assert graphs.full_decode_sizes == (1, 2, 6)
    assert graphs.get_padded_num_reqs(3) == 6
    assert graphs.piecewise_sizes == (1, 64, 128)
    assert graphs.padded_piecewise_size(63) == 64
    assert graphs.padded_piecewise_size(65) == 128
    assert graphs.padded_piecewise_size(129) is None


def test_warm_shape_runs_verify_prelude_and_core0_eagerly(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker import cuda_graph
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager, LoopGraphCapture
    from vllm_rlt.worker.loop_execution import loop_execution

    monkeypatch.setattr(torch.cuda, "Stream", object)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=[2],
            prefill_cudagraph_capture_token_sizes=[],
            max_cudagraph_capture_size=16,
            max_decode_cudagraph_capture_tokens=16,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
        model_config=SimpleNamespace(max_model_len=64),
    )
    graphs = LoopCudaGraphManager(config, CUDAGraphMode.FULL_DECODE_ONLY)
    monkeypatch.setattr(
        cuda_graph,
        "prepare_inputs_to_capture",
        lambda *a, **k: SimpleNamespace(attn_metadata={}, slot_mappings={}),
    )
    monkeypatch.setattr(cuda_graph, "set_forward_context", lambda *a, **k: nullcontext())
    seen: list[tuple[LoopOp, int, CUDAGraphMode]] = []

    def fake_model(input_ids, positions):
        step = loop_execution.get()
        assert step is not None
        seen.append((step.op, step.spans[0].depth, graphs.mode_for(step)))

    t = torch.zeros(1)
    buf = SimpleNamespace(
        input_ids=torch.zeros(16, dtype=torch.long),
        positions=torch.zeros(16, dtype=torch.long),
        is_padding=torch.zeros(16, dtype=torch.bool),
        query_start_loc=t,
        seq_lens=t,
    )
    runner = SimpleNamespace(
        vllm_config=config,
        model_state=None,
        input_buffers=buf,
        block_tables=SimpleNamespace(slot_mappings=t, input_block_tables=()),
        attn_groups=None,
        kv_cache_config=None,
        pcp_manager=None,
        dcp_size=1,
        ubatch_runner=None,
        get_model=lambda: fake_model,
    )
    layout = LoopLayout(3, True, True, True)
    none, full = CUDAGraphMode.NONE, CUDAGraphMode.FULL
    graphs._warm_shape(runner, LoopGraphCapture(), layout, 2, 10, False, (3, 2))
    assert seen == [
        (LoopOp.PRELUDE, 0, none),
        (LoopOp.CORE, 0, none),
        (LoopOp.CORE, 1, full),
        (LoopOp.CORE, 2, full),
        (LoopOp.CODA, 0, full),
        (LoopOp.PRELUDE, 0, none),
        (LoopOp.CORE, 0, none),
        (LoopOp.CORE, 1, full),
        (LoopOp.CODA, 0, full),
    ]
    seen.clear()
    graphs._warm_shape(runner, LoopGraphCapture(), layout, 2, 2, False, (3,))
    assert [mode for _, _, mode in seen] == [full] * 5


def test_packed_graph_capture_leaves_the_serving_kv_view_unbound(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling2 import model_state

    allocations = []

    def packed_cache(model):
        cache = SimpleNamespace(available=True, model=model)
        allocations.append(cache)
        return cache

    monkeypatch.setattr(model_state, "PackedInklingCache", packed_cache)
    state = object.__new__(model_state.LoopInklingModelState)
    state.vllm_config = SimpleNamespace(kv_transfer_config=None, lora_config=None)
    profiling_model = object()
    state.model = SimpleNamespace(model=profiling_model)
    runner = SimpleNamespace(
        _prefill_pipeline=True,
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        fast_prefill=None,
        extensible_kv_cache=None,
        _supports_input_layout=lambda spans: True,
    )

    profile = state.create_loop_graph_capture(runner, has_prefill_shapes=True)
    assert profile.packed_cache.model is profiling_model
    assert state._packed_loop_cache is None

    live_model = object()
    state.model.model = live_model
    state.initialize_kv_cache(None, None)
    live = state.create_loop_graph_capture(runner, has_prefill_shapes=True)
    assert live.packed_cache.model is live_model
    assert state._packed_loop_cache is None
    assert state.can_pack_core() and len(allocations) == 3
    assert state._packed_loop_cache is allocations[2]
    assert state._packed_loop_cache.model is live_model
    state.initialize_kv_cache(None, None)
    assert state._packed_loop_cache is None


@pytest.mark.parametrize("has_outer_ops", [False, True])
def test_piecewise_capture_matches_native_dummy_rows(monkeypatch, has_outer_ops):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker import cuda_graph as loop_graph
    from vllm_rlt.worker.loop_execution import loop_execution

    def capture_inputs(requests, tokens, *args, max_query_len, **kwargs):
        assert (requests, tokens, max_query_len) == (2, 11, 6)
        return SimpleNamespace(attn_metadata=None, slot_mappings=None)

    def model(**kwargs):
        step = loop_execution.get()
        assert [span.token_count for span in step.ordered_spans] == [5, 6]
        assert step.max_model_len == 32
        calls.append(step.op)

    monkeypatch.setattr(loop_graph, "prepare_inputs_to_capture", capture_inputs)
    monkeypatch.setattr(loop_graph, "set_forward_context", lambda *args, **kwargs: nullcontext())
    inputs = SimpleNamespace(
        input_ids=torch.zeros(11),
        positions=torch.zeros(11),
        is_padding=torch.zeros(11, dtype=torch.bool),
    )
    runner = SimpleNamespace(
        get_model=lambda: model,
        input_buffers=inputs,
        vllm_config=None,
        model_state=None,
        block_tables=None,
        attn_groups=None,
        kv_cache_config=None,
        pcp_manager=None,
    )
    graphs = object.__new__(loop_graph.LoopCudaGraphManager)
    graphs.mode = CUDAGraphMode.FULL_AND_PIECEWISE
    graphs.config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=32))
    calls = []

    graphs._warm_shape(
        runner, None, LoopLayout(2, has_outer_ops, has_outer_ops, True), 2, 11, True, (2,)
    )

    expected = [LoopOp.CORE, LoopOp.CORE]
    if has_outer_ops:
        expected = [LoopOp.PRELUDE, *expected, LoopOp.CODA]
    assert calls == expected


@pytest.mark.parametrize(
    ("first_op", "early"),
    [(None, False), (LoopOp.PRELUDE, True), (LoopOp.CORE, True), (LoopOp.CODA, False)],
)
def test_forward_retires_the_oldest_uva_consumer_before_slot_reuse(monkeypatch, first_op, early):
    pytest.importorskip("vllm")
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu import buffer_utils
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_rlt.models.inkling2.model_state import LoopInklingModelState
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    calls = []
    capacity = 10
    event_ids = iter(range(capacity))
    stream = object()
    retired = set()
    last_reader = {}
    latest = None

    monkeypatch.setattr(buffer_utils, "is_uva_available", lambda: False)
    monkeypatch.setattr(buffer_utils, "is_pin_memory_available", lambda: False)
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    dense = buffer_utils.UvaBufferPool(1, torch.int32, capacity)
    sparse = buffer_utils.UvaBackedTensor(1, torch.int32, capacity)

    class Event:
        def __init__(self, *, blocking):
            assert blocking
            self.event_id = next(event_ids)

        def record(self, actual_stream):
            assert actual_stream is stream
            self.forward = latest
            calls.append(("record", self.event_id))

        def synchronize(self):
            retired.add(self.forward)
            calls.append(("wait", self.event_id))

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(GPUModelRunner, "main_stream", property(lambda self: stream))
    model_state = object.__new__(LoopInklingModelState)

    def prepare_inputs(self, *args):
        calls.append(("prepare", 0))
        return {}

    def execute_model(self, plan, **kwargs):
        nonlocal latest
        latest = plan
        # Block counts rotate every step. Admission mirrors can retain a view
        # across steps and start at a different slot after construction.
        dense_ptr = dense.copy_to_uva([plan]).data_ptr()
        if dense_ptr in last_reader:
            assert last_reader[dense_ptr] in retired
        last_reader[dense_ptr] = plan
        if plan % 2 == 0:
            sparse.copy_to_uva()
            if sparse.gpu.data_ptr() in last_reader:
                assert last_reader[sparse.gpu.data_ptr()] in retired
        last_reader[sparse.gpu.data_ptr()] = plan
        if plan == 0:
            model_state.prepare_inputs(None, None)
        calls.append(("submit", plan))

    monkeypatch.setattr(DefaultModelState, "prepare_inputs", prepare_inputs)
    monkeypatch.setattr(GPUModelRunner, "execute_model", execute_model)
    runner = _make_runner()
    runner.model = object()
    runner.ubatch_runner = None
    runner._early_uva_release = True
    runner._uva_capacity = capacity
    runner._uva_pending_events = deque()
    runner._uva_current_event = None

    step = LoopExecution(first_op, (), {}, {}) if first_op is not None else None
    context = loop_execution.set(step)
    try:
        runner._submit_forward(0)
    finally:
        loop_execution.reset(context)
    prefix = (
        [("prepare", 0), ("record", 0), ("submit", 0)] if early else [("prepare", 0), ("submit", 0)]
    )
    assert calls == prefix

    # Submit more than two complete turns. Events follow physical forwards,
    # including the Coda whose sampling reads the same main-stream inputs.
    for submission in range(1, 2 * capacity + 2):
        calls.clear()
        runner._submit_forward(submission)
        expected = []
        if submission != 1 or not early:
            expected.append(("record", (submission - 1) % capacity))
        if submission >= capacity:
            expected.append(("wait", submission % capacity))
        assert calls == [*expected, ("submit", submission)]


@pytest.mark.parametrize(
    ("extensible", "layout_name", "grouped"),
    (
        (True, "LBNHC", True),
        (True, "LBHNC", True),
        (True, "BLNHC", False),
        (True, "LHBNC", False),
        (False, "LBNHC", False),
    ),
)
def test_compact_core_warmup_matches_committed_kv_storage(
    monkeypatch, extensible, layout_name, grouped
):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_rlt.models.inkling2 import model_state, packed_core_graph
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

    monkeypatch.setattr(torch.cuda, "Stream", object)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout[layout_name]
        ),
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=[],
            prefill_cudagraph_capture_token_sizes=[8, 16],
            max_cudagraph_capture_size=16,
            max_decode_cudagraph_capture_tokens=None,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=16),
        model_config=SimpleNamespace(max_model_len=16),
        kv_transfer_config=None,
        lora_config=None,
    )
    state = object.__new__(model_state.LoopInklingModelState)
    state.vllm_config = config
    layer = SimpleNamespace(attn_norm=SimpleNamespace(weight=torch.empty(4)))
    state.model = SimpleNamespace(model=SimpleNamespace(layers=[layer], loop_core=range(1)))
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        _prefill_pipeline=True,
        _supports_input_layout=lambda spans: True,
        extensible_kv_cache=object() if extensible else None,
        fast_prefill=None,
        model_state=state,
        model_config=SimpleNamespace(dtype=torch.float32),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    graphs = LoopCudaGraphManager(config, CUDAGraphMode.FULL_AND_PIECEWISE)
    from vllm_rlt.worker import cuda_graph

    monkeypatch.setattr(cuda_graph, "graph_capture", lambda *args: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: graphs.capture_stream)
    packed_cache = SimpleNamespace(available=True)
    monkeypatch.setattr(model_state, "PackedInklingCache", lambda model: packed_cache)
    monkeypatch.setattr(graphs, "_warm_shape", lambda *args: None)
    monkeypatch.setattr(graphs, "_capture_core_graph", lambda *args: object())
    replayed = []
    monkeypatch.setattr(graphs, "_replay_core_graph", lambda tokens, *args: replayed.append(tokens))

    def packed_buffers(runner, model, cache, tokens):
        assert cache is packed_cache
        return SimpleNamespace(
            warm_initial_inputs=lambda: None,
            forward=lambda: None,
            stage_replay_inputs=lambda positions, execution: True,
            copy_replay_outputs=lambda _: None,
        )

    monkeypatch.setattr(packed_core_graph, "PackedCoreGraphBuffers", packed_buffers)
    graphs.warmup(runner, LoopLayout(3, True, True, True))

    assert sorted(graphs.compact_core_graphs) == ([8, 16] if grouped else [])
    assert sorted(graphs.packed_core_graphs) == ([] if grouped else [8, 16])
    assert graphs.padded_compact_size(9, packed=False) == (16 if grouped else None)
    assert graphs.padded_compact_size(9, packed=True) == 16
    assert graphs.replay_compact_core(16) is grouped
    assert graphs.replay_packed_core(torch.empty(16), object()) is not grouped
    assert replayed == [16]


def _ordinary_tau_fixture(monkeypatch):
    from vllm_rlt.models.inkling2.model import LoopInklingForConditionalGeneration
    from vllm_rlt.worker import cuda_graph
    from vllm_rlt.worker.loop_execution import LoopExecution

    mode = cuda_graph.CUDAGraphMode
    context = SimpleNamespace(
        attn_metadata={}, is_padding=None, cudagraph_runtime_mode=mode.NONE, batch_descriptor=None
    )
    monkeypatch.setattr(cuda_graph, "get_forward_context", lambda: context)
    stream = SimpleNamespace(wait_stream=lambda other: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())

    class Wrapper:
        def __init__(self, function, config, graph_mode, *args):
            self.function = function
            self.captured = False

        def __call__(self, *args):
            if not self.captured:
                self.output = self.function(*args)
                self.captured = context.cudagraph_runtime_mode is not mode.NONE
            return self.output

    monkeypatch.setattr(cuda_graph, "CUDAGraphWrapper", Wrapper)
    monkeypatch.setattr(cuda_graph, "BreakableCUDAGraphWrapper", Wrapper)
    graphs = object.__new__(cuda_graph.LoopCudaGraphManager)
    graphs.config = None
    graphs.mode = mode.FULL_AND_PIECEWISE
    graphs.sizes = {1, 2}
    graphs.entries = {}
    graphs._full_layout_ids = {}
    graphs.warming_up = True
    graphs.warmed_up = False
    graphs.capture_stream = stream
    graphs._capture_stacks = {}
    metadata = SimpleNamespace(reject=False)
    metadata.stage = lambda value: None if metadata.reject else value
    graphs._capture_metadata = metadata
    position_buffer = torch.arange(2)
    graphs._capture_inputs = SimpleNamespace(positions=position_buffer)

    calls = []

    def log_scaling(positions):
        calls.append(positions.tolist())
        return positions.to(torch.float32) + 1

    adapter = SimpleNamespace(
        model=SimpleNamespace(block_size=1, _log_scaling_tau=log_scaling),
        _coda_mlp_padding=lambda step, positions: None,
        _run_layers=lambda *args: (0, args[-3]),
    )
    execute = LoopInklingForConditionalGeneration._execute_layers

    def run(positions, *, scale=True, prefill=False, graph=graphs):
        span = LoopSpan("row", 0, positions.numel(), 0, prefill=prefill)
        step = LoopExecution(LoopOp.CODA, (span,), {}, {}, graph)
        step.ordered_spans = (span,)
        step.is_uniform_decode = not prefill
        return execute(
            adapter,
            step,
            range(1),
            0,
            position_buffer,
            0,
            None,
            None,
            1,
            0,
            positions,
            scale,
            (),
        )[1]

    return graphs, context, position_buffer, calls, run


def test_full_tau_captures_without_staging_and_falls_back_once(monkeypatch):
    pytest.importorskip("vllm")
    graphs, _, positions, calls, run = _ordinary_tau_fixture(monkeypatch)
    assert run(positions[:1]).tolist() == [1.0]
    assert calls == [[0], [0]]
    ((key, entry),) = graphs.entries.items()
    assert key[1][-1] is True and key[2] == 1
    assert entry.borrowed_positions and entry.inputs[4] is None
    graphs.warming_up = False
    positions[0] = 9
    run(positions[:1])
    assert calls == [[0], [0]]
    assert run(positions[:1], scale=False) is None
    assert len(calls) == 2
    assert run(positions[:1].clone()).tolist() == [10.0]
    assert calls[-1] == [9] and len(calls) == 3
    graphs._capture_metadata.reject = True
    assert run(positions[:1]).tolist() == [10.0]
    assert calls[-1] == [9] and len(calls) == 4
    graphs._capture_metadata.reject = False
    assert run(positions).tolist() == [10.0, 2.0]
    assert calls[-1] == [9, 1] and len(calls) == 5


def test_identity_graph_does_not_match_scaled_and_piecewise_still_stages_tau(monkeypatch):
    pytest.importorskip("vllm")
    graphs, _, positions, calls, run = _ordinary_tau_fixture(monkeypatch)
    assert run(positions[:1], scale=False) is None
    graphs.warming_up = False
    assert run(positions[:1]).tolist() == [1.0]
    assert calls == [[0]]
    graphs.warming_up = True
    assert run(positions, prefill=True).tolist() == [1.0, 2.0]
    assert calls == [[0], [0, 1]]
    entry = tuple(graphs.entries.values())[-1]
    assert entry.inputs[4].tolist() == [1.0, 2.0]
    assert run(positions, graph=None).tolist() == [1.0, 2.0]
    assert calls == [[0], [0, 1], [0, 1]]


def test_full_tau_uses_staged_positions_when_capture_cannot_borrow(monkeypatch):
    pytest.importorskip("vllm")
    graphs, _, positions, calls, run = _ordinary_tau_fixture(monkeypatch)
    graphs._capture_inputs = None
    assert run(positions).tolist() == [1.0, 2.0]
    (entry,) = graphs.entries.values()
    assert not entry.borrowed_positions
    assert entry.inputs[3].data_ptr() != positions.data_ptr()
    graphs.warming_up = False
    run(torch.tensor([7, 9]))
    assert calls == [[0, 1], [0, 1]]
    assert entry.inputs[3].tolist() == [7, 9]


def _prepared_replay(monkeypatch, mode_name="FULL", *, borrow=True):
    pytest.importorskip("vllm")
    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadata

    from vllm_rlt.models.inkling2.metadata import SconvGraphMetadata
    from vllm_rlt.worker import cuda_graph
    from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch

    graphs, context, _, _, _ = _ordinary_tau_fixture(monkeypatch)
    mode = getattr(cuda_graph.CUDAGraphMode, mode_name)
    owner = SimpleNamespace(positions=torch.arange(4), is_padding=torch.zeros(4, dtype=torch.bool))
    inputs = (torch.zeros(3, 2, 2), torch.arange(8.0)[:4].view(2, 2), None, owner.positions[:2])
    context.is_padding = owner.is_padding[:2]
    graphs._capture_inputs = owner if borrow else None
    conv = InklingSconvMetadata(torch.zeros(2, 1), torch.zeros(2), torch.zeros(2), torch.zeros(2))
    metadata = {"conv": conv}
    context.attn_metadata = metadata
    monkeypatch.setattr(cuda_graph, "_metadata_fields", lambda value: vars(value).items())
    if mode is cuda_graph.CUDAGraphMode.FULL:
        graphs._capture_metadata = cuda_graph._FullGraphMetadata(metadata)
    else:
        graphs._capture_metadata = SconvGraphMetadata(metadata, 2)
    step = LoopExecution(LoopOp.CORE, (LoopSpan("row", 0, 2, 0),), {}, {}, graphs)
    step.ordered_spans = step.spans

    def run(args=inputs, body=lambda *_: "eager"):
        output, used_graph = graphs.run(
            ("core", 0),
            step,
            body,
            *args,
            mode=mode,
            stack_input_blocks=1,
            stack_output_blocks=0,
            positions_index=3,
        )
        assert used_graph == (output != "eager")
        return output

    assert run(body=lambda *_: "graph") == "graph"
    graphs.warming_up = False
    (entry,) = graphs.entries.values()
    context.attn_metadata = dict(metadata)
    step.prepared_batch = PreparedBatch(
        (), None, SimpleNamespace(num_tokens=2), attn_metadata=context.attn_metadata
    )
    assert run() == "graph"
    return SimpleNamespace(
        run=run, graphs=graphs, ctx=context, step=step, entry=entry, inputs=inputs, owner=owner
    )


@pytest.mark.parametrize("mode", ("FULL", "PIECEWISE"))
def test_prepared_graph_hit_uses_live_views_and_only_stages_input_data(monkeypatch, mode):
    case = _prepared_replay(monkeypatch, mode)

    def unexpected(*_):
        pytest.fail("a prepared hit repeated graph lookup or metadata staging")

    from vllm_rlt.worker import cuda_graph

    monkeypatch.setattr(cuda_graph, "_metadata_layout", unexpected)
    monkeypatch.setattr(cuda_graph, "_graph_input_layout", unexpected)
    monkeypatch.setattr(case.entry, "matches_borrowed_inputs", unexpected)
    staged = case.entry.metadata.stage(case.ctx.attn_metadata)
    metadata_tensors = tuple(vars(staged["conv"]).values())
    versions = [tensor._version for tensor in metadata_tensors]
    monkeypatch.setattr(case.entry, "forward", lambda *_: case.ctx.attn_metadata)
    stack, values, _, positions = case.inputs
    stack.fill_(10)
    values.add_(7)
    case.entry.inputs[0][1:].fill_(-1)
    case.ctx.is_padding = case.owner.is_padding[:2]
    assert case.run((stack[:], values[:], None, positions[:])) is staged
    assert [tensor._version for tensor in metadata_tensors] == versions
    assert torch.equal(case.entry.inputs[0][0], stack[0])
    assert (case.entry.inputs[0][1:] == -1).all()
    assert torch.equal(case.entry.inputs[1], values)
    (variant_key,) = case.step.prepared_batch.graph_cache.hits
    (entry_key,) = case.graphs.entries
    assert variant_key == entry_key[:4] and variant_key[3] == (2 if mode == "FULL" else None)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("storage", "graph"),
        ("offset", "graph"),
        ("rebind", "graph"),
        ("shape", "eager"),
        ("stride", "eager"),
        ("dtype", "eager"),
        ("optional", "eager"),
    ],
)
def test_prepared_graph_revalidates_changed_input_view(monkeypatch, change, expected):
    case = _prepared_replay(monkeypatch)
    args = list(case.inputs)
    source = args[1]
    if change == "storage":
        args[1] = source.clone().fill_(19)
    elif change == "offset":
        args[1] = source.as_strided((2, 2), (2, 1), 1)
    elif change == "rebind":
        source.set_(torch.full_like(source, 23))
    elif change == "shape":
        args[1] = source.reshape(1, 4)
    elif change == "stride":
        args[1] = source.T
    elif change == "dtype":
        args[1] = source.view(torch.int32)
    else:
        args[2] = source

    lookup = Mock(wraps=case.graphs._entry_key)
    monkeypatch.setattr(case.graphs, "_entry_key", lookup)
    assert case.run(args) == expected
    lookup.assert_called_once()
    if expected == "graph":
        assert torch.equal(case.entry.inputs[1], args[1])


@pytest.mark.parametrize("borrow", (True, False))
def test_prepared_graph_revalidates_padding_and_positions(monkeypatch, borrow):
    case = _prepared_replay(monkeypatch, borrow=borrow)
    # Equal layout, different address. Borrowed buffers must reject it,
    # owned buffers must copy the current values even on successive hits.
    case.ctx.is_padding = case.owner.is_padding[1:3]
    case.ctx.is_padding[0] = True
    assert case.run() == ("eager" if borrow else "graph")
    if not borrow:
        assert case.entry.padding.tolist() == [True, False]
        case.ctx.is_padding.logical_not_()
        assert case.run() == "graph"
        assert case.entry.padding.tolist() == [False, True]
    case.ctx.is_padding = case.owner.is_padding[:2]
    positions = case.owner.positions[1:3]
    assert case.run((*case.inputs[:3], positions)) == ("eager" if borrow else "graph")
    if not borrow:
        assert torch.equal(case.entry.inputs[3], positions)
    case.ctx.is_padding = None
    assert case.run() == "eager"


@pytest.mark.parametrize("mode", ("FULL", "PIECEWISE"))
def test_prepared_graph_refreshes_replaced_or_displaced_metadata(monkeypatch, mode):
    case = _prepared_replay(monkeypatch, mode)
    prepared = case.step.prepared_batch
    original = prepared.attn_metadata
    conv = original["conv"]
    other = {"conv": replace(conv, slot_mapping=torch.full_like(conv.slot_mapping, 7))}
    case.ctx.attn_metadata = other
    # A forward outside this prepared batch uses the same capture buffers.
    assert case.run() == "graph"
    staged = case.entry.metadata.stage(other)["conv"]
    assert staged.slot_mapping.tolist() == [7, 7]
    case.ctx.attn_metadata = original
    assert case.run() == "graph"
    assert staged.slot_mapping.tolist() == [0, 0]

    # Replace the metadata on the same PreparedBatch, including an uncaptured shape.
    prepared.attn_metadata = case.ctx.attn_metadata = {
        "conv": replace(conv, slot_mapping=torch.ones(3))
    }
    assert case.run() == "eager"
    prepared.attn_metadata = case.ctx.attn_metadata = other
    assert case.run() == "graph"
    assert staged.slot_mapping.tolist() == [7, 7]


def test_clearing_prepared_batch_releases_graph_hits(monkeypatch):
    case = _prepared_replay(monkeypatch)
    from vllm_rlt.worker.input_batch import LoopInputBuilder

    builder = LoopInputBuilder()
    old = builder.prepared_batch = case.step.prepared_batch
    assert old.graph_cache.hits
    builder.clear_prepared_batch()
    assert builder.prepared_batch is None and old.graph_cache is None
    case.step.prepared_batch = replace(old)
    lookup = Mock(wraps=case.graphs._entry_key)
    monkeypatch.setattr(case.graphs, "_entry_key", lookup)
    assert case.run() == "graph"
    lookup.assert_called_once()


def test_prepared_graph_selects_each_captured_metadata_layout(monkeypatch):
    case = _prepared_replay(monkeypatch)
    from vllm_rlt.worker.cuda_graph import _FullGraphMetadata

    prepared = case.step.prepared_batch
    first = prepared.attn_metadata
    second = {"conv": replace(first["conv"], slot_mapping=torch.ones(3))}
    case.graphs.warming_up = True
    lookup = Mock(wraps=case.graphs._entry_key)
    monkeypatch.setattr(case.graphs, "_entry_key", lookup)
    assert case.run() == "graph"
    lookup.assert_called_once()
    case.graphs._capture_metadata = _FullGraphMetadata(second)
    prepared.attn_metadata = case.ctx.attn_metadata = second
    assert case.run(body=lambda *_: "second graph") == "second graph"
    case.graphs.warming_up = False
    assert case.run() == "second graph"
    prepared.attn_metadata = case.ctx.attn_metadata = first
    assert case.run() == "graph"


def test_warmup_wraps_capture_in_distributed_graph_capture(monkeypatch):
    pytest.importorskip("vllm")
    from contextlib import contextmanager

    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker import cuda_graph
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager, LoopGraphCapture

    class FakeStream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            assert other is not self, "stream must not wait on itself"
            events.append(("wait", self.name, other.name))

    capture_stream = FakeStream("capture")
    caller_stream = FakeStream("caller")
    monkeypatch.setattr(torch.cuda, "Stream", lambda: capture_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: caller_stream)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=[1, 2],
            prefill_cudagraph_capture_token_sizes=[8],
            max_cudagraph_capture_size=16,
            max_decode_cudagraph_capture_tokens=4,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
        model_config=SimpleNamespace(max_model_len=64),
    )
    graphs = LoopCudaGraphManager(config, CUDAGraphMode.FULL_AND_PIECEWISE)
    events = []
    fake_device = torch.device("cpu")

    @contextmanager
    def fake_graph_capture(device, stream):
        assert device == fake_device
        assert stream is capture_stream
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    monkeypatch.setattr(cuda_graph, "graph_capture", fake_graph_capture)
    monkeypatch.setattr(cuda_graph, "_configure_full_graph_builders", lambda *args: None)
    monkeypatch.setattr(
        graphs,
        "_warm_shape",
        lambda *args: events.append(("warm", args[4], args[5])) or True,
    )
    runner = SimpleNamespace(
        device=fake_device,
        model_state=SimpleNamespace(
            create_loop_graph_capture=lambda *args, **kwargs: LoopGraphCapture()
        ),
    )
    graphs.warmup(runner, LoopLayout(2, True, True, False))
    assert events[0] == "enter"
    assert events[-2:] == ["exit", ("wait", "caller", "capture")]
    assert ("warm", 2, False) in events and ("warm", 8, True) in events

    # Exception during capture must still exit graph_capture, sync back to
    # caller_stream, and clear warming_up.
    events.clear()

    def fail_warm(*args):
        events.append("fail")
        graphs.entries["partial"] = object()
        graphs.prefill_plans[PrefillCapacity(8, 1)] = object()
        graphs._capture_inputs = object()
        graphs._capture_metadata = object()
        raise RuntimeError("capture failed")

    monkeypatch.setattr(graphs, "_warm_shape", fail_warm)
    with pytest.raises(RuntimeError, match="capture failed"):
        graphs.warmup(runner, LoopLayout(2, True, True, False))
    assert events == ["enter", "fail", "exit", ("wait", "caller", "capture")]
    assert not graphs.warming_up
    assert not graphs.warmed_up and not graphs.entries and not graphs.prefill_plans
    assert graphs._capture_inputs is graphs._capture_metadata is None


@pytest.mark.parametrize("mode_name", ("FULL", "PIECEWISE"))
def test_run_defers_graph_replay_until_after_warmup(monkeypatch, mode_name):
    case = _prepared_replay(monkeypatch, mode_name)
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker import cuda_graph

    mode = getattr(CUDAGraphMode, mode_name)
    calls = {"eager": 0, "capture": 0, "replay": 0}
    registered = False

    class GuardedWrapper:
        def __init__(self):
            self.captured = False

        def __call__(self, *args):
            runtime_mode = case.ctx.cudagraph_runtime_mode
            if runtime_mode is CUDAGraphMode.NONE:
                calls["eager"] += 1
                return "eager-run"
            assert runtime_mode is mode
            if not self.captured:
                self.captured = True
                calls["capture"] += 1
                return "captured"
            assert registered, "graph replayed before graph_capture() registered IPC buffers"
            calls["replay"] += 1
            return "replayed"

    wrapper = GuardedWrapper()

    class NoSelfWaitStream:
        def wait_stream(self, other):
            pytest.fail(f"unexpected stream wait while already on capture_stream: {other}")

    capture_stream = NoSelfWaitStream()
    case.graphs.capture_stream = capture_stream
    case.graphs.warming_up = True
    case.graphs.entries.clear()
    case.step.prepared_batch = None
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: capture_stream)
    monkeypatch.setattr(
        cuda_graph,
        "_GraphEntry",
        lambda *args, **kwargs: SimpleNamespace(
            inputs=case.entry.inputs,
            padding=case.entry.padding,
            borrowed_padding=case.entry.borrowed_padding,
            metadata=case.entry.metadata,
            batch_descriptor=case.entry.batch_descriptor,
            matches_borrowed_inputs=lambda *a: True,
            stage_inputs=lambda *a: None,
            forward=wrapper,
        ),
    )

    # First call during warmup: eager warmup + single capture, zero replay.
    assert case.run(body=lambda *_: "captured") == "captured"
    assert calls == {"eager": 1, "capture": 1, "replay": 0}

    # Cached hit while still inside warmup (before IPC registration): must run
    # eager runnable rather than replaying the un-registered graph.
    assert case.run() == "eager-run"
    assert calls == {"eager": 2, "capture": 1, "replay": 0}

    # Once graph_capture() exits and IPC buffers are registered, replay runs.
    registered = True
    case.graphs.warming_up = False
    assert case.run() == "replayed"
    assert calls == {"eager": 2, "capture": 1, "replay": 1}


def _tp_runner(tp=2):
    runner = _make_runner()
    runner.parallel_config = SimpleNamespace(
        tensor_parallel_size=tp,
        world_size=tp,
        data_parallel_size=1,
        distributed_executor_backend="mp",
        enable_expert_parallel=False,
    )
    runner.vllm_config = SimpleNamespace(
        parallel_config=runner.parallel_config,
        speculative_config=None,
        kv_transfer_config=None,
        lora_config=None,
        additional_config={},
    )
    runner.fast_prefill = None
    runner._supports_input_layout = lambda _: True
    runner.model_state = SimpleNamespace(supports_tp_graph_padding=lambda _: True)
    return runner


@pytest.mark.parametrize("case", ["subset", "layout", "variant", "mode", "local_veto", "peer_veto"])
def test_tp_uses_only_complete_compatible_captures(monkeypatch, case):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker import parallel_graph
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

    runner = _tp_runner(tp=8)
    layout = LoopLayout(2, True, True, False)
    graphs = object.__new__(LoopCudaGraphManager)
    graphs.mode = CUDAGraphMode.FULL_AND_PIECEWISE
    graphs.warmed_up = False
    graphs.full_decode_sizes = (2, 4)
    graphs.piecewise_sizes = (4, 8)
    graphs.entries = {}
    full, piece = CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE
    ops = [(LoopOp.PRELUDE, 0), (LoopOp.CORE, 0), (LoopOp.CORE, 1), (LoopOp.CODA, 0)]
    for mode, n in [(full, 2), (full, 4), (piece, 4), (piece, 8)]:
        for op in ops:
            # Missing the second CORE capture is not a usable bucket.
            if mode == piece and n == 8 and op == (LoopOp.CORE, 1):
                continue
            key = mode, op, n, 1 if mode is full else None, ("buf", n), 7, None
            graphs.entries[key] = SimpleNamespace(operation=op, metadata_layout=("conv", n))
    assert not graphs.capture_inventory(layout)  # profile only
    graphs.warmed_up = True
    peer = graphs.capture_inventory(layout)
    assert set(peer) == {(full, 2), (full, 4), (piece, 4)}
    if case == "local_veto":
        runner.model_state.supports_tp_graph_padding = lambda _: False
    elif case == "subset":
        del peer[full, 4]
    elif case in ("layout", "variant"):
        changed = list(peer[full, 4].pop())
        changed[-1 if case == "layout" else 1] = ("different",)
        peer[full, 4].add(tuple(changed))

    group = object()
    monkeypatch.setattr(parallel_graph, "get_tp_group", lambda: SimpleNamespace(cpu_group=group))

    def gather(inventories, local, **kwargs):
        assert (local is None) == (case == "local_veto")
        assert len(inventories) == 8 and kwargs["group"] is group
        mode = piece if case == "mode" else graphs.mode
        inventories[:] = [local] * 7 + [None if case == "peer_veto" else (mode, peer)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    assert parallel_graph.coordinate_tp_graphs(runner, graphs, layout)
    veto = case in ("local_veto", "peer_veto", "mode")
    assert graphs.full_decode_sizes == (() if veto else (2,))
    assert graphs.piecewise_sizes == (() if veto else (4,))


@pytest.mark.parametrize("case", ["mp", "speculation", "external", "transfer", "dp", "layout"])
def test_tp_graph_execution_requirements(case):
    pytest.importorskip("vllm")
    from vllm_rlt.worker.parallel_graph import _supports_tp_graphs

    runner = _tp_runner()
    if case == "speculation":
        runner.vllm_config.additional_config = {"rlt_self_speculation": True}
    elif case == "external":
        runner.parallel_config.distributed_executor_backend = "external_launcher"
    elif case == "transfer":
        runner.vllm_config.kv_transfer_config = object()
    elif case == "dp":
        runner.parallel_config.data_parallel_size = 2
    elif case == "layout":
        runner._supports_input_layout = lambda _: False
    assert _supports_tp_graphs(runner) is (case == "mp")


@pytest.mark.parametrize("mode", ["FULL", "PIECEWISE"])
@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("miss", ["dispatch", "entry", "metadata", "borrowed"])
def test_tp_replay_never_launches_local_eager_work(monkeypatch, mode, exact, miss):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    case = _prepared_replay(monkeypatch, mode)
    case.graphs.config = _tp_runner().vllm_config
    case.step.cudagraph_mode_override = getattr(CUDAGraphMode, mode)
    if not exact:
        case.step.num_tokens_after_padding = 2
        case.step.prepared_batch.input_batch.num_tokens = 1
    case.step.prepared_batch.graph_cache = None
    if miss == "dispatch":
        case.graphs.sizes = frozenset()
    elif miss == "entry":
        case.graphs.entries.clear()
    elif miss == "metadata":
        monkeypatch.setattr(case.entry.metadata, "stage", lambda *_: None)
    else:
        monkeypatch.setattr(case.entry, "matches_borrowed_inputs", lambda *_: False)
    with pytest.raises(SystemExit, match="TP graph replay failed"):
        case.run(body=lambda *_: pytest.fail("rank launched eager collectives"))


@pytest.mark.parametrize("case", ["varloop", "fixed", "backend", "shared_kv"])
def test_inkling_tp_padding_qualifies_model_and_cache_owners(case):
    pytest.importorskip("vllm")
    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvBackend
    from vllm.models.inkling2.nvidia.attention import Inkling2AttentionBackend

    from vllm_rlt.models.inkling2.model_state import LoopInklingModelState
    from vllm_rlt.worker.parallel_graph import _supports_tp_graphs

    runner = _tp_runner()
    text = SimpleNamespace(
        model_type="inkling2_loop_text",
        loop_config={"is_varloop": case != "fixed"},
        num_loop_passes=4,
        loop_share_cache=case == "shared_kv",
    )
    runner.model_state = object.__new__(LoopInklingModelState)
    runner.model_state.vllm_config = runner.vllm_config
    runner.vllm_config.model_config = SimpleNamespace(hf_text_config=text)
    backends = [Inkling2AttentionBackend, object if case == "backend" else InklingSconvBackend]
    runner.attn_groups = [[SimpleNamespace(backend=b)] for b in backends]
    assert LoopLayout.from_model_config(runner.vllm_config.model_config).self_speculation
    assert _supports_tp_graphs(runner) is (case in ("fixed", "varloop"))


def test_non_output_rank_propagates_replay_failure_through_mp_rpc(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.executor.multiproc_executor import WorkerProc

    case = _prepared_replay(monkeypatch)
    case.graphs.config = _tp_runner().vllm_config
    case.step.cudagraph_mode_override = CUDAGraphMode.FULL
    case.graphs.sizes = frozenset()
    worker = SimpleNamespace(
        execute_model=lambda: case.run(body=lambda *_: pytest.fail("unexpected eager launch"))
    )
    process = SimpleNamespace(rank=1, worker=worker, handle_output=lambda *_: pytest.fail("reply"))
    with pytest.raises(SystemExit, match="TP graph replay failed"):
        WorkerProc._execute_worker_rpc(process, ("execute_model", (), {}, 0))


def test_capacity_isolates_prepared_and_global_entries_and_ignores_first_row(monkeypatch):
    case = _prepared_replay(monkeypatch)
    step = case.step
    step.prefill_capacity = PrefillCapacity(2, 1)
    assert case.run() == "eager"
    step.prefill_capacity = None
    assert case.run() == "graph"
    step.prefill_capacity = PrefillCapacity(128, 2)
    step.num_tokens_after_padding = 128
    case.graphs.sizes = {2, 128}

    def set_lengths(*lengths):
        step.spans = step.ordered_spans = tuple(
            LoopSpan(str(i), 0, n, 0, prefill=True) for i, n in enumerate(lengths)
        )

    case.graphs.warming_up = True
    set_lengths(64, 64)
    assert case.run(body=lambda *_: "capacity") == "capacity"
    case.graphs.warming_up = False
    set_lengths(43, 73)
    assert case.run() == "capacity"
    set_lengths(123)
    assert case.run() == "capacity"
    step.prepared_batch.graph_cache = None
    set_lengths(73, 43)
    assert case.run() == "capacity"
    step.prefill_capacity = PrefillCapacity(128, 3)
    assert case.run() == "eager"


def test_capacity_requires_complete_compatible_rank_plans(monkeypatch):
    from weakref import ref

    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker import parallel_graph
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
    from vllm_rlt.worker.prefill import CapacityVariant

    graphs = object.__new__(LoopCudaGraphManager)
    graphs.mode = CUDAGraphMode.FULL_AND_PIECEWISE
    graphs.warmed_up = True
    graphs.piecewise_sizes = ()
    graphs.full_decode_sizes = (64, 128, 256)
    graphs.captured_prefill_capacities = (
        PrefillCapacity(64, 1),
        PrefillCapacity(128, 2),
        PrefillCapacity(256, 2),
    )
    graphs.prefill_plans = {
        cap: torch.zeros(cap.tokens) for cap in graphs.captured_prefill_capacities
    }
    rejected = ref(graphs.prefill_plans[PrefillCapacity(128, 2)])
    graphs.entries = {}
    layout = LoopLayout(3, True, True, True)
    for capacity in graphs.captured_prefill_capacities:
        n = capacity.tokens
        for op in [(LoopOp.PRELUDE, 0), *((LoopOp.CORE, d) for d in range(3)), (LoopOp.CODA, 0)]:
            for variant in (op, CapacityVariant(capacity, op)):
                if variant != op and n == 256 and op == (LoopOp.CORE, 2):
                    continue
                key = CUDAGraphMode.FULL, variant, n, 1 if variant == op else None, (), 7, None
                graphs.entries[key] = SimpleNamespace(
                    operation=op,
                    metadata_layout=(n,),
                    metadata=graphs.prefill_plans[capacity] if variant != op else None,
                )

    def gather(out, local, group):
        peer = local[1].copy()
        assert (CUDAGraphMode.FULL, PrefillCapacity(256, 2)) not in peer
        del peer[CUDAGraphMode.FULL, PrefillCapacity(128, 2)]
        out[:] = [local, (local[0], peer)]

    monkeypatch.setattr(parallel_graph, "get_tp_group", lambda: SimpleNamespace(cpu_group=None))
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    assert parallel_graph.coordinate_tp_graphs(_tp_runner(), graphs, layout)
    assert graphs.full_decode_sizes == (64, 128, 256)
    assert graphs.captured_prefill_capacities == (PrefillCapacity(64, 1),)
    assert tuple(graphs.prefill_plans) == graphs.captured_prefill_capacities
    assert rejected() is None
    # The entries also own the staged metadata. Dropping just the plans would
    # leave their row maps alive, while same-width decode must stay usable.
    assert {key[1].capacity for key in graphs.entries if isinstance(key[1], CapacityVariant)} == {
        PrefillCapacity(64, 1)
    }
    assert {key[2] for key in graphs.entries if not isinstance(key[1], CapacityVariant)} == {
        64,
        128,
        256,
    }

    runner = _tp_runner()
    runner.model_state.supports_tp_graph_padding = lambda _: False
    monkeypatch.setattr(torch.distributed, "all_gather_object", lambda out, local, group: None)
    assert not parallel_graph.coordinate_tp_graphs(runner, graphs, layout)
    assert not graphs.captured_prefill_capacities and not graphs.prefill_plans
    assert all(not isinstance(key[1], CapacityVariant) for key in graphs.entries)


@pytest.mark.parametrize(
    ("veto", "error"),
    {
        "none": None,
        "local": "rank 0: unsupported dtype",
        "remote": "rank 1: unsupported device",
        "sizes": "rank 1 differs",
        "capability": "rank 1 differs",
        "policy": "rank 1 differs",
        "bad_policy": "rank 0: .*PrefillPolicy",
        "tp": "tensor_parallel_size",
        "missing": "rank 0: model does not implement",
        "exception": "rank 0: RuntimeError: init",
        "fallback": "rank 0: model does not support the required PIECEWISE fallback",
    }.items(),
)
def test_capacity_votes_before_new_tp_capture(monkeypatch, veto, error):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import parallel_graph
    from vllm_rlt.worker.prefill import PrefillPolicy

    runner = _tp_runner(1 if veto == "tp" else 2)
    runner.device = "cuda"
    provider = SimpleNamespace(
        validate=lambda *_: ("unsupported dtype",) if veto == "local" else (),
        policy=None if veto == "bad_policy" else PrefillPolicy(),
    )

    def make_provider():
        if veto == "exception":
            raise RuntimeError("init")
        return None if veto == "missing" else provider

    capture = SimpleNamespace(supports_piecewise=veto != "fallback", capacity_prefill=make_provider)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    cpu = object()
    monkeypatch.setattr(parallel_graph, "get_tp_group", lambda: SimpleNamespace(cpu_group=cpu))
    sizes = (PrefillCapacity(64, 1), PrefillCapacity(128, 2))

    def vote(votes, local, group):
        assert group is cpu and veto != "tp"
        changes = {
            "capability": {"device": (8, 6)},
            "policy": {"policy": PrefillPolicy(max_padding_ratio=3)},
            "sizes": {"capacities": sizes[:1]},
            "remote": {"issues": ("unsupported device",)},
        }
        votes[:] = [local, replace(local, **changes.get(veto, {"issues": ()}))]

    gather = Mock(side_effect=vote)
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    if error is None:
        assert (
            parallel_graph.validate_capacity_prefill(runner, capture, sizes, (64, 128)) is provider
        )
    else:
        with pytest.raises(ValueError, match=error):
            parallel_graph.validate_capacity_prefill(runner, capture, sizes, (64, 128))
    assert gather.call_count == int(veto != "tp")
