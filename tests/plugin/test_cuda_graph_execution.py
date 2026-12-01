from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tests.plugin._runner_helpers import _make_runner
from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan

_VARLOOP_LAYOUT = LoopLayout(3, True, True, True)


def test_block_verify_graphs_respect_the_decode_token_limit(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

    monkeypatch.setattr(torch.cuda, "Stream", object)
    config = SimpleNamespace(
        additional_config={"rlt_self_speculation": True, "rlt_speculative_tokens": 8},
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
    assert graphs.verify_sizes == (1, 2, 4)
    assert {9, 18, 36} <= graphs.sizes
    assert 72 not in graphs.sizes
    assert graphs.get_padded_verify_num_reqs(2) is None
    graphs.full_verify_sizes = (1, 4)
    assert graphs.get_padded_verify_num_reqs(2) == 4
    assert graphs.get_padded_verify_num_reqs(5) is None


def test_block_verification_reads_device_slots_and_masks_short_requests(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import speculative

    runner = _make_runner()
    batch = SimpleNamespace(
        req_ids=["short", "long"],
        num_reqs=2,
        num_tokens=6,
        num_scheduled_tokens=torch.tensor([2, 4]),
        idx_mapping=torch.tensor([2, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 6], dtype=torch.int32),
    )
    runner.execute_model_state = SimpleNamespace(
        input_batch=batch,
        hidden_states=torch.tensor([7, 8, 11, 12, 13, 14]),
        cudagraph_stats=None,
    )
    runner._block_draft_token_ids = torch.tensor([[11, 99, 42], [0, 0, 0], [7, 8, 11]])
    monkeypatch.setattr(speculative, "_greedy_block_tokens", lambda runner, hidden: hidden)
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

    entry = prepare(LoopOp.PRELUDE, span)
    assert runner._loop_input_builder.prepared_batch.keep_model_state
    assert prepare(LoopOp.CORE, replace(span, propose_draft=True)) is entry
    assert prepare(LoopOp.CODA, replace(span, draft_coda=True)) is not entry
    assert runner._loop_input_builder.prepared_batch is None

    verify = replace(span, token_count=3, depth=1)
    deep = prepare(LoopOp.CORE, verify)
    assert runner._loop_input_builder.prepared_batch.keep_model_state
    assert prepare(LoopOp.CODA, replace(verify, depth=2)) is deep
    assert prepare(LoopOp.PRELUDE, span) is not deep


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

    from vllm_rlt.worker import model_runner as loop_model_runner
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

    monkeypatch.setattr(loop_model_runner, "LoopModelRunner", runner)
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

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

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
    graphs.verify_sizes = (1, 2)
    graphs.verify_query_len = 9
    shapes = []

    def warm_shape(runner, model_capture, requests, tokens, prefill, loop_targets, fused_depths=()):
        assert model_capture is capture
        shapes.append((requests, tokens, prefill, loop_targets))
        entries = max(loop_targets) + 1 + len(loop_targets)
        if not prefill and tokens in (4, 18):
            entries -= 1  # An incomplete bucket must not be used for FULL padding.
        mode = CUDAGraphMode.PIECEWISE if prefill else CUDAGraphMode.FULL
        for index in range(entries):
            graphs.entries[mode, index, tokens] = SimpleNamespace(stack_input_blocks=1)
        for depth in fused_depths:
            graphs.entries[mode, ("fused_token", depth - 1), tokens] = SimpleNamespace(
                stack_input_blocks=0
            )
        return entries

    monkeypatch.setattr(graphs, "_warm_shape", warm_shape)
    capture = SimpleNamespace(core_graph=lambda tokens: None, supports_verify=lambda n, q: True)
    runner = SimpleNamespace(
        model_state=SimpleNamespace(create_loop_graph_capture=lambda *args, **kwargs: capture)
    )
    graphs.warmup(runner, LoopLayout(3, True, True, variable))

    verify_targets = (3, 2) if variable else (3,)
    assert shapes == [(n, n, False, (3,)) for n in (6, 4, 2, 1)] + [
        (2, 128, True, (3,)),
        (1, 64, True, (3,)),
        (1, 1, True, (3,)),
    ] + [(n, n * 9, False, verify_targets) for n in (1, 2)]
    assert graphs.full_verify_sizes == (1,)
    assert graphs.full_decode_sizes == (1, 2, 6)
    assert graphs.padded_decode_size(3) == 6
    assert graphs.piecewise_sizes == (1, 64, 128)
    assert graphs.padded_piecewise_size(63) == 64
    assert graphs.padded_piecewise_size(65) == 128
    assert graphs.padded_piecewise_size(129) is None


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


def test_piecewise_capture_matches_native_dummy_rows(monkeypatch):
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
    graphs.entries = {}
    calls = []

    graphs._warm_shape(runner, None, 2, 11, True, (2,))

    assert calls == [LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CORE, LoopOp.CODA]


@pytest.mark.parametrize("native_chain", (False, True), ids=("fallback", "native"))
@pytest.mark.parametrize("whole_token", (False, True), ids=("core", "whole-token"))
def test_worker_submits_chain_with_one_receipt(monkeypatch, native_chain, whole_token):
    pytest.importorskip("vllm")
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.worker.loop_execution import loop_execution

    runner = _make_runner()
    runner.model = SimpleNamespace(rlt_loop_ops=True)
    if native_chain:
        runner.model.rlt_chained_core = True
    runner._pending_loop_output = runner._loop_cudagraph_manager = None
    runner._loop_states, runner._draft_states = {}, {}
    runner._prefill_pipeline = False
    runner._coda_tail_moe = runner._trace_steps = False
    runner.execute_model_state = None
    submissions = []

    def submit(output):
        step = loop_execution.get()
        assert (output.op, output.spans) == (step.op, step.spans)
        assert (output.core_end_depth, output.fused_token) == (
            step.core_end_depth,
            step.fused_token,
        )
        assert output.num_scheduled_tokens == {"a": 1, "b": 1}
        assert runner.execute_model_state is None
        step.ordered_spans = step.spans
        runner.execute_model_state = output
        submissions.append(output)

    samples = []

    def sample(self, grammar):
        assert self.execute_model_state is submissions[-1] and submissions[-1].op is LoopOp.CODA
        self.execute_model_state = None
        samples.append(grammar)
        return ModelRunnerOutput(req_ids=["a", "b"], sampled_token_ids=[[41], [42]])

    monkeypatch.setattr(GPUModelRunner, "sample_tokens", sample)
    monkeypatch.setattr(runner, "_submit_forward", submit)
    spans = tuple(
        LoopSpan(name, start, 1, 0, last_core=True, sample=whole_token)
        for name, start in (("a", 4), ("b", 8))
    )
    chain = LoopSchedulerOutput.for_step(LoopOp.CODA if whole_token else LoopOp.CORE, spans)
    chain.fused_token = whole_token
    chain.core_end_depth = 2
    chain.finished_req_ids = {"finished"}
    chain.preempted_req_ids = {"preempted"}
    chain.discarded_states = {"a": (3,)}
    chain.free_encoder_mm_hashes = ["encoder"]
    chain.scheduled_cached_reqs.req_ids = ["a", "b"]
    chain.new_block_ids_to_zero = [11]
    chain.kv_cache_block_copies = [(11, 12)]

    assert runner.execute_model(chain) is None
    if native_chain:
        assert len(submissions) == 1 and submissions[0] is chain
    else:
        core = [LoopOp.CORE] * 3
        stages = [LoopOp.PRELUDE, *core, LoopOp.CODA] if whole_token else core
        assert [output.op for output in submissions] == stages
        for depth, output in zip(
            (0, 0, 1, 2, 2) if whole_token else range(3), submissions, strict=True
        ):
            assert output.core_end_depth is None and not output.fused_token
            assert output.spans == tuple(
                replace(
                    span,
                    depth=depth,
                    last_core=output.op is LoopOp.CORE and depth == 2,
                    sample=output.op is LoopOp.CODA,
                )
                for span in spans
            )
        assert submissions[0].scheduled_cached_reqs is chain.scheduled_cached_reqs
        assert submissions[0].new_block_ids_to_zero == [11]
        assert submissions[0].kv_cache_block_copies == [(11, 12)]
        assert submissions[0].finished_req_ids == {"finished"}
        assert submissions[0].scheduled_cached_reqs.req_ids == ["a", "b"]
        assert submissions[0].preempted_req_ids == {"preempted"}
        assert submissions[0].discarded_states == {"a": (3,)}
        assert submissions[0].free_encoder_mm_hashes == ["encoder"]
        for output in submissions[1:]:
            assert output.new_block_ids_to_zero is None and output.kv_cache_block_copies is None
            assert not output.finished_req_ids and not output.scheduled_cached_reqs.req_ids
            assert output.preempted_req_ids is None
            assert not output.discarded_states and not output.free_encoder_mm_hashes
    assert not samples
    receipt = runner.sample_tokens(None)
    assert receipt.req_ids == ["a", "b"] and runner._pending_loop_output is None
    assert runner.execute_model_state is None
    if whole_token:
        assert samples == [None] and receipt.sampled_token_ids == [[41], [42]]
    else:
        assert not samples and receipt.exit_depths == (None, None)
        assert receipt.sampled_token_ids == [[], []]


def test_split_fused_token_rejoins_groups_for_sampling():
    pytest.importorskip("vllm")
    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.worker.model_runner import LoopModelRunner

    rows = tuple(LoopSpan(rid, 7, 1, 0, last_core=True, sample=True) for rid in ("a", "b"))
    output = LoopSchedulerOutput.for_step(LoopOp.CODA, rows)
    output.fused_token = True
    output.core_end_depth = 0
    forwards = list(LoopModelRunner._expand_chain(output, {0: [rows[0]], 1: [rows[1]]}))
    assert [(stage, [span.request_id for span in group]) for stage, _, group in forwards] == [
        (LoopOp.PRELUDE, ["a"]),
        (LoopOp.PRELUDE, ["b"]),
        (LoopOp.CORE, ["a"]),
        (LoopOp.CORE, ["b"]),
        (LoopOp.CODA, ["a", "b"]),
    ]
    assert all(
        span.sample == (stage is LoopOp.CODA) for stage, _, group in forwards for span in group
    )


@pytest.mark.parametrize(
    ("first_op", "early"),
    [
        (None, False),
        (LoopOp.PRELUDE, True),
        (LoopOp.CORE, True),
        (LoopOp.CODA, False),
        ("fused", False),
    ],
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
    if first_op == "fused":
        step.op = LoopOp.CODA
        step.fused_token = True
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
        _prefill_pipeline=True,
        _supports_input_layout=lambda spans: True,
        extensible_kv_cache=object() if extensible else None,
        fast_prefill=None,
        model_state=state,
        model_config=SimpleNamespace(dtype=torch.float32),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    graphs = LoopCudaGraphManager(config, CUDAGraphMode.FULL_AND_PIECEWISE)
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


def _host_graph_context(monkeypatch):
    from vllm_rlt.worker import cuda_graph

    mode = cuda_graph.CUDAGraphMode
    context = SimpleNamespace(
        attn_metadata={}, is_padding=None, cudagraph_runtime_mode=mode.NONE, batch_descriptor=None
    )
    monkeypatch.setattr(cuda_graph, "get_forward_context", lambda: context)
    stream = SimpleNamespace(wait_stream=lambda other: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    return context, stream


def _ordinary_tau_fixture(monkeypatch):
    from vllm_rlt.models.inkling2.model import LoopInklingForConditionalGeneration
    from vllm_rlt.worker import cuda_graph
    from vllm_rlt.worker.loop_execution import LoopExecution

    mode = cuda_graph.CUDAGraphMode
    context, stream = _host_graph_context(monkeypatch)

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


def _inkling_decode(
    monkeypatch,
    mode_name,
    *,
    layout=_VARLOOP_LAYOUT,
    scale=False,
    capture_fused=True,
):
    pytest.importorskip("vllm")
    from torch.fx.experimental.proxy_tensor import make_fx
    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadata
    from vllm.v1.worker.gpu.input_batch import InputBuffers

    from vllm_rlt.models.inkling2 import model as inkling
    from vllm_rlt.worker import cuda_graph
    from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch, loop_execution

    modes = cuda_graph.CUDAGraphMode
    mode = getattr(modes, mode_name)
    context, stream = _host_graph_context(monkeypatch)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(inkling, "use_sm100_kernels", lambda: False)
    monkeypatch.setattr(inkling, "attn_res", lambda stack, last, *_: (stack.sum(0) + last)[None])
    monkeypatch.setattr(inkling, "conv_metadata", lambda state: state)
    buffers = InputBuffers(3, 3, torch.device("cpu"))
    slots = torch.arange(3)
    table = torch.zeros(2, 1, dtype=torch.int32)
    plan = Mock(side_effect=lambda width: [(width == 2, False), (False, False)])
    replays = []

    class Replay:
        """Reuse a graph-pool output across ops, after staging each entry's inputs."""

        pool = torch.empty(4)

        def __init__(self, function, *_args):
            self.function = function
            self.trace = None

        def __call__(self, *args):
            if not graphs.warming_up:
                replays.append(self)
            if len(args) == 2 and context.cudagraph_runtime_mode is modes.FULL:
                if self.trace is None:
                    self.fields = context.attn_metadata["conv"].slot_mapping, context.is_padding
                    self.trace = make_fx(lambda ids, pos, slots, padding: self.function(ids, pos))(
                        *args, *self.fields
                    )
                result = self.trace(*args, *self.fields)
            else:
                result = self.function(*args)
            self.output = self.pool[: result.numel()].view_as(result)
            self.output.copy_(result)
            return self.output

    monkeypatch.setattr(cuda_graph, "CUDAGraphWrapper", Replay)
    monkeypatch.setattr(cuda_graph, "BreakableCUDAGraphWrapper", Replay)
    monkeypatch.setattr(cuda_graph, "_metadata_fields", lambda value: vars(value).items())

    def metadata(requests, tokens):
        return {
            "conv": InklingSconvMetadata(
                table[:requests],
                slots[:tokens],
                buffers.seq_lens[:tokens],
                buffers.query_start_loc[:tokens],
            )
        }

    def run_layer(layer, depth, stack, blocks, inputs, bank, query, norm, pos, tau, plan):
        assert loop_execution.get().graph_stack is None
        hidden = stack[blocks] if inputs is None else inputs[0]
        mapping = context.attn_metadata["conv"].slot_mapping
        hidden = hidden + pos[:, None] + mapping[:, None] + layer + depth + int(plan[0][0])
        if tau is not None:
            hidden = hidden * tau[:, None]
        if bank is not None:
            hidden = hidden + bank.sum(0)
        hidden = hidden.masked_fill(context.is_padding[:, None], 0)
        stack[blocks + 1].copy_(hidden)
        return blocks + 1, (hidden + query + (norm or 0))[None]

    model = inkling.LoopInklingForConditionalGeneration.__new__(
        inkling.LoopInklingForConditionalGeneration
    )
    torch.nn.Module.__init__(model)
    model.rlt_chained_core = capture_fused
    model.model = SimpleNamespace(
        loop_core=range(1, 3),
        config=SimpleNamespace(log_scaling_n_floor=4 if scale else 64),
        _log_scaling_tau=lambda pos: 1.0 + 0.25 * ((pos + 1) / 4).clamp_min(1).log(),
        allreduce_workspace=SimpleNamespace(plan=plan),
        block_size=1,
        layers=[SimpleNamespace(attn_norm=norm, conv_state=True) for norm in (1, 2, 3, 4)],
        attn_res=SimpleNamespace(attn_queries=(1, 2, 3), output_query=4),
        norm=5,
        _max_loop_blocks=lambda: 4,
        _run_layer=run_layer,
    )
    embeds = torch.arange(4.0).reshape(2, 2)

    def embed(ids):
        step = loop_execution.get()
        assert step.op is LoopOp.PRELUDE or (step.fused_token and step.op is LoopOp.CODA)
        return embeds.index_select(0, ids)

    model.model.embed_input_ids = embed
    spans = (LoopSpan("a", 8, 1, 0), LoopSpan("b", 16, 1, 0))

    def batch(use_prepared=True, *, eager=False, live_rows=2):
        states = {}
        prepared = PreparedBatch(
            (), None, SimpleNamespace(num_tokens=live_rows), attn_metadata=context.attn_metadata
        )

        def forward(
            op,
            depth=0,
            *,
            last=False,
            end_depth=None,
            fused=False,
            ids=buffers.input_ids[:2],
            pos=buffers.positions[:2],
            inputs_embeds=None,
        ):
            rows = tuple(
                replace(span, depth=depth, last_core=last, sample=op is LoopOp.CODA)
                for span in spans[:live_rows]
            )
            step = LoopExecution(op, rows, states, {}, None if eager else graphs)
            step.max_model_len = 32
            step.ordered_spans = rows
            step.prepared_batch = prepared if use_prepared else None
            step.core_end_depth = end_depth
            step.fused_token = fused
            handle = loop_execution.set(step)
            try:
                return model(input_ids=ids, positions=pos, inputs_embeds=inputs_embeds)
            finally:
                loop_execution.reset(handle)
                assert step.op is op

        return forward, prepared

    @contextmanager
    def forward_context(attention, *_args, is_padding, **_kwargs):
        with (
            patch.object(context, "attn_metadata", attention),
            patch.object(context, "is_padding", is_padding),
        ):
            yield

    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=[1, 2],
            prefill_cudagraph_capture_token_sizes=[1, 2],
            max_cudagraph_capture_size=2,
            max_decode_cudagraph_capture_tokens=None,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=2),
        model_config=SimpleNamespace(max_model_len=32),
    )
    graphs = None if mode is modes.NONE else cuda_graph.LoopCudaGraphManager(config, mode)
    if graphs is not None:
        monkeypatch.setattr(cuda_graph, "set_forward_context", forward_context)
        monkeypatch.setattr(
            cuda_graph,
            "prepare_inputs_to_capture",
            lambda requests, tokens, *_args, **_kwargs: SimpleNamespace(
                attn_metadata=metadata(requests, tokens), slot_mappings=None
            ),
        )
        state = object.__new__(model.get_model_state_cls())
        state.model = model
        state.vllm_config = config
        runner = SimpleNamespace(
            get_model=lambda: model,
            input_buffers=buffers,
            vllm_config=config,
            model_state=state,
            _prefill_pipeline=False,
            block_tables=SimpleNamespace(slot_mappings=slots, input_block_tables=[table]),
            attn_groups=[],
            kv_cache_config=None,
            pcp_manager=None,
            dcp_size=1,
            ubatch_runner=None,
        )
        graphs.warmup(runner, layout)
    context.attn_metadata = metadata(2, 2)
    context.is_padding = buffers.is_padding[:2]
    slots.add_(11)
    buffers.input_ids[:2].copy_(torch.tensor([1, 0]))
    buffers.positions[:2].copy_(torch.tensor([8, 16]))
    return SimpleNamespace(
        batch=batch,
        graphs=graphs,
        context=context,
        buffers=buffers,
        slots=slots,
        model=model,
        plan=plan,
        replays=replays,
    )


@pytest.fixture(params=("NONE", "FULL", "PIECEWISE"))
def inkling_decode(monkeypatch, request):
    case = _inkling_decode(monkeypatch, request.param, capture_fused=False)
    return case.batch, case.graphs, case.context


@pytest.mark.parametrize("start_depth", (0, 1))
def test_chained_inkling_core_matches_separate_forwards(inkling_decode, start_depth):
    batch, graphs, context = inkling_decode

    def run(chained):
        forward, prepared = batch()
        forward(LoopOp.PRELUDE)
        for depth in range(start_depth if chained else 3):
            forward(LoopOp.CORE, depth, last=depth == 2)
        if chained:
            forward(LoopOp.CORE, start_depth, last=True, end_depth=2)
        state = prepared.packed_state.state
        assert state.bank is None and state.num_blocks == 3
        terminal = (state.stack[:4].clone(), state.inputs.clone())
        if graphs is not None and not graphs.warming_up:
            cache = prepared.graph_cache
            assert cache.source is prepared.attn_metadata is context.attn_metadata
            core = {
                key[1][3]: hit[0] for key, hit in cache.hits.items() if key[1][0] is LoopOp.CORE
            }
            assert set(core) == {0, 1, 2}
            assert all(entry.inputs[0] is state.stack for entry in core.values())
            assert len({id(entry.metadata) for entry in core.values()}) == 1
            # A subsequent replay can overwrite the terminal output buffer.
            core[2].forward.output.fill_(-1000)
            torch.testing.assert_close(state.inputs, terminal[1], rtol=0, atol=0)
        return (*terminal, forward(LoopOp.CODA).clone())

    separate = run(chained=False)
    chained = run(chained=True)
    for actual, expected in zip(chained, separate, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(("loops", "use_prepared"), ((1, True), (2, True), (3, True), (3, False)))
def test_fused_inkling_token_matches_separate_forwards(
    inkling_decode, loops, use_prepared, monkeypatch
):
    from vllm_rlt.models.inkling2 import model as inkling
    from vllm_rlt.worker import cuda_graph
    from vllm_rlt.worker.loop_execution import PreparedBatch, loop_execution

    batch, graphs, context = inkling_decode
    separate, _ = batch()
    separate(LoopOp.PRELUDE)
    for depth in range(loops):
        separate(LoopOp.CORE, depth, last=depth == loops - 1)
    expected = separate(LoopOp.CODA).clone()

    def unexpected(*args, **kwargs):
        pytest.fail("a fused token crossed a packed-state boundary")

    monkeypatch.setattr(inkling, "_InklingBatchState", unexpected)
    monkeypatch.setattr(PreparedBatch, "unpack_state", unexpected)
    replayed, staged, layouts = [], [], []
    if graphs is not None:
        # Force a fresh metadata identity so PRELUDE must stage it for this token.
        context.attn_metadata = dict(context.attn_metadata)
        variants = {entry: key[1] for key, entry in graphs.entries.items()}
        stage_inputs = cuda_graph._GraphEntry.stage_inputs
        (metadata_type,) = {type(entry.metadata) for entry in variants}
        stage_metadata = metadata_type.stage
        metadata_layout = cuda_graph._metadata_layout

        def observe_inputs(entry, inputs):
            op, _, _, depth, *_ = variants[entry]
            assert loop_execution.get().op is op
            if replayed:
                assert entry.inputs[0] is inputs[0] is replayed[-1][2].inputs[0]
                if op is LoopOp.CODA or depth == 0:
                    # The producer's graph result goes directly into the next entry.
                    assert inputs[1] is replayed[-1][2].forward.output
                    storage = inputs[1].untyped_storage().data_ptr()
                    assert all(
                        storage != buf.untyped_storage().data_ptr() for buf in entry.inputs[:2]
                    )
            replayed.append((op, depth, entry))
            stage_inputs(entry, inputs)

        def observe_staging(stager, metadata):
            if stager.source is not metadata:
                staged.append(loop_execution.get().op)
            return stage_metadata(stager, metadata)

        def observe_layout(metadata):
            layouts.append(loop_execution.get().op)
            return metadata_layout(metadata)

        monkeypatch.setattr(cuda_graph._GraphEntry, "stage_inputs", observe_inputs)
        monkeypatch.setattr(metadata_type, "stage", observe_staging)
        monkeypatch.setattr(cuda_graph, "_metadata_layout", observe_layout)

    forward, prepared = batch(use_prepared)
    actual = forward(LoopOp.CODA, last=True, end_depth=loops - 1, fused=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert prepared.packed_state is None
    if graphs is not None:
        expected_stages = [
            (LoopOp.PRELUDE, 0),
            *((LoopOp.CORE, i) for i in range(loops)),
            (LoopOp.CODA, 0),
        ]
        assert [(op, depth) for op, depth, _ in replayed] == expected_stages
        assert staged == [LoopOp.PRELUDE]
        assert layouts == ([LoopOp.CODA] if graphs.mode is cuda_graph.CUDAGraphMode.FULL else [])
        if use_prepared:
            assert prepared.graph_cache.source is context.attn_metadata


@pytest.mark.parametrize(
    ("layout", "capable", "depths"),
    [
        (_VARLOOP_LAYOUT, True, (0, 1, 2)),
        (LoopLayout(3, True, True, False), True, (2,)),
        (LoopLayout(3, True, True, True, early_exit=True), True, ()),
        (LoopLayout(3, True, False, True), True, ()),
        (LoopLayout(3, False, True, True), True, ()),
        (_VARLOOP_LAYOUT, False, ()),
    ],
)
def test_whole_token_capture_shares_full_shape_and_preserves_per_op_counts(
    monkeypatch, layout, capable, depths
):
    case = _inkling_decode(monkeypatch, "FULL_AND_PIECEWISE", layout=layout, capture_fused=capable)
    graphs = case.graphs
    full = graphs.mode.decode_mode()
    assert graphs.full_decode_sizes == graphs.piecewise_sizes == (1, 2)
    assert graphs.full_verify_sizes == graphs.verify_sizes == ()
    for width in graphs.decode_sizes:
        entries = [(key, entry) for key, entry in graphs.entries.items() if key[2] == width]
        ordinary = [
            entry for key, entry in entries if key[0] is full and key[1][0] != "fused_token"
        ]
        tokens = [(key, entry) for key, entry in entries if key[1][0] == "fused_token"]
        assert len(ordinary) == 5
        assert [key[1][1] for key, _ in tokens] == list(depths)
        for key, entry in tokens:
            assert key[0] is full and key[4] == entries[0][0][4]
            assert all(entry.metadata is op.metadata for op in ordinary)
            assert entry.stack_input_blocks == 0 and entry.copy_targets == ()
            assert entry.matches_borrowed_inputs(
                (case.buffers.input_ids[:width], case.buffers.positions[:width]),
                case.buffers.is_padding[:width],
            )
            assert all(entry.inputs[0].data_ptr() != op.inputs[0].data_ptr() for op in ordinary)


def _separate_decode(case, loops, **inputs):
    forward, _ = case.batch(eager=True)
    forward(LoopOp.PRELUDE, **inputs)
    for depth in range(loops):
        forward(LoopOp.CORE, depth, last=depth == loops - 1, **inputs)
    return forward(LoopOp.CODA, **inputs).clone()


def test_whole_token_cannot_complete_an_incomplete_per_op_bucket(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

    run = LoopCudaGraphManager.run

    def omit_coda(graphs, variant, step, function, *inputs, **kwargs):
        if variant[0] is LoopOp.CODA and inputs[3].numel() == 2:
            return function(*inputs)
        return run(graphs, variant, step, function, *inputs, **kwargs)

    monkeypatch.setattr(LoopCudaGraphManager, "run", omit_coda)
    graphs = _inkling_decode(monkeypatch, "FULL", layout=LoopLayout(3, True, True, False)).graphs
    bucket = [key[1][0] for key in graphs.entries if key[2] == 2]
    assert len(bucket) == 5 and "fused_token" in bucket and LoopOp.CODA not in bucket
    assert graphs.full_decode_sizes == (1,) and graphs.padded_decode_size(2) is None


def test_whole_token_uses_the_native_full_pool_without_a_staging_stack(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.compilation.cuda_graph import CUDAGraphWrapper
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu.input_batch import InputBuffers

    from vllm_rlt.worker import cuda_graph

    pool = object()
    monkeypatch.setattr(current_platform, "get_global_graph_pool", lambda: pool)
    buffers = InputBuffers(2, 2, torch.device("cpu"))
    graphs = object.__new__(cuda_graph.LoopCudaGraphManager)
    graphs.config = SimpleNamespace(compilation_config=None)
    graphs._capture_metadata = cuda_graph._FullGraphMetadata({})
    graphs._capture_inputs = buffers
    graphs._capture_stacks = {}
    mode = cuda_graph.CUDAGraphMode.FULL
    inputs = (buffers.input_ids, buffers.positions)
    token = graphs._new_entry(mode, lambda *_: None, inputs, buffers.is_padding, 2, 0)
    assert not graphs._capture_stacks and token.copy_targets == ()
    stack = (torch.zeros(3, 2, 2), None, None, buffers.positions)
    stage = graphs._new_entry(mode, lambda *_: None, stack, buffers.is_padding, 2, 1)
    assert len(graphs._capture_stacks) == 1
    assert type(token.forward) is type(stage.forward) is CUDAGraphWrapper
    assert token.forward.graph_pool is stage.forward.graph_pool is pool
    assert token.metadata is stage.metadata


@pytest.mark.parametrize("loops", (1, 2, 3))
@pytest.mark.parametrize("scale", (False, True), ids=("identity", "scaled"))
def test_whole_token_replays_once_with_live_borrowed_inputs(monkeypatch, loops, scale):
    case = _inkling_decode(monkeypatch, "FULL", scale=scale)
    from vllm_rlt.worker import cuda_graph
    from vllm_rlt.worker.loop_execution import loop_execution

    graphs, buffers = case.graphs, case.buffers
    variant = ("fused_token", loops - 1, ((True, False), (False, False)), scale)
    (entry,) = [entry for key, entry in graphs.entries.items() if key[1:3] == (variant, 2)]
    token = dict(last=True, end_depth=loops - 1, fused=True)
    outputs = []
    for prepared in (True, False):
        expected = _separate_decode(case, loops)
        forward, _ = case.batch(prepared)
        case.replays.clear()
        staged = forward(LoopOp.CODA, ids=buffers.input_ids[:2].clone(), **token).clone()
        assert len(case.replays) == loops + 2 and entry.forward not in case.replays
        assert torch.equal(staged, expected)

        def unexpected(*args, **kwargs):
            pytest.fail("whole-token replay ran Python model math or staged graph inputs")

        def run(key, step, *args, **kwargs):
            assert key == variant and step.op is LoopOp.CODA and loop_execution.get() is step
            assert kwargs["stack_input_blocks"] == kwargs["stack_output_blocks"] == 0
            return original_run(key, step, *args, **kwargs)

        original_run = graphs.run
        case.replays.clear()
        case.plan.reset_mock()
        case.context.attn_metadata = dict(case.context.attn_metadata)
        forward, _ = case.batch(prepared, live_rows=2 if prepared else 1)
        with monkeypatch.context() as guard:
            dispatch = Mock(side_effect=run)
            guard.setattr(graphs, "run", dispatch)
            guard.setattr(cuda_graph._GraphEntry, "stage_inputs", unexpected)
            guard.setattr(cuda_graph, "_copy_graph_inputs", None)
            guard.setattr(case.model.model, "embed_input_ids", unexpected)
            guard.setattr(case.model.model, "_log_scaling_tau", unexpected)
            guard.setattr(case.model, "_run_layers", unexpected)
            guard.setattr(case.model, "_prepare_next_core_state", unexpected)
            actual = forward(LoopOp.CODA, **token).clone()
            dispatch.assert_called_once()
        assert case.replays == [entry.forward] and torch.equal(actual, expected)
        case.plan.assert_called_once_with(2)
        outputs.append(actual)
        buffers.input_ids[:2].copy_(torch.tensor([0, 1]))
        buffers.positions[:2].add_(7)
        buffers.is_padding[1] = True
        case.slots.add_(3)
    assert not torch.equal(*outputs)


@pytest.mark.parametrize(
    "miss", ("embeds", "ids", "positions", "embeds_positions", "padding", "piecewise", "size")
)
def test_whole_token_miss_replays_each_captured_stage(monkeypatch, miss):
    case = _inkling_decode(monkeypatch, "PIECEWISE" if miss == "piecewise" else "FULL")
    graphs, buffers = case.graphs, case.buffers
    inputs = {}
    if miss in ("embeds", "embeds_positions"):
        inputs = dict(ids=None, inputs_embeds=torch.tensor([[4.0, 3.0], [2.0, 1.0]]))
    if miss == "ids":
        inputs = dict(ids=torch.tensor([0, 1], dtype=buffers.input_ids.dtype))
    elif miss in ("positions", "embeds_positions"):
        buffers.positions[2] = 22
        inputs["pos"] = buffers.positions[1:3]
    elif miss == "padding":
        case.context.is_padding = torch.tensor([True, False])
    elif miss == "size":
        for key in list(graphs.entries):
            if key[1][0] == "fused_token" and key[2] == 2:
                del graphs.entries[key]

    positions, padding = buffers.positions.clone(), buffers.is_padding.clone()
    original_padding = case.context.is_padding
    expected = _separate_decode(case, 3, **inputs)
    before = len(graphs.entries)
    variants = {entry.forward: key[1] for key, entry in graphs.entries.items()}
    dispatch = Mock(wraps=graphs.run)
    monkeypatch.setattr(graphs, "run", dispatch)
    forward, _ = case.batch()
    actual = forward(LoopOp.CODA, fused=True, last=True, end_depth=2, **inputs)
    assert torch.equal(actual, expected)
    assert [(variants[wrapper][0], variants[wrapper][3]) for wrapper in case.replays] == [
        (LoopOp.PRELUDE, 0),
        (LoopOp.CORE, 0),
        (LoopOp.CORE, 1),
        (LoopOp.CORE, 2),
        (LoopOp.CODA, 0),
    ]
    assert dispatch.call_count == (5 if miss in ("embeds", "embeds_positions", "piecewise") else 6)
    assert len(graphs.entries) == before
    assert case.context.is_padding is original_padding
    assert torch.equal(positions, buffers.positions) and torch.equal(padding, buffers.is_padding)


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
        return graphs.run(
            ("core", 0), step, body, *args, mode=mode, stack_input_blocks=1, stack_output_blocks=0
        )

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
