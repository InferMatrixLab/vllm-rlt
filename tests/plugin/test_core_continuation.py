"""Borrow only the latest single-group FULL decode frame from MRv2."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("vllm")

from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.v1.worker.gpu.async_utils import StepTimingCollector
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.ec_connector import NO_OP_EC_CONNECTOR
from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR
from vllm.v1.worker.gpu.model_runner import ExecuteModelState

from tests.plugin._runner_helpers import _make_runner
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch, loop_execution


@pytest.fixture
def continuation():
    return make_continuation(tp=2, coordinated=True)


def make_continuation(*, tp, coordinated, dp=1, width=4):
    r = _make_runner()
    r._loop_states = {}
    r._draft_states = {}
    r._trace_steps = r._prefill_pipeline = r._decode_pipeline = r._coda_tail_moe = False
    r._pending_loop_output = None
    r.model = SimpleNamespace(rlt_loop_ops=True)
    r.model_state = SimpleNamespace(supports_direct_core_replay=lambda runner: True)
    r.observability_config = SimpleNamespace(cudagraph_metrics=False)
    r.pcp_manager = r.speculator = None
    r.dcp_size = 1
    r.ubatch_runner = r.aux_output_connector = None
    r.kv_connector, r.ec_connector = NO_OP_KV_CONNECTOR, NO_OP_EC_CONNECTOR
    r.uses_inputs_embeds = r.use_aux_hidden_state_outputs = False
    r.req_states = SimpleNamespace(req_id_to_index={"a": 1, "b": 0}, num_computed_tokens_np=[21, 9])
    r.parallel_config = SimpleNamespace(
        tensor_parallel_size=tp,
        enable_eplb=False,
        data_parallel_size=dp,
        distributed_executor_backend="uni" if tp == 1 else "mp",
    )
    r.vllm_config = SimpleNamespace(parallel_config=r.parallel_config, kv_transfer_config=None)
    graphs = r._loop_cudagraph_manager = object.__new__(LoopCudaGraphManager)
    graphs.mode = CUDAGraphMode.FULL_AND_PIECEWISE
    graphs.full_decode_sizes = (1, width)
    builder = r._loop_input_builder
    builder.tp_graph_padding = coordinated
    builder.configure_core_replay(r)
    batch = builder.prepared_batch = PreparedBatch(
        row_keys=(("a", 1, 9, 1, False), ("b", 0, 21, 1, False)),
        descriptor=BatchExecutionDescriptor(CUDAGraphMode.FULL, 2, 2, 1),
        input_batch=SimpleNamespace(req_ids=["a", "b"], num_tokens_after_padding=width),
        attn_metadata={},
        packed_state=Mock(),
        decode_slots_prepared=True,
    )
    r.execute_model_state = ExecuteModelState(
        hidden_states=None,
        finished_req_ids=set(),
        cudagraph_stats=None,
        input_batch=batch.input_batch,
        attn_metadata=batch.attn_metadata,
        slot_mappings_by_layer={"layer": torch.arange(width)},
        aux_hidden_states=None,
        ec_connector_output=None,
        dp_sync_state=None,
        num_spec_tokens_to_schedule=0,
    )
    spans = LoopSpan("a", 9, 1, 0), LoopSpan("b", 21, 1, 0)
    out = LoopSchedulerOutput.for_step(LoopOp.CORE, spans)
    reqs = out.scheduled_cached_reqs
    reqs.req_ids = ["a", "b"]
    reqs.num_computed_tokens = [9, 21]
    reqs.new_block_ids = [None, None]
    publish_frame(r, spans)
    return r, out, LoopExecution(out.op, spans, {}, {}, graphs)


def publish_frame(r, spans, *, single_group=True, force_uniform=False):
    builder = r._loop_input_builder
    previous = LoopExecution(LoopOp.PRELUDE, spans, {}, {}, r._loop_cudagraph_manager)
    previous.prepared_batch = batch = builder.prepared_batch
    if force_uniform:
        # A uniform local batch alone cannot authorize cross-rank reuse.
        previous.is_uniform_decode = True
    else:
        state = SimpleNamespace(num_tokens=len(spans), has_prefill=False)
        batch.descriptor = builder._pad_graph_inputs(
            r, previous, state, batch.descriptor, batch.row_keys
        )
    builder.update_replay_frame(r, previous, single_group=single_group, forward_args=((), {}))


def bind(r, out, step):
    r._update_loop_requests(out)
    return r._loop_input_builder.try_bind_core_replay(
        r, step, out, single_group=True, forward_args=((), {})
    )


def install_cpu_forward(r, forward):
    """Use MRv2's actual context and timing collector with host-backed views."""
    r.parallel_config.use_sequence_parallel_moe = False
    r.vllm_config.compilation_config = SimpleNamespace(
        fast_moe_cold_start=False, static_forward_context={}
    )
    r.step_timing = StepTimingCollector()
    batch = r._loop_input_builder.prepared_batch.input_batch
    batch.num_reqs = batch.num_tokens = len(batch.req_ids)
    batch.input_ids = torch.zeros(batch.num_tokens_after_padding, dtype=torch.int32)
    batch.positions = torch.arange(batch.num_tokens_after_padding)
    batch.is_padding = batch.positions >= batch.num_reqs
    forward.rlt_loop_ops = True
    r.model = forward


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("width", [2, 4])
def test_native_dispatch_reuses_full_frame_without_executor_permission(tp, width):
    r, out, step = make_continuation(tp=tp, coordinated=tp > 1, width=width)
    batch = r._loop_input_builder.prepared_batch
    assert batch.descriptor.num_tokens == width
    assert batch.replay_frame is not None
    r._submit_forward = Mock()
    calls = []

    def forward(input_ids, positions):
        ctx = get_forward_context()
        assert ctx.attn_metadata is batch.attn_metadata
        assert ctx.slot_mapping is batch.replay_frame.slot_mapping
        assert ctx.is_padding is batch.input_batch.is_padding
        assert input_ids is batch.input_batch.input_ids
        assert positions is batch.input_batch.positions
        calls.append(loop_execution.get())

    install_cpu_forward(r, forward)
    r.step_timing = Mock(wraps=r.step_timing)
    for depth in range(2):
        out.spans = tuple(replace(s, depth=depth) for s in step.spans)
        assert r.execute_model(out, None) is None
        assert r.sample_tokens(None).req_ids == ["a", "b"]
        assert not is_forward_context_available()
        bound = calls[-1]
        assert bound.prepared_batch is batch
        assert bound.ordered_spans == out.spans
        assert bound.cudagraph_mode_override is CUDAGraphMode.FULL
        assert bound.num_tokens_after_padding == (width if width > 2 else None)
    assert len(calls) == 2
    r._submit_forward.assert_not_called()
    r.step_timing.record_batch.assert_not_called()
    r.step_timing.forward_start.assert_not_called()


@pytest.mark.parametrize("positional", [False, True])
def test_dummy_timing_runs_through_mrv2(continuation, positional):
    r, out, _ = continuation
    batch = r._loop_input_builder.prepared_batch
    assert batch.replay_frame is not None
    r._submit_forward = Mock(return_value="dummy")
    args, kwargs = ((None, True), {}) if positional else ((), {"dummy_run": True})
    assert r.execute_model(out, *args, **kwargs) == "dummy"
    r._submit_forward.assert_called_once_with(out, *args, **kwargs)
    assert r._loop_input_builder.prepared_batch is None
    assert batch.replay_frame is None


def assert_miss(r, output, step):
    assert not bind(r, output, step)
    assert step.prepared_batch is None and step.ordered_spans == ()
    batch = r._loop_input_builder.prepared_batch
    assert batch is None or batch.replay_frame is None


def assert_fresh_forward(r, out):
    # Enter through the worker-facing API so the test also covers the order
    # of request updates, group formation and frame matching.
    batch = r._loop_input_builder.prepared_batch
    assert batch.replay_frame is not None

    def submit(output):
        assert output is out
        assert batch.replay_frame is None
        return "mrv2"

    r._submit_forward = submit
    assert r.execute_model(out) == "mrv2"


@pytest.mark.parametrize(
    "tp,dp,coordinated", [(1, 2, False), (2, 2, True), (2, 1, False), (4, 1, False)]
)
def test_local_full_hit_cannot_authorize_replay(tp, dp, coordinated):
    r, out, step = make_continuation(tp=tp, dp=dp, coordinated=coordinated, width=2)
    batch = r._loop_input_builder.prepared_batch
    assert batch.replay_frame is None
    publish_frame(r, step.spans, force_uniform=True)
    assert batch.replay_frame is None
    assert_miss(r, out, step)


@pytest.mark.parametrize("change", ["dp", "lost_coordination"])
def test_topology_change_rejects_saved_and_new_frames(continuation, change):
    r, out, step = continuation
    builder = r._loop_input_builder
    assert builder.prepared_batch.replay_frame is not None
    if change == "dp":
        r.parallel_config.data_parallel_size = 2
    else:
        builder.tp_graph_padding = False
    assert_miss(r, out, step)
    publish_frame(r, step.spans, force_uniform=True)
    assert builder.prepared_batch.replay_frame is None

    # Restoring eligibility must not resurrect a frame after a miss.
    r.parallel_config.data_parallel_size = 1
    builder.tp_graph_padding = True
    assert_miss(r, out, step)
    publish_frame(r, step.spans)
    assert bind(r, out, step)


@pytest.mark.parametrize(
    "field,value",
    [
        ("scheduled_new_reqs", [object()]),
        ("finished_req_ids", {"other"}),
        ("preempted_req_ids", {"a"}),
        ("discarded_states", {"a": (9,)}),
        ("kv_cache_block_copies", [object()]),
        ("new_block_ids_to_zero", [18]),
    ],
)
def test_request_and_kv_deltas_unpack_once(continuation, field, value):
    r, out, _ = continuation
    state = r._loop_input_builder.prepared_batch.packed_state
    setattr(out, field, value)
    assert_fresh_forward(r, out)
    r._update_loop_requests(out)
    state.unpack.assert_called_once_with()
    assert r._loop_input_builder.prepared_batch is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("free_encoder_mm_hashes", ["image"]),
        ("scheduled_encoder_inputs", {"a": [0]}),
        ("encoder_input_updates", {"a": {0: None}}),
        ("op", None),
        ("num_scheduled_tokens", {"a": 2, "b": 1}),
        ("num_scheduled_tokens", {"a": 1, "other": 1}),
    ],
)
def test_step_updates_cannot_bypass_mrv2(continuation, field, value):
    r, out, _ = continuation
    setattr(out, field, value)
    assert_fresh_forward(r, out)
    r._loop_input_builder.prepared_batch.packed_state.unpack.assert_not_called()


def test_stable_batch_checks_block_deltas_once(continuation):
    class BlockDeltas(list):
        visits = 0

        def __iter__(self):
            self.visits += 1
            return super().__iter__()

    runner, output, step = continuation
    blocks = output.scheduled_cached_reqs.new_block_ids = BlockDeltas([None, None])
    assert bind(runner, output, step)
    assert blocks.visits == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("new_token_ids", [[17], [18]]),
        ("new_block_ids", [([1],), None]),
        ("new_block_ids", [None, ([17],)]),
        ("new_block_ids", [None]),
        ("num_computed_tokens", [10, 21]),
        ("num_computed_tokens", [9]),
        ("req_ids", ["b", "a"]),
    ],
)
def test_cached_requests_match_the_frame(continuation, field, value):
    r, out, _ = continuation
    state = r._loop_input_builder.prepared_batch.packed_state
    setattr(out.scheduled_cached_reqs, field, value)
    assert_fresh_forward(r, out)
    if field == "new_block_ids" and any(v is not None for v in value):
        state.unpack.assert_called_once_with()
    else:
        state.unpack.assert_not_called()


@pytest.mark.parametrize(
    "changes",
    [
        {"sample": True},
        {"prefill": True},
        {"depth": 1},
        {"last_core": True},
        {"token_start": 11},
        {"token_count": 2},
        {"exit_threshold": 0.5},
        {"explicit_position": True},
        {"draft_coda": True},
        {"propose_draft": True},
        {"block_start": 0},
        {"input_token": 0},
    ],
)
@pytest.mark.parametrize("row", [0, 1])
def test_only_direct_single_token_decode_can_continue(continuation, changes, row):
    r, out, step = continuation
    spans = list(step.spans)
    spans[row] = replace(spans[row], **changes)
    step.spans = tuple(spans)
    assert_miss(r, out, step)


@pytest.mark.parametrize(
    "field,value",
    [
        ("op", LoopOp.CODA),
        ("op", LoopOp.PRELUDE),
        ("explicit_positions", True),
        ("packed_core", True),
        ("merged_core", True),
        ("compact_core", True),
        ("cudagraph_manager", None),
    ],
)
def test_non_core_or_non_direct_group(continuation, field, value):
    r, out, step = continuation
    setattr(step, field, value)
    assert_miss(r, out, step)


@pytest.mark.parametrize(
    "change",
    [
        "slot",
        "row",
        "cpu",
        "width",
        "mode",
        "metadata",
        "mapping",
        "metadata-replaced",
        "manager-replaced",
        "active-lora",
        "missing-slot",
        "row-keys",
        "scheduled-size",
        "input-width",
        "eager",
        "unpacked",
    ],
)
def test_frame_still_matches_mrv2(continuation, change):
    r, out, step = continuation
    batch = r._loop_input_builder.prepared_batch
    if change == "slot":
        r.req_states.req_id_to_index["a"] = 0
    elif change == "row":
        step.spans = step.spans[::-1]
    elif change == "cpu":
        r.req_states.num_computed_tokens_np[1] += 1
    elif change == "width":
        step.cudagraph_manager.full_decode_sizes = (2,)
    elif change == "mode":
        step.cudagraph_manager.mode = CUDAGraphMode.PIECEWISE
    elif change == "metadata":
        batch.attn_metadata = None
    elif change == "mapping":
        batch.replay_frame = None
    elif change == "metadata-replaced":
        batch.attn_metadata = {}
    elif change == "manager-replaced":
        from copy import copy

        step.cudagraph_manager = copy(step.cudagraph_manager)
    elif change == "active-lora":
        batch.descriptor = replace(batch.descriptor, num_active_loras=1)
    elif change == "missing-slot":
        del r.req_states.req_id_to_index["b"]
    elif change == "row-keys":
        batch.row_keys = batch.row_keys[::-1]
    elif change == "scheduled-size":
        del out.num_scheduled_tokens["b"]
    elif change == "input-width":
        batch.input_batch.num_tokens_after_padding = 2
    elif change == "eager":
        batch.descriptor = replace(batch.descriptor, cg_mode=CUDAGraphMode.NONE)
    elif change == "unpacked":
        batch.unpack_state()
    assert_miss(r, out, step)


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_state", object()),
        ("model_state", SimpleNamespace(supports_direct_core_replay=True)),
        ("model_state", SimpleNamespace(supports_direct_core_replay=lambda runner: False)),
        ("model_state", SimpleNamespace(supports_direct_core_replay=lambda runner: 1)),
        ("_decode_pipeline", True),
        ("pcp_manager", object()),
        ("dcp_size", 2),
        ("speculator", object()),
        ("ubatch_runner", object()),
        ("uses_inputs_embeds", True),
        ("use_aux_hidden_state_outputs", True),
        ("aux_output_connector", object()),
        ("kv_connector", object()),
        ("ec_connector", object()),
    ],
)
def test_static_incompatibility_prevents_publication(continuation, field, value):
    r, out, step = continuation
    setattr(r, field, value)
    r._loop_input_builder.configure_core_replay(r)
    publish_frame(r, step.spans)
    assert r._loop_input_builder.prepared_batch.replay_frame is None
    assert not bind(r, out, step)


@pytest.mark.parametrize(
    "field,value",
    [
        ("input_batch", object()),
        ("attn_metadata", {}),
        ("slot_mappings_by_layer", None),
        ("aux_hidden_states", []),
        ("ec_connector_output", object()),
        ("dp_sync_state", object()),
        ("num_spec_tokens_to_schedule", 1),
    ],
)
def test_mrv2_side_effects_discard_the_previous_frame(continuation, field, value):
    r, out, step = continuation
    r.execute_model_state = r.execute_model_state._replace(**{field: value})
    publish_frame(r, step.spans)
    assert r._loop_input_builder.prepared_batch.replay_frame is None
    assert not bind(r, out, step)


def test_split_dispatch_cannot_borrow_or_publish(continuation):
    r, out, step = continuation
    r._submit_forward = Mock(return_value=None)
    r._replay_core = Mock()
    out.spans = step.spans[0], replace(step.spans[1], depth=1)
    assert r.execute_model(out) is None
    assert r._submit_forward.call_count == 2
    r._replay_core.assert_not_called()
    publish_frame(r, step.spans, single_group=False)
    assert r._loop_input_builder.prepared_batch.replay_frame is None


@pytest.mark.parametrize("args,kwargs", [((object(),), {}), ((), {"is_profile": True})])
def test_extra_forward_arguments_require_mrv2(continuation, args, kwargs):
    r, out, step = continuation
    r._submit_forward = Mock(return_value="mrv2")
    r._replay_core = Mock()
    assert r._execute_loop_group(step, out, args, kwargs, single_group=True) == "mrv2"
    r._replay_core.assert_not_called()
    assert r._loop_input_builder.prepared_batch.replay_frame is None


def test_failed_continuation_must_stop_the_rank(continuation):
    r, out, step = continuation
    r._submit_forward = Mock()
    r._replay_core = Mock(side_effect=RuntimeError("lost graph"))
    with pytest.raises(SystemExit, match="TP graph replay failed.*lost graph"):
        r._execute_loop_group(step, out, (None,), {}, single_group=True)
    r._submit_forward.assert_not_called()
    assert loop_execution.get() is None
    assert r._loop_input_builder.prepared_batch.replay_frame is None


@pytest.mark.parametrize("tp", [1, 2])
def test_missing_entry_uses_real_mrv2_context_or_stops_tp(tp):
    r, out, step = make_continuation(tp=tp, coordinated=tp > 1)
    graphs = step.cudagraph_manager
    graphs.config = r.vllm_config
    graphs.warming_up = False
    graphs.sizes = (1, 2, 4)
    graphs.entries, graphs._full_layout_ids, graphs._full_layout_schemas = {}, {}, set()
    observed = []

    def eager(ids, positions):
        ctx = get_forward_context()
        desc = ctx.batch_descriptor
        observed.append((desc.num_tokens, desc.num_active_loras, ctx.cudagraph_runtime_mode))
        return ids

    def forward(input_ids, positions):
        graphs.run(
            "missing",
            step,
            eager,
            input_ids,
            positions,
            mode=CUDAGraphMode.FULL,
            stack_input_blocks=0,
            stack_output_blocks=0,
            positions_index=1,
        )

    install_cpu_forward(r, forward)
    if tp == 1:
        r._execute_loop_group(step, out, (), {}, single_group=True)
        assert observed == [(4, 0, CUDAGraphMode.NONE)]
    else:
        with pytest.raises(SystemExit, match="TP graph replay failed.*missing graph entry"):
            r._execute_loop_group(step, out, (), {}, single_group=True)
        assert not observed
        assert r._loop_input_builder.prepared_batch.replay_frame is None
    assert loop_execution.get() is None
    assert not is_forward_context_available()


@pytest.mark.parametrize("tp", [1, 2])
def test_eplb_keeps_every_core_on_mrv2(tp):
    r, out, step = make_continuation(tp=tp, coordinated=tp > 1)
    r.parallel_config.enable_eplb = True
    builder = r._loop_input_builder
    builder.configure_core_replay(r)
    assert builder.prepared_batch.replay_frame is None
    publish_frame(r, step.spans)
    r._submit_forward = Mock(return_value="native hooks")
    assert r._execute_loop_group(step, out, (), {}, single_group=True) == "native hooks"
    r._submit_forward.assert_called_once_with(out)


@pytest.mark.parametrize("case", ["full", "shared_kv", "backend"])
def test_inkling_direct_replay_requires_compatible_local_views(case):
    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvBackend
    from vllm.models.inkling2.nvidia.attention import Inkling2AttentionBackend

    from vllm_rlt.models.inkling2.model_state import LoopInklingModelState

    r, out, step = make_continuation(tp=1, coordinated=False)
    r.model_state = object.__new__(LoopInklingModelState)
    r.model_state.vllm_config = r.vllm_config
    text = SimpleNamespace(loop_share_cache=case == "shared_kv")
    r.vllm_config.model_config = SimpleNamespace(hf_text_config=text)
    backends = (Inkling2AttentionBackend, object if case == "backend" else InklingSconvBackend)
    r.attn_groups = [[SimpleNamespace(backend=b)] for b in backends]
    r._loop_input_builder.configure_core_replay(r)
    publish_frame(r, step.spans)
    assert bind(r, out, step) is (case == "full")


@pytest.mark.parametrize("capture", ["profile", "failed", "serving"])
def test_only_completed_serving_capture_can_reauthorize_replay(continuation, monkeypatch, capture):
    from contextlib import nullcontext

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.worker import model_runner

    r, out, step = continuation
    builder, graphs = r._loop_input_builder, step.cudagraph_manager
    original = builder.prepared_batch
    graphs.sizes, graphs.warmed_up = (1, 4), False
    r.model_state.create_loop_graph_capture = Mock()
    supports = r.model_state.supports_direct_core_replay = Mock(return_value=True)
    r.model_config = SimpleNamespace(
        architecture="Inkling2LoopForConditionalGeneration",
        hf_text_config=SimpleNamespace(
            model_type="inkling2", loop_config={"is_varloop": True}, num_loop_passes=3
        ),
    )
    monkeypatch.setattr(GPUModelRunner, "needs_cudagraph_capture", lambda self: False)
    monkeypatch.setattr(model_runner, "coordinate_tp_graphs", lambda *args: True)
    monkeypatch.setattr(model_runner, "freeze_gc_for_cudagraph_capture", nullcontext)
    monkeypatch.setattr(model_runner, "lock_workspace", lambda: None)
    r._empty_device_cache, r._free_device_memory = Mock(), Mock(return_value=0)

    def warmup(*args, **kwargs):
        assert original.replay_frame is None
        assert not builder.tp_graph_padding
        if capture == "failed":
            raise RuntimeError("capture failed")

    graphs.warmup = warmup
    graphs.discard_profile_captures = Mock()
    if capture == "failed":
        with pytest.raises(RuntimeError, match="capture failed"):
            r.capture_model()
    else:
        r.capture_model(profile_only=capture == "profile")
    assert graphs.discard_profile_captures.called is (capture == "profile")
    assert builder.tp_graph_padding is (capture == "serving")
    # Re-select a width even for a failed/temporary capture.
    builder.tp_graph_padding = True
    builder.prepared_batch = original
    original.packed_state = Mock()
    publish_frame(r, step.spans)
    assert bind(r, out, step) is (capture == "serving")
    assert supports.call_count == int(capture == "serving")


def test_native_capture_alone_cannot_publish_a_loop_frame(monkeypatch):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    r, out, step = make_continuation(tp=1, coordinated=False)
    builder = r._loop_input_builder
    batch = builder.prepared_batch
    r._loop_cudagraph_manager = None
    monkeypatch.setattr(GPUModelRunner, "capture_model", lambda *args, **kwargs: 17)
    assert r.capture_model() == 17
    assert builder.prepared_batch is None and batch.replay_frame is None
    assert_miss(r, out, step)


def test_core_sampling_requires_mrv2_even_for_ordinary_decode(continuation):
    r, _, step = continuation
    r.model.rlt_core_samples = r.model.rlt_core_fast_path = True
    builder = r._loop_input_builder
    assert builder.supports_layout(r, step.spans)
    builder.configure_core_replay(r)
    publish_frame(r, step.spans)
    assert builder.prepared_batch.replay_frame is None


def test_final_core_without_sampling_can_reuse_the_frame(continuation):
    r, out, step = continuation
    out.spans = step.spans = tuple(replace(span, last_core=True) for span in step.spans)
    assert bind(r, out, step)


@pytest.mark.parametrize("state", ["no_full", "piecewise"])
def test_local_shape_cannot_promote_ineligible_capture(continuation, state):
    r, out, step = continuation
    graphs = step.cudagraph_manager
    if state == "no_full":
        graphs.full_decode_sizes = ()
    else:
        graphs.mode = CUDAGraphMode.PIECEWISE
    r._loop_input_builder.configure_core_replay(r)
    graphs.full_decode_sizes, graphs.mode = (1, 4), CUDAGraphMode.FULL_DECODE_ONLY
    publish_frame(r, step.spans, force_uniform=True)
    assert_miss(r, out, step)


@pytest.mark.parametrize("tp", [1, 2])
def test_reuse_selected_width_with_metrics_enabled(monkeypatch, tp):
    lookups = []
    original = LoopCudaGraphManager.get_padded_num_reqs

    def lookup(self, *args):
        lookups.append(args)
        return original(self, *args)

    monkeypatch.setattr(LoopCudaGraphManager, "get_padded_num_reqs", lookup)
    r, out, step = make_continuation(tp=tp, coordinated=tp > 1)
    r.observability_config.cudagraph_metrics = True
    r._loop_input_builder.configure_core_replay(r)
    lookups.clear()
    publish_frame(r, step.spans)
    for depth in range(4):
        spans = tuple(replace(s, depth=depth, last_core=depth == 3) for s in step.spans)
        out.spans = spans
        current = LoopExecution(LoopOp.CORE, spans, {}, {}, step.cudagraph_manager)
        assert bind(r, out, current)
        assert current.num_tokens_after_padding == 4
    assert lookups == [(2,)]


@pytest.mark.parametrize("change", ["same_width", "same_decode_mode"])
def test_capture_change_invalidates_an_equally_wide_frame(continuation, change):
    r, out, step = continuation
    if change == "same_width":
        step.cudagraph_manager.full_decode_sizes += (8,)
    else:
        step.cudagraph_manager.mode = CUDAGraphMode.FULL_DECODE_ONLY
    assert_miss(r, out, step)


def test_last_core_does_not_publish_a_new_frame(continuation):
    r, out, step = continuation
    builder = r._loop_input_builder
    step.spans = tuple(replace(s, last_core=True) for s in step.spans)
    assert bind(r, out, step)
    builder.update_replay_frame(r, step, single_group=True, forward_args=((), {}))
    assert builder.prepared_batch.replay_frame is None
