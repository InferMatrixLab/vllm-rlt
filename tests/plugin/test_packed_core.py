from types import SimpleNamespace

import pytest
import torch

from tests.plugin._runner_helpers import _make_runner
from vllm_rlt.core.loop_types import LoopOp, LoopSpan


@pytest.mark.parametrize("packed", (False, True))
def test_cross_round_core_uses_distinct_positions_for_a_repeated_request_slot(monkeypatch, packed):
    pytest.importorskip("vllm")
    import numpy as np
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    spans = (LoopSpan("prompt", 0, 4, 1, prefill=True), LoopSpan("prompt", 4, 4, 0, prefill=True))
    runner = _make_runner()
    runner._loop_cudagraph_manager = None
    runner.model_state = SimpleNamespace(can_pack_core=lambda: packed)
    runner.decode_query_len = 1
    runner.req_states = SimpleNamespace(
        req_id_to_index={"prompt": 3}, prefill_len=SimpleNamespace(np=np.array([0, 0, 0, 8]))
    )
    step = LoopExecution(LoopOp.CORE, spans, {}, {})
    step.compact_core = True
    output = LoopSchedulerOutput.for_step(step.op, spans)
    native_descriptor = BatchExecutionDescriptor(CUDAGraphMode.NONE, 8, 1)

    def prepare(plan, batch, descriptor, *, positions):
        assert plan is output
        assert batch.idx_mapping_np.tolist() == [3, 3]
        assert batch.num_scheduled_tokens.tolist() == [4, 4]
        assert positions is step.core_row_positions
        assert positions.tolist() == ([0, 4] if packed else [4, 0])
        assert descriptor.num_reqs is None and descriptor.num_tokens == 8
        return batch

    runner._loop_input_builder.single_logit_builder = SimpleNamespace(prepare=prepare)
    step.explicit_positions = True
    token = loop_execution.set(step)
    try:
        batch, uniform = runner.gather_batch_req_state(output, False)
        assert uniform is None and step.ordered_spans == (spans if packed else spans[::-1])
        assert step.packed_core is packed
        assert runner.prepare_inputs(output, batch, native_descriptor, 0) is batch
    finally:
        loop_execution.reset(token)


def test_cross_round_packed_inputs_reuse_mrv2_request_layout(monkeypatch):
    pytest.importorskip("vllm")
    import numpy as np
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    runner = _make_runner()
    runner.model_state = SimpleNamespace(can_pack_core=lambda: True)
    runner.decode_query_len = 1
    runner.use_pp = False
    runner.pcp_manager = None
    runner.req_states = SimpleNamespace(
        req_id_to_index={"prompt": 0, "decode": 1},
        prefill_len=SimpleNamespace(np=np.array([64, 16])),
        num_computed_prefill_tokens=np.array([24, 16]),
    )
    graphs = runner._loop_cudagraph_manager = object.__new__(LoopCudaGraphManager)
    graphs.prefill_sizes = (8, 16, 32)
    graphs.compact_core_graphs = {32: object()}
    graphs.packed_core_graphs = {16: object()}
    assert graphs.padded_compact_size(9, False) == 32
    assert graphs.padded_compact_size(33, True) is None

    prompt = LoopSpan("prompt", 24, 8, 1, prefill=True)
    decode = LoopSpan("decode", 16, 1, 0)
    spans = (prompt, decode)
    step = LoopExecution(LoopOp.CORE, spans, {}, {})
    step.compact_core = step.explicit_positions = True
    output = LoopSchedulerOutput.for_step(step.op, spans)

    def prepare(plan, batch, descriptor, *, positions):
        assert plan is output and positions is None
        assert batch.idx_mapping_np.tolist() == [1, 0]
        assert batch.num_computed_prefill_tokens_np.tolist() == [16, 24]
        assert descriptor == BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 16, None)
        return batch

    runner._loop_input_builder.single_logit_builder = SimpleNamespace(prepare=prepare)
    token = loop_execution.set(step)
    try:
        batch, uniform = runner.gather_batch_req_state(output, False)
        assert step.ordered_spans == (decode, prompt)
        assert uniform is None and not batch.decode_graph_eligible
        desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, 9, 2)
        assert runner.prepare_inputs(output, batch, desc, 0) is batch
        assert (
            step.num_tokens_after_padding == 16
            and step.cudagraph_mode_override is CUDAGraphMode.PIECEWISE
        )
    finally:
        loop_execution.reset(token)


@pytest.mark.parametrize("has_prefill", (False, True))
@pytest.mark.parametrize(
    ("prefill_pipeline", "supports_layout"),
    [(False, True), (True, False), (True, True)],
)
def test_cross_depth_core_keeps_one_logical_receipt(
    monkeypatch, has_prefill, prefill_pipeline, supports_layout
):
    pytest.importorskip("vllm")
    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.worker.loop_execution import loop_execution

    runner = _make_runner()
    runner.model = SimpleNamespace(rlt_loop_ops=True, rlt_partition_core_variants=True)
    runner.parallel_config = SimpleNamespace(tensor_parallel_size=1)
    runner.vllm_config = SimpleNamespace(lora_config=None, kv_transfer_config=None)
    runner._pending_loop_output = None
    runner._loop_states = {}
    runner._draft_states = {}
    runner._prefill_pipeline = prefill_pipeline
    runner._decode_pipeline = runner._trace_steps = False
    monkeypatch.setattr(runner, "_supports_input_layout", lambda spans, **_: supports_layout)
    runner.pcp_manager = runner.ubatch_runner = runner.speculator = None
    runner.fast_prefill = None
    runner.dcp_size = 1
    runner._loop_cudagraph_manager = None  # Partition even in eager mode.
    submissions = []
    merged = []
    compact = prefill_pipeline and supports_layout

    def submit(output):
        step = loop_execution.get()
        assert step.spans == output.spans
        assert step.compact_core is compact
        if not step.compact_core:
            assert len({(span.depth, span.propose_draft) for span in step.spans}) == 1
            assert step.merged_core == (len({span.last_core for span in step.spans}) > 1)
        merged.append(step.merged_core)
        submissions.append(output)

    monkeypatch.setattr(runner, "_submit_forward", submit)
    spans = (
        LoopSpan("a", 25, 1, 0, last_core=True),
        LoopSpan("b", 17, 1, 0),
        LoopSpan("c", 19, 1, 1, last_core=True),
        LoopSpan("d", 41, 1, 0, last_core=True),
    )
    if has_prefill:
        spans += (LoopSpan("e", 14 if prefill_pipeline else 0, 14, 0, prefill=True),)
    if prefill_pipeline and has_prefill:
        spans += (LoopSpan("e", 0, 14, 1, prefill=True),)
    output = LoopSchedulerOutput.for_step(LoopOp.CORE, spans)
    output.new_block_ids_to_zero = [11]
    runner.execute_model(output)

    groups = [tuple(step.num_scheduled_tokens) for step in submissions]
    if compact:
        assert groups == [tuple(dict.fromkeys(span.request_id for span in spans))]
    else:
        expected = [("a", "d"), ("b", "e") if has_prefill else ("b",), ("c",)]
        if prefill_pipeline and has_prefill:
            expected.append(("e",))
        assert groups == expected
    assert not any(merged)
    assert [step.new_block_ids_to_zero for step in submissions] == (
        [[11]] + [None] * (len(groups) - 1)
    )
    expected_req_ids = list(dict.fromkeys(span.request_id for span in spans))
    assert runner.sample_tokens(None).req_ids == expected_req_ids


@pytest.mark.parametrize("prefill", (False, True), ids=("decode", "mixed-prefill-decode"))
def test_same_depth_terminal_and_continuing_rows_share_one_core(monkeypatch, prefill):
    pytest.importorskip("vllm")
    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.worker.loop_execution import loop_execution

    runner = _make_runner()
    runner.model = SimpleNamespace(rlt_loop_ops=True, rlt_partition_core_variants=True)
    runner.vllm_config = SimpleNamespace(kv_transfer_config=None, lora_config=None)
    runner.parallel_config = SimpleNamespace(tensor_parallel_size=1)
    runner._draft_states, runner._loop_states = {}, {}
    runner._pending_loop_output = runner._loop_cudagraph_manager = runner.fast_prefill = None
    runner._prefill_pipeline = True
    runner._trace_steps = False
    monkeypatch.setattr(runner, "_supports_input_layout", lambda spans, **_: True)
    spans = (
        LoopSpan("decode", 24, 1, 1, last_core=True),
        LoopSpan("continue", 0, 8 if prefill else 1, 1, prefill=prefill),
    )
    submitted = []

    def submit(output):
        step = loop_execution.get()
        assert step.merged_core and not step.compact_core
        assert step.decode_slot_capacity == (0 if prefill else runner.max_num_reqs)
        submitted.append(output.spans)

    monkeypatch.setattr(runner, "_submit_forward", submit)
    runner.execute_model(LoopSchedulerOutput.for_step(LoopOp.CORE, spans))
    assert submitted == [spans]


def test_packed_inkling_cache_pages_alias_original_pass_storage():
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling2.kv_cache_view import _PagedView

    storage = torch.zeros((6, 2, 2, 4))
    passes = (storage[4:], storage[:2], storage[2:4])
    view = _PagedView.from_passes(passes)
    assert view.first_pages == (4, 0, 2)
    view.cache[view.first_pages[0] + 1].fill_(7)
    assert passes[0][1].eq(7).all()
    assert passes[1].eq(0).all() and passes[2].eq(0).all()
    misaligned = storage.as_strided(passes[1].shape, passes[1].stride(), 1)
    assert _PagedView.from_passes((passes[1], misaligned)) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Triton")
def test_packed_core_inputs_blend_dtypes_and_zero_capture_padding():
    pytest.importorskip("vllm")
    from vllm.models.inkling2.nvidia.ops.norm import rms_norm

    from vllm_rlt.models.inkling2.state import pack_core_inputs

    width, hidden = 5, 1024
    first = torch.randn((1, 2, hidden), device="cuda")
    later = torch.randn((3, 1, hidden), device="cuda", dtype=torch.bfloat16)
    routes = torch.tensor([-1, 0, -2], dtype=torch.int64, device="cuda")
    weight = torch.ones((1, hidden), device="cuda")
    norm = SimpleNamespace(weight=weight, eps=1e-6)
    out = torch.empty((3, width, hidden), device="cuda", dtype=torch.bfloat16)

    pack_core_inputs(out, first, later, routes, 3, norm, normalize_first=True, first_is_full=False)

    first_expected = rms_norm(first[0], weight[0], norm.eps, torch.bfloat16)
    torch.testing.assert_close(out[:, 0], first_expected[0].expand(3, -1), rtol=1 / 128, atol=0)
    assert torch.equal(out[:, 1], later[:, 0])
    torch.testing.assert_close(out[:, 2], first_expected[1].expand(3, -1), rtol=1 / 128, atol=0)
    assert torch.count_nonzero(out[:, 3:]).item() == 0


def test_sampling_core_groups_requests_by_depth():
    pytest.importorskip("vllm")
    runner = _make_runner()
    spans = (
        LoopSpan("a", 9, 1, 3, last_core=True),
        LoopSpan("b", 7, 1, 1),
        LoopSpan("c", 5, 1, 3, last_core=True),
        LoopSpan("d", 0, 8, 1, prefill=True),
    )
    groups = runner._build_execution_groups(
        spans,
        LoopOp.CORE,
        single_group=False,
        core_samples=True,
        block_l1=set(),
        merge_block_l1=False,
        merge_core=False,
    )
    assert [[span.request_id for span in group] for group in groups.values()] == [
        ["a", "c"],
        ["b", "d"],
    ]
    single = runner._build_execution_groups(
        spans,
        LoopOp.CORE,
        single_group=True,
        core_samples=True,
        block_l1=set(),
        merge_block_l1=False,
        merge_core=False,
    )
    assert single == {0: spans}
    assert single[0] is spans
