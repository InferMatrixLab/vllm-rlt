from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any
from weakref import ref

import pytest
import torch

from tests.plugin._runner_helpers import _make_runner
from vllm_rlt.core.loop_types import LoopOp, LoopSpan


def test_full_op_graphs_refresh_shared_metadata_once(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import cuda_graph as loop_graph

    @dataclass
    class Metadata:
        seq_lens: torch.Tensor

    monkeypatch.setattr(loop_graph, "_metadata_fields", lambda md: (("seq_lens", md.seq_lens),))
    dummy = Metadata(torch.zeros(2, dtype=torch.int32))
    buffers = loop_graph._FullGraphMetadata({"a": dummy, "b": dummy})
    live = Metadata(torch.tensor([11, 22], dtype=torch.int32))
    source = {"a": live, "b": live}

    first = buffers.stage(source)
    assert first["a"] is first["b"]
    assert first["a"].seq_lens.tolist() == [11, 22]
    target = first["a"].seq_lens

    live.seq_lens.add_(1)
    # The same prepared batch does not enqueue another refresh for the next op.
    assert buffers.stage(source) is first
    assert target.tolist() == [11, 22]

    assert buffers.stage(dict(source))["a"].seq_lens is target
    assert target.tolist() == [12, 23]


def test_full_graph_checks_borrowed_metadata_before_staging_temporaries(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import cuda_graph as loop_graph

    @dataclass
    class Metadata:
        seq_lens: torch.Tensor
        temporary: torch.Tensor

    monkeypatch.setattr(
        loop_graph,
        "_metadata_fields",
        lambda md: (("seq_lens", md.seq_lens), ("temporary", md.temporary)),
    )
    owner = torch.zeros(4, dtype=torch.int32)
    dummy = Metadata(owner[:2], torch.zeros(2))
    buffers = loop_graph._FullGraphMetadata(
        {"a": dummy, "b": dummy}, {owner.untyped_storage().data_ptr()}
    )
    live = Metadata(owner[:2], torch.ones(2))
    staged = buffers.stage({"a": live, "b": live})["a"]
    assert staged.seq_lens is dummy.seq_lens
    assert staged.temporary is not live.temporary
    assert staged.temporary.tolist() == [1.0, 1.0]

    wrong = Metadata(owner[1:3], torch.full((2,), 9.0))
    assert buffers.stage({"a": wrong, "b": wrong}) is None
    assert buffers.stage({"a": live, "b": wrong}) is None
    assert staged.temporary.tolist() == [1.0, 1.0]
    assert buffers.stage({"a": live, "b": live})["a"] is staged


def test_graph_input_staging_copies_only_live_stack_blocks():
    pytest.importorskip("vllm")
    from vllm_rlt.worker.cuda_graph import _GraphEntry

    entry = object.__new__(_GraphEntry)
    entry.stack_input_blocks = 2
    entry.borrowed_positions = False
    entry.positions_index = 3
    entry.inputs = torch.full((4, 2), -1), torch.zeros(1), None

    entry.stage_inputs((torch.arange(8).reshape(4, 2), torch.ones(1), None))

    assert entry.inputs[0].tolist() == [[0, 1], [2, 3], [-1, -1], [-1, -1]]
    assert entry.inputs[1].tolist() == [1.0]


def test_full_graph_rejects_changed_positions_or_padding_address(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import cuda_graph as loop_graph

    monkeypatch.setattr(loop_graph, "CUDAGraphWrapper", lambda function, *args: function)
    owner = SimpleNamespace(positions=torch.arange(4), is_padding=torch.zeros(4, dtype=torch.bool))
    positions = owner.positions[:2]
    padding = owner.is_padding[:2]
    inputs = (torch.zeros(2, 2), None, None, positions, torch.zeros(2))
    entry = loop_graph._GraphEntry(
        None,
        loop_graph.CUDAGraphMode.FULL,
        lambda *args: None,
        inputs,
        None,
        stack_input_blocks=1,
        padding=padding,
        persistent_inputs=owner,
        positions_index=3,
    )
    assert entry.inputs[3] is positions and entry.padding is padding
    assert entry.matches_borrowed_inputs(inputs, owner.is_padding[:2])
    assert not entry.matches_borrowed_inputs(inputs, padding.clone())
    changed = (*inputs[:3], owner.positions[1:3], inputs[4])
    assert not entry.matches_borrowed_inputs(changed, padding)


@pytest.mark.parametrize("explicit_positions", (False, True))
def test_mixed_batch_reuses_mrv2_inputs_and_metadata_until_batch_changes(
    monkeypatch,
    explicit_positions,
):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_rlt.models.inkling2.model_state import LoopInklingModelState
    from vllm_rlt.models.inkling2.state import _InklingBatchState, _InklingState
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    calls = []

    def make_inputs(self, output, state, descriptor, num_loras):
        calls.append("inputs")
        return SimpleNamespace(req_ids=state.req_ids)

    def prepare_attn(self, batch):
        calls.append("block tables")
        return object(), object()

    def build_metadata(self, *args):
        calls.append("builder")
        return {}

    monkeypatch.setattr(GPUModelRunner, "prepare_inputs", make_inputs)
    monkeypatch.setattr(GPUModelRunner, "prepare_attn", prepare_attn)
    monkeypatch.setattr(DefaultModelState, "prepare_attn", build_metadata)
    runner = _make_runner()
    runner._loop_cudagraph_manager = None
    runner._decode_pipeline = False
    runner.model = object()
    runner.pcp_manager = runner.ubatch_runner = runner.speculator = runner.fast_prefill = None
    runner.dcp_size = 1
    runner.req_states = SimpleNamespace(num_computed_tokens_np=[8, 0])
    batch = SimpleNamespace(
        req_ids=["decode", "prefill"],
        idx_mapping_np=[0, 1],
        num_scheduled_tokens=[1, 7],
        is_prefilling_np=[False, True],
        has_prefill=True,
        num_draft_tokens_np=None,
    )
    model_state = object.__new__(LoopInklingModelState)
    descriptor = SimpleNamespace(cg_mode=CUDAGraphMode.NONE)
    state_store = {}
    old_spans = (LoopSpan("decode", 8, 1, 0), LoopSpan("prefill", 0, 7, 0, prefill=True))

    def prepare(op, prefill_start, prefill_count):
        runner.req_states.num_computed_tokens_np[1] = prefill_start
        batch.num_scheduled_tokens[1] = prefill_count
        step = LoopExecution(
            op,
            (
                LoopSpan("decode", 8, 1, 0),
                LoopSpan("prefill", prefill_start, prefill_count, 0, prefill=True),
            ),
            state_store,
            {},
        )
        step.explicit_positions = explicit_positions
        token = loop_execution.set(step)
        try:
            inputs = runner.prepare_inputs(None, batch, descriptor, 0)
            blocks, slots = runner.prepare_attn(inputs)
            return inputs, model_state.prepare_attn(
                inputs, descriptor.cg_mode, blocks, slots, [], None
            )
        finally:
            loop_execution.reset(token)

    first_inputs, first_metadata = prepare(LoopOp.PRELUDE, 0, 7)
    assert runner._loop_input_builder.prepared_batch.keep_model_state is not explicit_positions
    stack = torch.arange(10).view(1, 10, 1)
    packed = _InklingBatchState(
        _InklingState(stack, stack[0].clone(), stack.clone(), None, 0, 0, uses_graph_stack=True),
        old_spans,
        state_store,
    )
    if not explicit_positions:
        runner._loop_input_builder.prepared_batch.packed_state = packed
    next_inputs, next_metadata = prepare(LoopOp.CORE, 0, 7)
    assert next_inputs is first_inputs and next_metadata is first_metadata
    assert runner._loop_input_builder.prepared_batch.packed_state is (
        None if explicit_positions else packed
    )
    assert not state_store
    assert calls == ["inputs", "block tables", "builder"]

    changed_inputs, changed_metadata = prepare(LoopOp.CORE, 0, 6)
    assert changed_inputs is not first_inputs and changed_metadata is not first_metadata
    assert runner._loop_input_builder.prepared_batch.packed_state is None
    if not explicit_positions:
        stack.fill_(-1)
        assert state_store["decode"][8].stack.flatten().tolist() == [0]
        assert state_store["prefill"][0].stack.flatten().tolist() == list(range(1, 8))
    assert calls == ["inputs", "block tables", "builder"] * 2

    spans = (old_spans[0], LoopSpan("prefill", 0, 6, 2, prefill=True))
    assert (
        runner._loop_input_builder.get_input_row_keys(
            runner, LoopExecution(LoopOp.CORE, spans, {}, {}), batch, 0
        )
        is None
    )
    assert (
        runner._loop_input_builder.get_input_row_keys(
            runner, LoopExecution(LoopOp.CODA, spans, {}, {}), batch, 0
        )
        is not None
    )

    # The same slot and graph width can belong to the next WCPB chunk.
    moved_inputs, moved_metadata = prepare(LoopOp.PRELUDE, 6, 6)
    assert moved_inputs is not changed_inputs and moved_metadata is not changed_metadata
    assert calls == ["inputs", "block tables", "builder"] * 3


def test_prepared_hit_preserves_input_order_and_contiguous_prefill_chunks(monkeypatch):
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
    runner.req_states = SimpleNamespace(num_computed_tokens_np=[8, 0])
    batch = SimpleNamespace(
        req_ids=["decode", "prefill"],
        idx_mapping_np=[0, 1],
        num_scheduled_tokens=[1, 7],
        is_prefilling_np=[False, True],
        has_prefill=True,
        num_draft_tokens_np=None,
    )
    descriptor = object()
    decode = LoopSpan("decode", 8, 1, 0)
    chunk0 = LoopSpan("prefill", 0, 3, 0, prefill=True)
    chunk1 = LoopSpan("prefill", 3, 4, 0, prefill=True)

    def run(op, spans, *, explicit=False):
        step = LoopExecution(op, spans, {}, {})
        step.explicit_positions = explicit
        token = loop_execution.set(step)
        try:
            return runner.prepare_inputs(None, batch, descriptor, 0), step.ordered_spans
        finally:
            loop_execution.reset(token)

    first, ordered = run(LoopOp.PRELUDE, (chunk0, decode, chunk1), explicit=True)
    assert ordered == (decode, chunk0, chunk1)
    second, hit_ordered = run(LoopOp.PRELUDE, (chunk0, decode, chunk1), explicit=True)
    assert second is first and hit_ordered == (decode, chunk0, chunk1)

    single = LoopSpan("prefill", 0, 7, 0, prefill=True)
    third, single_ordered = run(LoopOp.CORE, (single, decode), explicit=True)
    assert third is first and single_ordered == (decode, single)


@pytest.mark.parametrize(("rows", "expected"), ((1, 1), (3, 4), (15, 16), (16, 16), (17, None)))
def test_decode_padding_chooses_smallest_captured_bucket(rows, expected):
    pytest.importorskip("vllm")
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

    graphs = object.__new__(LoopCudaGraphManager)
    graphs.full_decode_sizes = (1, 2, 4, 8, 16)

    assert graphs.get_padded_num_reqs(rows) == expected


def test_graph_input_layout_ignores_only_singleton_strides():
    pytest.importorskip("vllm")
    from vllm_rlt.worker.cuda_graph import _graph_input_layout

    captured = torch.empty(1, 1, 16)
    row = torch.empty(1, 4, 16)[:, 1:2].clone()
    assert row.stride() != captured.stride()
    assert _graph_input_layout(row) == _graph_input_layout(captured)
    assert _graph_input_layout(torch.empty(1, 1, 32)[:, :, ::2]) != _graph_input_layout(captured)


def test_explicit_position_update_preserves_mrv2_admission_staging(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    def keep_native_request_updates(self, output):
        self.req_states.num_computed_tokens_np[0] = 7

    def position_pool(dtype):
        return SimpleNamespace(copy_to_uva=lambda values: torch.tensor(values, dtype=dtype))

    monkeypatch.setattr(GPUModelRunner, "update_requests", keep_native_request_updates)
    runner = _make_runner()
    runner._loop_position_slots = position_pool(torch.int64)
    runner._loop_positions = position_pool(torch.int32)
    # The native add_requests path owns the staging methods on this writer.
    gpu = torch.tensor([7, 0, 123], dtype=torch.int32)
    runner.req_states = SimpleNamespace(
        req_id_to_index={"existing": 0, "admitted": 1},
        num_computed_tokens=SimpleNamespace(gpu=gpu),
        num_computed_tokens_np=[0, 0, 123],
        num_computed_prefill_tokens=[0, 0, 0],
        prefill_len=SimpleNamespace(np=[32, 64, 256]),
    )
    spans = (LoopSpan("existing", 39, 1, 0), LoopSpan("admitted", 0, 7, 0, prefill=True))
    step = LoopExecution(LoopOp.PRELUDE, spans, {}, {})
    step.explicit_positions = True
    token = loop_execution.set(step)
    try:
        runner.update_requests(None)
    finally:
        loop_execution.reset(token)

    assert runner.req_states.num_computed_tokens_np == [39, 0, 123]
    assert runner.req_states.num_computed_prefill_tokens == [32, 0, 0]
    assert gpu.tolist() == [39, 0, 123]


@pytest.mark.parametrize(
    ("explicit_positions", "prefill", "draft_op", "tp"),
    (
        (False, True, None, 1),
        (True, True, None, 1),
        (True, False, None, 1),
        (False, False, LoopOp.CORE, 1),
        (False, False, LoopOp.CODA, 1),
        (False, False, None, 2),
        (False, False, None, 4),
        (False, True, None, 2),
        (False, True, None, 4),
    ),
)
def test_graph_padding_preserves_actual_token_positions(
    monkeypatch,
    explicit_positions,
    prefill,
    draft_op,
    tp,
):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_rlt.models.inkling2.model_state import LoopInklingModelState
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    runner = _make_runner()
    runner.parallel_config = SimpleNamespace(tensor_parallel_size=tp, data_parallel_size=1)
    runner._decode_pipeline = False
    runner.model = object()
    runner.fast_prefill = runner.pcp_manager = runner.ubatch_runner = runner.speculator = None
    runner.dcp_size = 1
    runner._loop_cudagraph_manager = object.__new__(LoopCudaGraphManager)
    runner._loop_input_builder.tp_graph_padding = tp > 1
    runner._loop_input_builder.self_speculation = draft_op is not None
    runner._loop_cudagraph_manager.mode = CUDAGraphMode.FULL_AND_PIECEWISE
    runner._loop_cudagraph_manager.piecewise_sizes = (8, 16, 32)
    runner._loop_cudagraph_manager.full_decode_sizes = (1, 2, 4)
    spans = (
        (LoopSpan("a", 8, 1, 0), LoopSpan("b", 32, 14, 0, prefill=True))
        if prefill
        else (LoopSpan("a", 8, 1, 0), LoopSpan("b", 9, 1, 0), LoopSpan("c", 10, 1, 0))
    )
    if draft_op is not None:
        spans = tuple(
            replace(span, propose_draft=draft_op is LoopOp.CORE, draft_coda=draft_op is LoopOp.CODA)
            for span in spans
        )
    real_positions = [
        position for span in spans for position in range(span.token_start, span.token_end)
    ]
    runner.req_states = SimpleNamespace(num_computed_tokens_np=[span.token_start for span in spans])
    state = SimpleNamespace(
        req_ids=[span.request_id for span in spans],
        idx_mapping_np=list(range(len(spans))),
        num_scheduled_tokens=[span.token_count for span in spans],
        is_prefilling_np=[span.prefill for span in spans],
        has_prefill=prefill,
        num_draft_tokens_np=None,
        num_tokens=len(real_positions),
    )
    expected = (
        BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 16, None)
        if prefill
        else BatchExecutionDescriptor(CUDAGraphMode.FULL, 4, 4, 1, 1)
    )

    def prepare_upstream(self, output, batch, descriptor, loras):
        assert descriptor == expected
        return SimpleNamespace(
            req_ids=state.req_ids,
            num_tokens=batch.num_tokens,
            input_ids=torch.ones(expected.num_tokens),
            positions=torch.tensor([*real_positions, -1]),
        )

    def prepare_metadata(self, input_batch, cudagraph_mode, *args):
        assert cudagraph_mode is expected.cg_mode
        return {}

    monkeypatch.setattr(GPUModelRunner, "prepare_inputs", prepare_upstream)
    monkeypatch.setattr(DefaultModelState, "prepare_attn", prepare_metadata)
    model_state = object.__new__(LoopInklingModelState)
    step = LoopExecution(draft_op or LoopOp.CORE, spans, {}, {})
    step.explicit_positions = explicit_positions
    token = loop_execution.set(step)
    try:
        desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, state.num_tokens, len(spans))
        inputs = runner.prepare_inputs(None, state, desc, 0)
        model_state.prepare_attn(inputs, desc.cg_mode, (), None, [], None)
    finally:
        loop_execution.reset(token)

    assert step.ordered_spans == spans and step.num_tokens_after_padding == expected.num_tokens
    if draft_op is None:
        assert step.prepared_batch is not None
        assert step.prepared_batch.keep_model_state is not explicit_positions
    else:
        assert step.prepared_batch is None
    assert inputs.num_tokens == state.num_tokens
    assert inputs.positions.tolist() == [*real_positions, 0]
    assert inputs.input_ids.tolist() == [1] * state.num_tokens + [0]
    runner.req_states.num_computed_tokens_np[-1] -= 1
    assert (
        runner._loop_input_builder.get_input_row_keys(runner, step, state, 0, allow_drafts=True)
        is None
    )


def test_prepared_decode_slots_reuse_native_block_tables(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.worker.loop_execution import PreparedBatch

    def unexpected_slot_computation(*args):
        pytest.fail("the fused input path already prepared the slot mappings")

    monkeypatch.setattr(GPUModelRunner, "prepare_attn", unexpected_slot_computation)
    tables = (torch.zeros((4, 2), dtype=torch.int32),)
    slots = torch.tensor([[5, 8, 9, -1, -1, -1]])
    computed = torch.tensor([2, 8, 4])
    batch = SimpleNamespace(
        idx_mapping=torch.tensor([0, 2, 1]),
        num_reqs_after_padding=4,
        num_tokens_after_padding=4,
    )
    calls = []

    def gather(indices, *, num_reqs_padded, num_computed_tokens):
        assert indices is batch.idx_mapping
        assert num_reqs_padded == 4
        assert num_computed_tokens is computed
        calls.append(indices)
        return tables

    runner = _make_runner()
    runner.block_tables = SimpleNamespace(gather_block_tables=gather, slot_mappings=slots)
    runner.req_states = SimpleNamespace(num_computed_tokens=SimpleNamespace(gpu=computed))
    runner._loop_input_builder.prepared_batch = PreparedBatch(
        (), None, batch, decode_slots_prepared=True
    )

    attention = runner.prepare_attn(batch)
    assert attention[0] is tables
    assert attention[1].data_ptr() == slots.data_ptr()
    assert attention[1].tolist() == [[5, 8, 9, -1]]
    assert runner.prepare_attn(batch) is attention
    assert len(calls) == 1


def _inkling_attn_builder(**overrides):
    from vllm.models.inkling2.nvidia.attention import Inkling2AttentionMetadataBuilder

    builder = object.__new__(Inkling2AttentionMetadataBuilder)
    builder.__dict__.update(
        {
            "aot_schedule": True,
            "dcp_world_size": 1,
            "rswa_window": None,
            "reorder_batch_threshold": 1,
            "use_full_cuda_graph": False,
            "max_num_splits": 0,
            "max_cudagraph_size": None,
            **overrides,
        }
    )
    return builder


def test_inkling_metadata_disables_only_its_unused_flash_attention_schedule(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_rlt.models.inkling2.model_state import LoopInklingModelState

    relative = _inkling_attn_builder()
    other = SimpleNamespace(aot_schedule=True)
    groups = [[SimpleNamespace(metadata_builders=[relative, other])]]
    seen = []

    def prepare(self, *args):
        seen.append((args[6], relative.aot_schedule, other.aot_schedule))
        return {}

    monkeypatch.setattr(DefaultModelState, "prepare_attn", prepare)
    model_state = object.__new__(LoopInklingModelState)
    for for_capture in (True, False):
        model_state.prepare_attn(None, None, None, None, groups, None, for_capture=for_capture)

    assert seen == [(True, False, True), (False, False, True)]


def test_sconv_shares_query_layout_and_preserves_group_kv_metadata():
    pytest.importorskip("vllm")
    from vllm.models.inkling.nvidia.sconv_swa_attn import (
        InklingSconvMetadata,
        InklingSconvMetadataBuilder,
    )

    from vllm_rlt.models.inkling2.metadata import (
        _share_sconv_sequence_metadata,
        step_metadata_cache,
    )

    calls = []

    def native_build(common_prefix_len, common, fast_build):
        calls.append(common)
        return InklingSconvMetadata(
            block_table=common.block_table_tensor,
            slot_mapping=common.slot_mapping,
            seq_idx=torch.zeros_like(common.slot_mapping),
            query_start=torch.ones_like(common.slot_mapping),
        )

    def make_builder():
        builder = object.__new__(InklingSconvMetadataBuilder)
        builder.build = native_build
        _share_sconv_sequence_metadata(builder)
        return builder

    def make_batch(query_offsets, block):
        return SimpleNamespace(
            query_start_loc=query_offsets,
            num_reqs=2,
            slot_mapping=torch.arange(6) + block,
            block_table_tensor=torch.tensor([[block]]),
        )

    first, second = make_builder(), make_builder()
    offsets = torch.tensor([0, 2, 6])
    first_group, next_group = make_batch(offsets, 2), make_batch(offsets, 3)
    other_layout = make_batch(torch.tensor([0, 3, 6]), 4)

    handle = step_metadata_cache.set({})
    try:
        native = first.build(0, first_group)
        shared = second.build(0, next_group)
        separate = second.build(0, other_layout)
    finally:
        step_metadata_cache.reset(handle)

    assert calls == [first_group, other_layout]
    assert shared.seq_idx is native.seq_idx
    assert shared.query_start is native.query_start
    assert shared.slot_mapping is next_group.slot_mapping
    assert shared.block_table is next_group.block_table_tensor
    assert separate.seq_idx is not shared.seq_idx
    assert second.build(0, next_group).seq_idx is not shared.seq_idx


def test_inkling_attn_metadata_shares_geometry_via_update_block_table():
    pytest.importorskip("vllm")
    from vllm.models.inkling2.nvidia.attention import Inkling2AttentionMetadata

    from vllm_rlt.models.inkling2.metadata import _share_inkling_attn_metadata, step_metadata_cache

    calls, qsl, seqs = [], torch.tensor([0, 1, 2], dtype=torch.int32), torch.tensor([12, 16])
    builder = _inkling_attn_builder(use_full_cuda_graph=True, max_cudagraph_size=64)

    def native_build(_, c, fast=False):
        calls.append(c)
        return Inkling2AttentionMetadata(2, 1, qsl, 16, seqs, c.block_table_tensor, c.slot_mapping)

    def make(rows, slots):
        return SimpleNamespace(
            query_start_loc=qsl,
            num_reqs=2,
            num_actual_tokens=2,
            max_query_len=1,
            max_seq_len=16,
            causal=True,
            mm_req_doc_ranges=None,
            block_table_tensor=rows,
            slot_mapping=slots,
        )

    builder.build = native_build
    _share_inkling_attn_metadata(builder)
    c1 = make(torch.tensor([[1, 2]]), torch.tensor([10, 11]))
    c2 = make(torch.tensor([[3, 4]]), torch.tensor([20, 21]))
    tok = step_metadata_cache.set({})
    try:
        m1, m2 = builder.build(0, c1), builder.build(0, c2)
    finally:
        step_metadata_cache.reset(tok)
    assert len(calls) == 1 and m2.block_table is c2.block_table_tensor
    assert m2.slot_mapping is c2.slot_mapping and m2.query_start_loc is m1.query_start_loc
    assert m2.seq_lens is m1.seq_lens


def test_full_metadata_layout_resolves_live_cuda_fields_and_order(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadata
    from vllm.models.inkling2.nvidia.attention import Inkling2AttentionMetadata

    from vllm_rlt.worker import cuda_graph as loop_graph

    class CudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def cuda_tensor(*shape, dtype=torch.int32):
        return torch.empty(shape, dtype=dtype).as_subclass(CudaTensor)

    attention = Inkling2AttentionMetadata(
        num_actual_tokens=2,
        max_query_len=1,
        query_start_loc=cuda_tensor(3),
        max_seq_len=16,
        seq_lens=cuda_tensor(2),
        block_table=cuda_tensor(2, 6)[:, ::2],
        slot_mapping=cuda_tensor(2, dtype=torch.int64),
    )
    conv = InklingSconvMetadata(
        attention.block_table, attention.slot_mapping, cuda_tensor(2), cuda_tensor(2)
    )
    fields_calls = []
    original = loop_graph.fields

    def track_fields(cls):
        fields_calls.append(cls)
        return original(cls)

    loop_graph._metadata_field_names.cache_clear()
    monkeypatch.setattr(loop_graph, "fields", track_fields)
    layers = {"conv": conv, "attn": attention, "conv_alias": conv}
    layout = loop_graph._metadata_layout(layers)
    assert [kind for kind, _ in layout] == [InklingSconvMetadata, Inkling2AttentionMetadata]
    assert [name for name, _ in layout[0][1]] == [
        "block_table",
        "slot_mapping",
        "seq_idx",
        "query_start",
    ]
    assert [name for name, _ in layout[1][1]] == [
        "query_start_loc",
        "seq_lens",
        "block_table",
        "slot_mapping",
    ]
    assert dict(layout[1][1])["block_table"] == ((2, 3), (6, 2), torch.int32)

    attention.scheduler_metadata = torch.empty(2, 2)
    assert loop_graph._metadata_layout(layers) == layout
    attention.scheduler_metadata = cuda_tensor(2, 4, dtype=torch.int64)[:, ::2]
    changed = loop_graph._metadata_layout(layers)
    assert changed[1][1][-1] == ("scheduler_metadata", ((2, 2), (4, 2), torch.int64))
    second = replace(attention, scheduler_metadata=cuda_tensor(1, 2))
    changed_aliases = loop_graph._metadata_layout(
        {"attn": attention, "other": second, "conv": conv}
    )
    assert [kind for kind, _ in changed_aliases] == [
        Inkling2AttentionMetadata,
        Inkling2AttentionMetadata,
        InklingSconvMetadata,
    ]
    assert changed_aliases[1][1][-1] == ("scheduler_metadata", ((1, 2), (2, 1), torch.int32))
    assert fields_calls == [InklingSconvMetadata, Inkling2AttentionMetadata]
    original_attention = ref(attention)
    ephemeral_tensor = ref(attention.scheduler_metadata)
    del attention, layers
    assert original_attention() is None and ephemeral_tensor() is None


@pytest.mark.parametrize(
    "op,counts,prefill,depths,expected",
    [
        (LoopOp.CORE, (1, 1, 1), False, (0, 0, 0), 4),
        (LoopOp.CORE, (1, 1, 1), False, (1, 1, 1), 4),
        (LoopOp.CODA, (1, 1, 1), False, (0, 1, 2), 4),
        (LoopOp.PRELUDE, (1, 1), False, (0, 0), 2),
        (LoopOp.CORE, (1,) * 5, False, (0,) * 5, 8),
        (LoopOp.CORE, (1,) * 17, False, (0,) * 17, None),
        (LoopOp.PRELUDE, (1,), True, (0,), 8),
        (LoopOp.CORE, (5, 3), True, (1, 1), 8),
        (LoopOp.CODA, (8, 1), True, (2, 2), 16),
        (LoopOp.CORE, (17,), True, (2,), None),
    ],
)
def test_tp_group_dispatch_by_live_tokens(op, counts, prefill, depths, expected):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
    from vllm_rlt.worker.loop_execution import LoopExecution

    runner = _make_runner()
    runner.parallel_config = SimpleNamespace(tensor_parallel_size=2, data_parallel_size=1)
    builder = runner._loop_input_builder
    builder.tp_graph_padding = True
    graphs = runner._loop_cudagraph_manager = object.__new__(LoopCudaGraphManager)
    graphs.mode = CUDAGraphMode.FULL_AND_PIECEWISE
    graphs.full_decode_sizes = (1, 2, 4, 8)
    graphs.piecewise_sizes = (8, 16)
    spans = tuple(
        LoopSpan(str(i), 128, n, depth, prefill=prefill, last_core=op is LoopOp.CORE)
        for i, (n, depth) in enumerate(zip(counts, depths, strict=True))
    )
    step = LoopExecution(op, spans, {}, {})
    rows = tuple(
        (s.request_id, i, s.token_start, s.token_count, prefill) for i, s in enumerate(spans)
    )
    state = SimpleNamespace(num_tokens=sum(counts), has_prefill=prefill)
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, sum(counts), len(spans))
    actual = builder._pad_graph_inputs(runner, step, state, desc, rows)
    assert step.is_uniform_decode is (not prefill)
    if expected is None:
        assert actual is desc and graphs.mode_for(step) is CUDAGraphMode.NONE
    else:
        mode = CUDAGraphMode.PIECEWISE if prefill else CUDAGraphMode.FULL
        assert graphs.mode_for(step) is actual.cg_mode is mode
        assert actual.num_tokens == expected
        assert actual.num_reqs == (None if prefill else expected)
        assert step.num_tokens_after_padding == (expected if expected > sum(counts) else None)


@pytest.mark.parametrize(
    "case", ["tp1", "dp", "disabled", "draft", "mixed_core", "packed", "exact", "pad"]
)
def test_local_rows_do_not_select_the_tp_bucket(case):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
    from vllm_rlt.worker.loop_execution import LoopExecution

    runner = _make_runner()
    runner.parallel_config = SimpleNamespace(
        tensor_parallel_size=1 if case in ("tp1", "dp") else 2,
        data_parallel_size=2 if case == "dp" else 1,
    )
    runner.vllm_config = SimpleNamespace(parallel_config=runner.parallel_config)
    builder = runner._loop_input_builder
    builder.tp_graph_padding = case != "disabled"
    graphs = runner._loop_cudagraph_manager = object.__new__(LoopCudaGraphManager)
    graphs.mode = CUDAGraphMode.FULL_AND_PIECEWISE
    graphs.full_decode_sizes = (1, 2, 4)
    n = 4 if case == "exact" else 3
    spans = tuple(
        LoopSpan(str(i), 32, 1, int(i == 0 and case == "mixed_core"), propose_draft=case == "draft")
        for i in range(n)
    )
    step = LoopExecution(LoopOp.CORE, spans, {}, {})
    step.packed_core = case == "packed"
    batch = SimpleNamespace(num_tokens=n, has_prefill=False)
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, n, n)
    if case in ("exact", "pad"):
        chosen = builder._pad_graph_inputs(runner, step, batch, desc)
        assert chosen.num_tokens == 4
        with pytest.raises(SystemExit, match="incompatible local rows"):
            builder._check_graph_rows(runner, step, batch, None, transfer=False)
    else:
        rows = (
            tuple((s.request_id, i, 32, 1, False) for i, s in enumerate(spans))
            if case == "dp"
            else None
        )
        assert builder._pad_graph_inputs(runner, step, batch, desc, rows) is desc
        expected_override = None if case in ("tp1", "dp") else CUDAGraphMode.NONE
        assert step.cudagraph_mode_override is expected_override


@pytest.mark.parametrize("case", ["last_token", "mixed", "duplicate", "decode"])
def test_tp_explicit_prefill_positions_need_one_query_per_request(case):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
    from vllm_rlt.worker.loop_execution import LoopExecution

    runner = _make_runner()
    runner.parallel_config = SimpleNamespace(tensor_parallel_size=2, data_parallel_size=1)
    builder = runner._loop_input_builder
    builder.tp_graph_padding = True
    graphs = runner._loop_cudagraph_manager = object.__new__(LoopCudaGraphManager)
    graphs.mode = CUDAGraphMode.FULL_AND_PIECEWISE
    graphs.piecewise_sizes = (8, 16)
    spans = (LoopSpan("a", 512, 1, 0, prefill=case != "decode", explicit_position=True),)
    if case == "duplicate":
        spans += (LoopSpan("a", 513, 2, 0, prefill=True, explicit_position=True),)
    elif case == "mixed":
        spans += (LoopSpan("b", 16, 1, 0),)
    step = LoopExecution(LoopOp.PRELUDE, spans, {}, {})
    step.explicit_positions = True
    n = sum(s.token_count for s in spans)
    state = SimpleNamespace(num_tokens=n, has_prefill=case != "decode")
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, n, len(spans))
    rows = tuple(
        (s.request_id, i, s.token_start, s.token_count, s.prefill) for i, s in enumerate(spans)
    )
    actual = builder._pad_graph_inputs(runner, step, state, desc, rows)
    if case in ("last_token", "mixed"):
        assert actual.cg_mode is CUDAGraphMode.PIECEWISE
        assert actual.num_tokens == 8 and not step.is_uniform_decode
    else:
        assert actual is desc and step.cudagraph_mode_override is CUDAGraphMode.NONE


def test_tp_pre_dispatch_fallback_logs_once_per_distinct_cause(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker import input_batch, parallel_graph
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
    from vllm_rlt.worker.loop_execution import LoopExecution

    logged: list[str] = []
    monkeypatch.setattr(
        parallel_graph.logger,
        "info",
        lambda msg, *args: logged.append(msg % args if args else msg),
    )

    runner = _make_runner()
    runner.parallel_config = SimpleNamespace(tensor_parallel_size=2, data_parallel_size=1)
    builder = runner._loop_input_builder
    builder.tp_graph_padding = True
    graphs = runner._loop_cudagraph_manager = object.__new__(LoopCudaGraphManager)
    graphs.mode = CUDAGraphMode.FULL_AND_PIECEWISE
    graphs.full_decode_sizes = (1, 2, 4)
    graphs.piecewise_sizes = (8, 16)

    # Repeated oversized prefill batches log only once for the same cause.
    for tokens in (17, 24):
        span = LoopSpan("a", 0, tokens, 0, prefill=True)
        step = LoopExecution(LoopOp.PRELUDE, (span,), {}, {})
        state = SimpleNamespace(num_tokens=tokens, has_prefill=True)
        desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, tokens, 1)
        assert builder._pad_graph_inputs(runner, step, state, desc) is desc
        assert step.cudagraph_mode_override is CUDAGraphMode.NONE

    # A distinct cause (mixed-depth CORE) logs once more, not on repeats.
    for _ in range(2):
        spans = (LoopSpan("a", 8, 1, 0), LoopSpan("b", 9, 1, 1))
        step = LoopExecution(LoopOp.CORE, spans, {}, {})
        state = SimpleNamespace(num_tokens=2, has_prefill=False)
        desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, 2, 2)
        assert builder._pad_graph_inputs(runner, step, state, desc) is desc
        assert step.cudagraph_mode_override is CUDAGraphMode.NONE

    assert len(logged) == 2
    assert "no matching PIECEWISE graph bucket" in logged[0]
    assert "mixed_core_depth" in logged[1]

    # DP > 1 and disabled TP graph padding must short-circuit before scanning spans.
    monkeypatch.setattr(
        input_batch,
        "_direct_group_ineligibility_reason",
        lambda *_: pytest.fail("should short-circuit before walking step.spans"),
    )
    span = LoopSpan("a", 8, 1, 0)
    step = LoopExecution(LoopOp.CORE, (span,), {}, {})
    state = SimpleNamespace(num_tokens=1, has_prefill=False)
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, 1, 1)
    builder.tp_graph_padding = False
    assert builder._pad_graph_inputs(runner, step, state, desc) is desc
    assert step.cudagraph_mode_override is CUDAGraphMode.NONE
    builder.tp_graph_padding = True
    runner.parallel_config = SimpleNamespace(tensor_parallel_size=2, data_parallel_size=2)
    step2 = LoopExecution(LoopOp.CORE, (span,), {}, {})
    assert builder._pad_graph_inputs(runner, step2, state, desc) is desc
    assert step2.cudagraph_mode_override is CUDAGraphMode.NONE


def test_nested_metadata_shares_discovery_across_layout_lookup_and_full_bindings(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker import cuda_graph as loop_graph

    class _CudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def ctensor(*shape: int, fill: int = 0) -> torch.Tensor:
        return torch.full(shape, fill, dtype=torch.int32).as_subclass(_CudaTensor)

    @dataclass
    class _DeepInner:
        sched: torch.Tensor
        opt_extra: torch.Tensor | None = None

    @dataclass
    class _DecodeSub:
        block_table: torch.Tensor
        inner: _DeepInner

    @dataclass
    class _OuterMeta:
        seq_lens: torch.Tensor
        decode: _DecodeSub | None = None
        opt_top: torch.Tensor | None = None

    bt_a = ctensor(2, 4, fill=1)
    seq_a = ctensor(2, fill=5)
    meta_a = {"l0": _OuterMeta(seq_a, _DecodeSub(bt_a, _DeepInner(ctensor(2, 2, fill=3))))}
    meta_b = {"l0": _OuterMeta(seq_a, _DecodeSub(bt_a, _DeepInner(ctensor(2, 3, fill=3))))}

    # Deep nested tensor difference must produce distinct layout signatures.
    assert loop_graph._metadata_layout(meta_a) != loop_graph._metadata_layout(meta_b)

    # Register schema during capture via _FullGraphMetadata + _entry_key, then forbid
    # recursive discovery during replay lookup and staging.
    graphs = object.__new__(loop_graph.LoopCudaGraphManager)
    graphs.warming_up = True
    graphs._full_layout_ids = {}
    graphs._full_layout_schemas = set()
    persistent = {seq_a.untyped_storage().data_ptr(), bt_a.untyped_storage().data_ptr()}
    stager = loop_graph._FullGraphMetadata(meta_a, persistent)
    graphs._capture_metadata = stager

    hidden = torch.zeros((2, 4))
    key_a = graphs._entry_key(CUDAGraphMode.FULL, ("core", 0), 2, (hidden,), None, meta_a, None, 1)
    assert key_a is not None
    assert len(graphs._full_layout_schemas) == 1

    graphs.warming_up = False
    monkeypatch.setattr(
        loop_graph,
        "_discover_metadata_schema",
        lambda *_: pytest.fail("replay lookup must reuse capture-recorded schema paths"),
    )

    # Matching replay (different inner tensor values, same shape + borrowed views) hits key_a.
    live_ok = {"l0": _OuterMeta(seq_a, _DecodeSub(bt_a, _DeepInner(ctensor(2, 2, fill=9))))}
    assert (
        graphs._entry_key(CUDAGraphMode.FULL, ("core", 0), 2, (hidden,), None, live_ok, None, 1)
        == key_a
    )
    staged = stager.stage(live_ok)
    assert staged is not None
    assert staged["l0"].decode.block_table is bt_a
    assert torch.equal(staged["l0"].decode.inner.sched, live_ok["l0"].decode.inner.sched)

    # Differing deep tensor shape misses _entry_key without running discovery.
    assert (
        graphs._entry_key(CUDAGraphMode.FULL, ("core", 0), 2, (hidden,), None, meta_b, None, 1)
        is None
    )

    # Optional field becoming a CUDA tensor (top-level or deep nested) must miss lookup.
    live_opt_deep = {
        "l0": _OuterMeta(
            seq_a, _DecodeSub(bt_a, _DeepInner(ctensor(2, 2, fill=9), opt_extra=ctensor(1)))
        )
    }
    live_opt_top = {
        "l0": _OuterMeta(
            seq_a, _DecodeSub(bt_a, _DeepInner(ctensor(2, 2, fill=9))), opt_top=ctensor(1)
        )
    }
    assert (
        graphs._entry_key(
            CUDAGraphMode.FULL, ("core", 0), 2, (hidden,), None, live_opt_deep, None, 1
        )
        is None
    )
    assert (
        graphs._entry_key(
            CUDAGraphMode.FULL, ("core", 0), 2, (hidden,), None, live_opt_top, None, 1
        )
        is None
    )

    # Optional field set to a CPU tensor remains absent from CUDA layout (matches capture).
    live_opt_cpu = {
        "l0": _OuterMeta(
            seq_a, _DecodeSub(bt_a, _DeepInner(ctensor(2, 2, fill=9), opt_extra=torch.zeros(1)))
        )
    }
    assert (
        graphs._entry_key(
            CUDAGraphMode.FULL, ("core", 0), 2, (hidden,), None, live_opt_cpu, None, 1
        )
        == key_a
    )


def test_full_metadata_schema_rejects_scalar_tensor_opaque_and_alias_drift() -> None:
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker import cuda_graph as loop_graph

    class _CudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def ctensor(*shape: int, fill: int = 0) -> torch.Tensor:
        return torch.full(shape, fill, dtype=torch.int32).as_subclass(_CudaTensor)

    class _OpaqueA:
        def __init__(self, block_tables=None):
            if block_tables is not None:
                self.block_tables = block_tables

    class _OpaqueB:
        def __init__(self, block_tables=None):
            if block_tables is not None:
                self.block_tables = block_tables

    @dataclass
    class _NestedScalar:
        nested_flag: bool | torch.Tensor = False

    @dataclass
    class _ScalarOrTensorMeta:
        seq_lens: torch.Tensor
        causal: bool | torch.Tensor = True
        num_reqs: int | torch.Tensor = 2
        decode: Any = None

    # 1. Unbound scalar (top-level or nested, e.g. causal: bool | Tensor) becoming a
    #    CUDA tensor must fail both _entry_key() and stage(); structural scalar becoming
    #    a multi-element tensor must fail closed without raising or keeping stale staged.
    seq = ctensor(2, fill=1)
    hidden = torch.zeros((2, 4))
    captured_meta = {
        "l0": _ScalarOrTensorMeta(seq, causal=True, num_reqs=2, decode=_NestedScalar())
    }
    stager = loop_graph._FullGraphMetadata(
        captured_meta,
        {seq.untyped_storage().data_ptr()},
        structural_scalars=frozenset({"num_reqs"}),
    )
    graphs = object.__new__(loop_graph.LoopCudaGraphManager)
    graphs.warming_up = True
    graphs._full_layout_ids = {}
    graphs._full_layout_schemas = set()
    graphs._capture_metadata = stager
    key = graphs._entry_key(
        CUDAGraphMode.FULL, ("core", 0), 2, (hidden,), None, captured_meta, None, 1
    )
    assert key is not None
    graphs.warming_up = False

    live_causal_tensor = {"l0": _ScalarOrTensorMeta(seq, causal=ctensor(2), decode=_NestedScalar())}
    live_nested_flag_tensor = {
        "l0": _ScalarOrTensorMeta(seq, decode=_NestedScalar(nested_flag=ctensor(2)))
    }
    for bad in (live_causal_tensor, live_nested_flag_tensor):
        assert (
            graphs._entry_key(CUDAGraphMode.FULL, ("core", 0), 2, (hidden,), None, bad, None, 1)
            is None
        )
        assert stager.stage(bad) is None

    live_bad_scalar_tensor = {
        "l0": _ScalarOrTensorMeta(seq, num_reqs=torch.tensor([2, 2]), decode=_NestedScalar())
    }
    assert stager.stage(live_bad_scalar_tensor) is None
    assert stager.staged is None

    # 2. Opaque FlashInfer sub-metadata: missing -> present block_tables and subtype swap
    #    must fail both lookup and staging.
    opaque_empty = {"l0": _ScalarOrTensorMeta(seq, decode=SimpleNamespace())}
    stager_empty = loop_graph._FullGraphMetadata(opaque_empty, {seq.untyped_storage().data_ptr()})
    live_with_bt = {"l0": _ScalarOrTensorMeta(seq, decode=SimpleNamespace(block_tables=ctensor(2)))}
    assert stager_empty.schema.signature(live_with_bt) is None
    assert stager_empty.stage(live_with_bt) is None

    bt = ctensor(2, 4, fill=3)
    opaque_a = {"l0": _ScalarOrTensorMeta(seq, decode=_OpaqueA(block_tables=bt))}
    stager_a = loop_graph._FullGraphMetadata(
        opaque_a, {seq.untyped_storage().data_ptr(), bt.untyped_storage().data_ptr()}
    )
    opaque_b = {"l0": _ScalarOrTensorMeta(seq, decode=_OpaqueB(block_tables=bt))}
    assert stager_a.schema.signature(opaque_b) is None
    assert stager_a.stage(opaque_b) is None

    # 3. Alias topology must be part of the signature, and distinct captured objects
    #    cannot collapse into one live object during direct staging.
    x = _ScalarOrTensorMeta(ctensor(2, fill=1))
    y = _ScalarOrTensorMeta(ctensor(2, fill=2))
    sig_ax = loop_graph._discover_metadata_schema({"a": x, "b": y, "c": x}).signature(
        {"a": x, "b": y, "c": x}
    )
    sig_by = loop_graph._discover_metadata_schema({"a": x, "b": y, "c": y}).signature(
        {"a": x, "b": y, "c": y}
    )
    assert sig_ax != sig_by

    distinct_stager = loop_graph._FullGraphMetadata({"a": x, "b": y})
    z = _ScalarOrTensorMeta(ctensor(2, fill=9))
    assert distinct_stager.stage({"a": z, "b": z}) is None

    # 4. Default LoopGraphCapture.full_metadata rejects non-dataclass roots and
    #    non-tensor opaque block_tables; warmup run() never registers entries[None].
    default_capture = loop_graph.LoopGraphCapture()
    assert default_capture.full_metadata({"l0": SimpleNamespace(seq_lens=seq)}, set()) is None
    assert (
        default_capture.full_metadata(
            {"l0": _ScalarOrTensorMeta(seq, decode=SimpleNamespace(block_tables=[]))},
            set(),
        )
        is None
    )

    from vllm_rlt.worker.loop_execution import LoopExecution

    mgr = object.__new__(loop_graph.LoopCudaGraphManager)
    mgr.config = None
    mgr.mode = CUDAGraphMode.FULL_DECODE_ONLY
    mgr.sizes = frozenset({2})
    mgr.entries = {}
    mgr._full_layout_ids = {}
    mgr._full_layout_schemas = set()
    mgr.warming_up = True
    mgr.warmed_up = False
    mgr._capture_metadata = stager
    mgr._capture_inputs = None
    mgr._capture_stacks = {}
    span = LoopSpan("r0", 0, 2, 0)
    step = LoopExecution(LoopOp.CORE, (span,), {}, {}, mgr)
    step.ordered_spans = (span,)
    orig_ctx = loop_graph.get_forward_context
    loop_graph.get_forward_context = lambda: SimpleNamespace(
        attn_metadata=live_causal_tensor, is_padding=None
    )
    try:
        out, used = mgr.run(
            ("core", 0),
            step,
            lambda h: h,
            hidden,
            mode=CUDAGraphMode.FULL,
            stack_input_blocks=0,
            stack_output_blocks=0,
            positions_index=0,
        )
    finally:
        loop_graph.get_forward_context = orig_ctx
    assert not used and out is hidden and not mgr.entries


@pytest.fixture
def tp_decode_runner():
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

    runner = _make_runner()
    runner.parallel_config = SimpleNamespace(tensor_parallel_size=2, data_parallel_size=1)
    runner.vllm_config = SimpleNamespace(parallel_config=runner.parallel_config)
    runner._loop_input_builder.tp_graph_padding = True
    graphs = runner._loop_cudagraph_manager = object.__new__(LoopCudaGraphManager)
    graphs.mode = CUDAGraphMode.FULL_AND_PIECEWISE
    graphs.full_decode_sizes = (1, 2, 4)
    graphs.piecewise_sizes = (8, 16)
    return runner


@pytest.mark.parametrize("op", [LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CODA])
@pytest.mark.parametrize(
    "count,full,piece,expected",
    [
        (5, (1, 2, 4), (8, 16), 8),
        (9, (1, 2, 4, 8), (8, 16), 16),
        (12, (1, 2, 4, 8), (16, 32), 16),
        (16, (1, 2, 4, 8), (16, 32), 16),
        (5, (), (8, 16), 8),
        (12, (1, 2, 4, 8), (8,), None),
        (5, (1, 2, 4), (), None),
    ],
)
def test_decode_full_miss_uses_only_common_piecewise_buckets(
    tp_decode_runner, op, count, full, piece, expected
):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.loop_execution import LoopExecution

    runner = tp_decode_runner
    builder = runner._loop_input_builder
    graphs = runner._loop_cudagraph_manager
    graphs.full_decode_sizes, graphs.piecewise_sizes = full, piece
    spans = tuple(LoopSpan(str(i), 8, 1, 0) for i in range(count))
    step = LoopExecution(op, spans, {}, {}, graphs)
    state = SimpleNamespace(num_tokens=count, has_prefill=False)
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, count, count)
    actual = builder._pad_graph_inputs(runner, step, state, desc)
    assert step.is_uniform_decode
    if expected is None:
        assert actual is desc and graphs.mode_for(step) is CUDAGraphMode.NONE
        return
    assert graphs.mode_for(step) is actual.cg_mode is CUDAGraphMode.PIECEWISE
    assert actual.num_tokens == expected
    assert actual.num_reqs is actual.uniform_token_count is actual.max_query_len is None
    assert step.num_tokens_after_padding == (expected if expected > count else None)
    rows = tuple((s.request_id, i, 8, 1, False) for i, s in enumerate(spans))
    builder._check_graph_rows(runner, step, state, rows, transfer=False)
    with pytest.raises(SystemExit, match="incompatible local rows"):
        builder._check_graph_rows(runner, step, state, rows[:-1], transfer=False)


@pytest.mark.parametrize("case", ["tp1", "uncoordinated", "packed", "transfer", "full_only"])
def test_full_miss_keeps_existing_dispatch_outside_ordinary_tp(tp_decode_runner, case):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.loop_execution import LoopExecution

    runner = tp_decode_runner
    builder = runner._loop_input_builder
    graphs = runner._loop_cudagraph_manager
    if case == "tp1":
        runner.parallel_config.tensor_parallel_size = 1
    elif case == "uncoordinated":
        builder.tp_graph_padding = False
    elif case == "full_only":
        graphs.mode = CUDAGraphMode.FULL_DECODE_ONLY
    spans = tuple(LoopSpan(str(i), 8, 1, 0) for i in range(5))
    step = LoopExecution(LoopOp.CORE, spans, {}, {}, graphs)
    step.packed_core = case == "packed"
    state = SimpleNamespace(num_tokens=5, has_prefill=False)
    rows = tuple((s.request_id, i, 8, 1, False) for i, s in enumerate(spans))
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, 5, 5)
    actual = builder._pad_graph_inputs(runner, step, state, desc, rows, transfer=case == "transfer")
    assert actual is desc and step.num_tokens_after_padding is None
    expected = None if case == "tp1" else CUDAGraphMode.NONE
    assert step.cudagraph_mode_override is expected


@pytest.mark.parametrize("count", [1, 2, 4])
def test_capacity_plan_keeps_only_live_views_and_fixed_row_maps(count, monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config import CUDAGraphMode
    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadata
    from vllm.models.inkling2.nvidia.attention import Inkling2AttentionMetadata
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.models.inkling2 import capacity_prefill
    from vllm_rlt.models.inkling2.capacity_prefill import InklingPrefillPlan

    calls = []
    monkeypatch.setattr(capacity_prefill, "sconv_seq_metadata", lambda *args: calls.append(args))
    tokens = 256
    capacity = BatchExecutionDescriptor(CUDAGraphMode.FULL, tokens, count, max_query_len=tokens)
    q = tokens // count
    seq, query = torch.full((count,), q), torch.arange(0, tokens + 1, q)
    tables = (
        torch.zeros((count, 4), dtype=torch.int32),
        torch.zeros((count, 4), dtype=torch.int32),
    )
    slots = torch.zeros((2, tokens), dtype=torch.int64)
    scratch = torch.zeros(tokens, dtype=torch.int32)
    conv = InklingSconvMetadata(tables[1], slots[1], scratch, scratch)
    att = Inkling2AttentionMetadata(
        num_actual_tokens=tokens,
        max_query_len=tokens,
        query_start_loc=query,
        max_seq_len=q,
        seq_lens=seq,
        block_table=tables[0],
        slot_mapping=slots[0],
        query_lens_cpu=seq.numpy(),
        seq_lens_cpu=seq.numpy(),
    )
    meta = {"att": att, "conv": conv, "other": conv}
    groups = object()
    config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(layer_names=n) for n in [["att"], ["conv", "other"]]]
    )
    runner = SimpleNamespace(
        block_tables=SimpleNamespace(input_block_tables=tables, slot_mappings=slots),
        attn_groups=groups,
        kv_cache_config=config,
        input_buffers=SimpleNamespace(query_start_loc=query, seq_lens=seq),
    )
    batch = SimpleNamespace(
        num_reqs=count,
        num_reqs_after_padding=count,
        num_tokens=tokens,
        num_tokens_after_padding=tokens,
        max_query_len=tokens,
        num_scheduled_tokens=[q] * count,
        query_start_loc_np=query.tolist(),
        seq_lens_cpu_upper_bound=seq.clone(),
        is_prefilling_np=[True] * count,
        query_start_loc=query,
        seq_lens=seq,
    )
    plan = InklingPrefillPlan(runner, capacity, meta)
    bind = plan.bind
    tables[0][0, 0] = 5
    slots.fill_(7)
    scratch.fill_(3)
    live = bind(batch, tables, slots, groups, config)
    assert live["att"].max_query_len == tokens
    assert live["att"] is att
    assert len(calls) == 1 and calls[0][0] is plan.query and calls[0][-1] == tokens
    assert calls[0][3] is live["conv"].seq_idx and calls[0][4] is live["conv"].query_start
    assert live["att"].block_table[0, 0] == 5 and live["conv"].slot_mapping[0] == 7
    assert conv.seq_idx is scratch and conv.query_start is scratch
    assert live["conv"] is not conv
    assert not live["conv"].seq_idx.any() and not live["conv"].query_start.any()
    assert live["other"] is live["conv"]
    for t, s in [(tables, slots.clone()), (tables[::-1], slots), (tables[:1], slots)]:
        with pytest.raises(SystemExit):
            bind(batch, t, s, groups, config)
    for field, value in (
        ("max_query_len", 7),
        ("num_tokens", tokens + 1),
        ("num_reqs", count + 1),
        ("num_reqs_after_padding", count + 1),
        ("num_tokens_after_padding", tokens + 1),
        ("query_start_loc", query.clone()),
        ("seq_lens", seq.clone()),
    ):
        with pytest.raises(SystemExit):
            bind(SimpleNamespace(**{**vars(batch), field: value}), tables, slots, groups, config)
    with pytest.raises(SystemExit):
        bind(batch, tables, slots, groups, object())
    with pytest.raises(ValueError, match="short-convolution"):
        InklingPrefillPlan(runner, capacity, dict.fromkeys(meta, att))
    with pytest.raises(ValueError, match="row map"):
        InklingPrefillPlan(runner, capacity, {**meta, "conv": replace(conv, seq_idx=scratch[:-1])})
    with pytest.raises(ValueError, match="mapping"):
        InklingPrefillPlan(runner, capacity, {"att": conv, "conv": att, "other": conv})
    with pytest.raises(SystemExit, match="Incompatible Inkling"):
        InklingPrefillPlan(
            runner, capacity, {**meta, "att": replace(att, max_query_len=tokens - 1)}
        )
    att.num_decode_reqs = 1
    with pytest.raises(SystemExit):
        InklingPrefillPlan(runner, capacity, meta)
