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
    graphs.warmed_up = False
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


def test_native_flashinfer_decode_stays_eager_for_full_graphs(monkeypatch):
    pytest.importorskip("vllm")
    from dataclasses import dataclass

    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.worker import cuda_graph
    from vllm_rlt.worker.loop_execution import LoopExecution

    @dataclass
    class _FakeFIMetadata:
        slot_mapping: torch.Tensor
        decode: object = None
        prefill: object = None

    eager = {"attn": _FakeFIMetadata(torch.zeros(2), decode=SimpleNamespace(wrapper=object()))}
    eager_prefill = {
        "attn": _FakeFIMetadata(torch.zeros(2), prefill=SimpleNamespace(wrapper=object()))
    }
    trtllm = {"attn": _FakeFIMetadata(torch.zeros(2), decode=SimpleNamespace(kernel="trtllm"))}
    assert not cuda_graph._supports_full_graph_metadata(eager)
    assert not cuda_graph._supports_full_graph_metadata(eager_prefill)
    assert cuda_graph._supports_full_graph_metadata(trtllm)
    assert cuda_graph._FullGraphMetadata(trtllm).stage(eager) is None

    monkeypatch.setattr(torch.cuda, "Stream", object)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=[2, 4],
            prefill_cudagraph_capture_token_sizes=[],
            max_cudagraph_capture_size=4,
            max_decode_cudagraph_capture_tokens=4,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=4),
        model_config=SimpleNamespace(max_model_len=64),
    )
    graphs = cuda_graph.LoopCudaGraphManager(config, CUDAGraphMode.FULL_AND_PIECEWISE)
    calls = []
    monkeypatch.setattr(
        cuda_graph,
        "prepare_inputs_to_capture",
        lambda *args, **kwargs: (
            calls.append(args[1]),
            SimpleNamespace(attn_metadata=eager, slot_mappings={"attn": torch.zeros(2)}),
        )[1],
    )
    runner = SimpleNamespace(
        model_state=SimpleNamespace(
            create_loop_graph_capture=lambda *args, **kwargs: cuda_graph.LoopGraphCapture()
        ),
        get_model=lambda: None,
        input_buffers=SimpleNamespace(
            input_ids=torch.zeros(4, dtype=torch.long),
            positions=torch.zeros(4, dtype=torch.long),
            is_padding=torch.zeros(4, dtype=torch.bool),
            query_start_loc=torch.zeros(5, dtype=torch.int32),
            seq_lens=torch.zeros(4, dtype=torch.int32),
        ),
        block_tables=SimpleNamespace(slot_mappings=torch.zeros(4), input_block_tables=()),
        attn_groups=(),
        kv_cache_config=None,
        pcp_manager=None,
        dcp_size=1,
        ubatch_runner=None,
        vllm_config=config,
    )
    graphs.warmup(runner, LoopLayout(4, False, False, True, early_exit=True))
    assert calls == [4] and graphs.full_decode_sizes == () and graphs._capture_inputs is None
    step = LoopExecution(LoopOp.CORE, (LoopSpan("a", 4, 1, 0),), {}, {}, graphs)
    step.ordered_spans = step.spans
    assert graphs.mode_for(step) is CUDAGraphMode.NONE


def test_fa3_full_graph_builder_scopes_fixed_splits_to_full_decode(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.backends import flash_attn

    from vllm_rlt.worker import cuda_graph
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    builder = object.__new__(flash_attn.FlashAttentionMetadataBuilder)
    builder.__dict__.update(
        device=torch.device("cpu"),
        model_config=SimpleNamespace(max_model_len=4096),
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=1),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        attention_config=SimpleNamespace(flash_attn_max_num_splits_for_cuda_graph=32),
        num_heads_q=16,
        num_heads_kv=4,
        kv_cache_dtype=torch.bfloat16,
        headdim=128,
        block_size=16,
        aot_schedule=True,
        aot_sliding_window=(-1, -1),
        dcp_world_size=1,
        dcp_rank=0,
        cp_kv_cache_interleave_size=1,
        use_full_cuda_graph=False,
        max_cudagraph_size=None,
        max_num_splits=0,
        rswa_window=None,
        mm_prefix_query_ranges_np=None,
    )

    def fake_schedule(**kw):
        splits = kw["num_splits"] or (1 if kw["max_seqlen_k"] < 512 else 4)
        size = 1 if splits == 1 else 1 + ((kw["batch_size"] + 3) // 4) * 16
        return torch.full((size,), splits, dtype=torch.int32)

    monkeypatch.setattr(flash_attn, "get_scheduler_metadata", fake_schedule, raising=False)
    monkeypatch.setattr(
        cuda_graph,
        "_metadata_fields",
        lambda v: (
            (n, getattr(v, n))
            for n in (
                "query_start_loc",
                "seq_lens",
                "block_table",
                "slot_mapping",
                "scheduler_metadata",
            )
            if isinstance(getattr(v, n), torch.Tensor)
        ),
    )

    q_loc_buf, seq_lens_buf = torch.zeros(5, dtype=torch.int32), torch.zeros(4, dtype=torch.int32)
    bt_buf, slot_buf = torch.zeros((4, 256), dtype=torch.int32), torch.zeros(10, dtype=torch.int64)

    def common(num_reqs: int, num_actual: int, seq_len: int, *, max_q: int = 1):
        q_loc = q_loc_buf[: num_reqs + 1]
        q_loc.copy_(torch.tensor([i * max_q for i in range(num_reqs + 1)]))
        seq_lens = seq_lens_buf[:num_reqs].fill_(seq_len)
        return CommonAttentionMetadata(
            query_start_loc=q_loc,
            query_start_loc_cpu=q_loc,
            seq_lens=seq_lens,
            num_reqs=num_reqs,
            num_actual_tokens=num_actual,
            max_query_len=max_q,
            max_seq_len=seq_len,
            block_table_tensor=bt_buf[:num_reqs],
            slot_mapping=slot_buf[:num_actual],
        )

    assert (
        builder.build(0, common(4, 4, 4096)).scheduler_metadata.shape
        != builder.build(0, common(4, 4, 32)).scheduler_metadata.shape
    )

    runner = SimpleNamespace(
        input_buffers=SimpleNamespace(query_start_loc=q_loc_buf, seq_lens=seq_lens_buf),
        block_tables=SimpleNamespace(slot_mappings=slot_buf, input_block_tables=(bt_buf,)),
        attn_groups=[[SimpleNamespace(metadata_builders=[builder])]],
    )
    monkeypatch.setattr(torch.cuda, "Stream", object)
    config = SimpleNamespace(
        additional_config={"rlt_self_speculation": True, "rlt_speculative_tokens": 4},
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=[1, 2, 4],
            prefill_cudagraph_capture_token_sizes=[],
            max_cudagraph_capture_size=10,
            max_decode_cudagraph_capture_tokens=10,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=10),
        model_config=SimpleNamespace(max_model_len=4096),
    )
    cuda_graph._configure_full_graph_builders(runner, config, max_tokens=10)
    graphs = cuda_graph.LoopCudaGraphManager(config, CUDAGraphMode.FULL_AND_PIECEWISE)
    graphs.full_decode_sizes = graphs.decode_sizes
    graphs.full_verify_sizes = graphs.verify_sizes
    graphs.warmed_up = True

    def build_step(meta_common, *, capturing=False, decode=True, padded=None):
        if capturing:
            tok = cuda_graph._capturing_full_graph.set(True)
            try:
                return builder.build(0, meta_common)
            finally:
                cuda_graph._capturing_full_graph.reset(tok)
        st = LoopExecution(
            LoopOp.CORE,
            (LoopSpan("r0", 31, meta_common.max_query_len, 0, prefill=not decode),),
            {},
            {},
            graphs,
        )
        st.is_uniform_decode, st.num_tokens_after_padding = decode, padded
        ctx = loop_execution.set(st)
        try:
            return builder.build(0, meta_common)
        finally:
            loop_execution.reset(ctx)

    warm = {"attn": build_step(common(4, 4, 4096), capturing=True)}
    storage = cuda_graph._persistent_metadata_storage(runner, cuda_graph.LoopGraphCapture())
    full_meta = cuda_graph._FullGraphMetadata(warm, storage)
    exact = {"attn": build_step(common(4, 4, 32), decode=True)}
    padded = build_step(common(4, 3, 32), decode=True, padded=4)
    verify_exact = build_step(common(1, 5, 32, max_q=5), decode=True)
    verify_padded = build_step(common(2, 5, 32, max_q=5), decode=True, padded=10)
    verify_miss = build_step(common(1, 6, 32, max_q=6), decode=True)
    prefill = build_step(common(1, 4, 4, max_q=4), decode=False)

    assert (
        warm["attn"].max_num_splits
        == exact["attn"].max_num_splits
        == padded.max_num_splits
        == verify_exact.max_num_splits
        == verify_padded.max_num_splits
        == 32
    )
    assert exact["attn"].scheduler_metadata.shape == warm["attn"].scheduler_metadata.shape
    assert padded.scheduler_metadata.shape == warm["attn"].scheduler_metadata.shape
    assert full_meta.stage(exact) is full_meta.metadata
    assert verify_miss.max_num_splits == 0
    assert (
        prefill.max_num_splits == 0
        and not builder.use_full_cuda_graph
        and builder.max_num_splits == 0
    )


def test_full_verify_graph_does_not_replay_for_equal_token_decode(monkeypatch):
    pytest.importorskip("vllm")
    from dataclasses import dataclass

    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker import cuda_graph
    from vllm_rlt.worker.loop_execution import LoopExecution

    @dataclass
    class _NestedMeta:
        slot_mapping: torch.Tensor
        nested: object

    graphs = cuda_graph.LoopCudaGraphManager.__new__(cuda_graph.LoopCudaGraphManager)
    graphs.mode = CUDAGraphMode.FULL_AND_PIECEWISE
    graphs.warming_up = False
    graphs.warmed_up = True
    graphs.verify_query_len = 5
    graphs.full_decode_sizes = (1, 2, 4, 8)
    graphs.full_verify_sizes = (1, 2)
    graphs.sizes = frozenset({1, 2, 4, 5, 8, 10})
    graphs._full_layout_ids = {}
    graphs.entries = {}

    hidden = torch.zeros((10, 4))
    positions = torch.arange(10, dtype=torch.long)
    metadata = {"attn": _NestedMeta(torch.arange(10), SimpleNamespace(kind="trtllm"))}
    graphs._full_layout_ids[cuda_graph._metadata_layout(metadata)] = 0

    verify_key = graphs._entry_key(
        CUDAGraphMode.FULL, ("core", 1), 10, (hidden, positions), None, metadata, None, query_len=5
    )
    decode_key = graphs._entry_key(
        CUDAGraphMode.FULL, ("core", 1), 10, (hidden, positions), None, metadata, None, query_len=1
    )
    assert verify_key != decode_key

    replayed = []
    graphs.entries[verify_key] = SimpleNamespace(
        matches_borrowed_inputs=lambda *args: True,
        metadata=SimpleNamespace(stage=lambda m: (replayed.append(True), m)[1]),
    )
    monkeypatch.setattr(
        cuda_graph,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=metadata, is_padding=None),
    )

    decode_spans = tuple(LoopSpan(f"r{i}", 4, 1, 1) for i in range(10))
    decode_step = LoopExecution(LoopOp.CORE, decode_spans, {}, {}, graphs)
    decode_step.ordered_spans = decode_spans
    decode_step.is_uniform_decode = True

    eager_calls = []
    out, used_graph = graphs.run(
        ("core", 1),
        decode_step,
        lambda h, p: (eager_calls.append(h.shape[0]), h)[1],
        hidden,
        positions,
        mode=CUDAGraphMode.FULL,
        stack_input_blocks=(),
        stack_output_blocks=(),
        positions_index=1,
    )
    assert not used_graph and eager_calls == [10] and not replayed and out is hidden


def test_full_graph_metadata_rejects_ephemeral_and_resized_nested_block_tables():
    pytest.importorskip("vllm")
    from dataclasses import dataclass

    from vllm_rlt.worker import cuda_graph

    @dataclass
    class _TRTLLMMeta:
        slot_mapping: torch.Tensor
        prefill: object

    persistent_bt = torch.zeros((4, 16), dtype=torch.int32)
    storage = {persistent_bt.untyped_storage().data_ptr()}

    persistent_warm = {
        "attn": _TRTLLMMeta(torch.zeros(10), SimpleNamespace(block_tables=persistent_bt[:2]))
    }
    persistent_live = {
        "attn": _TRTLLMMeta(torch.zeros(10), SimpleNamespace(block_tables=persistent_bt[:2]))
    }
    assert cuda_graph._supports_full_graph_metadata(persistent_warm, storage)
    staged_persistent = cuda_graph._FullGraphMetadata(persistent_warm, storage)
    assert staged_persistent.stage(persistent_live) is staged_persistent.metadata

    # FP8 TRTLLM prefill dequant allocates a context-dependent contiguous block_tables tensor.
    ephemeral_capture = {
        "attn": _TRTLLMMeta(
            torch.zeros(10), SimpleNamespace(block_tables=torch.zeros((2, 1), dtype=torch.int32))
        )
    }
    ephemeral_longer = {
        "attn": _TRTLLMMeta(
            torch.zeros(10), SimpleNamespace(block_tables=torch.zeros((2, 3), dtype=torch.int32))
        )
    }
    assert not cuda_graph._supports_full_graph_metadata(ephemeral_capture, storage)
    # Even without persistent storage filtering, staging rejects resized nested block tables.
    staged_ephemeral = cuda_graph._FullGraphMetadata(ephemeral_capture)
    assert staged_ephemeral.stage(ephemeral_longer) is None
