"""Offline checks for the bounded FULL prefill dispatch and rebinding contract."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.plugin._runner_helpers import _make_runner
from vllm_rlt.config import LoopRuntimeConfig, PrefillCapacity
from vllm_rlt.core.loop_types import LoopOp, LoopSpan


def test_capacities_select_auto_and_preserve_existing_launch_files():
    parse = LoopRuntimeConfig.from_additional_config
    assert parse({}) == parse({"rlt_prefill_backend": "piecewise"})
    assert not parse({}).prefill_capacities
    sizes = {"rlt_prefill_capacities": [[128, 2], [64, 1]]}
    assert parse(sizes).prefill_capacities == (PrefillCapacity(64, 1), PrefillCapacity(128, 2))
    assert parse(sizes) == parse({"rlt_prefill_backend": "auto", **sizes})


@pytest.mark.parametrize(
    "conf",
    [
        {"rlt_prefill_backend": "auto"},
        {"rlt_prefill_backend": "piecewise", "rlt_prefill_capacities": [[128, 2]]},
        {"rlt_prefill_backend": "full"},
        {"rlt_prefill_capacities": []},
        {"rlt_prefill_capacities": [[128, 0]]},
        {"rlt_prefill_backend": "auto", "rlt_prefill_capacities": [[128, 2], [128, 1]]},
        {"rlt_prefill_backend": "auto", "rlt_prefill_capacities": [[2, 3]]},
        {"rlt_prefill_backend": "auto", "rlt_prefill_capacities": [[128, True]]},
        {
            "rlt_prefill_backend": "auto",
            "rlt_prefill_capacities": [[128, 2]],
            "rlt_captured_prefill_capacities": [[1, 128]],
        },
    ],
)
def test_bad_capacity_config(conf):
    with pytest.raises(ValueError):
        LoopRuntimeConfig.from_additional_config(conf)


@pytest.mark.parametrize(
    "lengths,start,mode,width,slots",
    [
        ([127], 0, "FULL", 128, 2),
        ([63, 65], 0, "FULL", 128, 2),
        ([32, 96], 0, "FULL", 128, 2),
        ([31, 32, 40, 188], 0, "PIECEWISE", 320, None),
        ([150, 80, 90, 101], 0, "FULL", 512, 4),
        ([129], 0, "PIECEWISE", 192, None),
        ([127], 1, "PIECEWISE", 128, None),
        ([1, 126], 0, "PIECEWISE", 128, None),
        ([1, 1, 1], 0, "FULL", 4, 4),
    ],
)
def test_capacity_dispatch(lengths, start, mode, width, slots):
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
    from vllm_rlt.models.inkling2.capacity_prefill import InklingCapacityPrefill

    graphs.prefill_provider = InklingCapacityPrefill()
    graphs.piecewise_sizes = (64, 128, 192, 256, 320, 512)
    graphs.full_decode_sizes = (1, 2, 4)
    graphs.captured_prefill_capacities = (
        PrefillCapacity(64, 1),
        PrefillCapacity(128, 2),
        PrefillCapacity(256, 2),
        PrefillCapacity(512, 4),
    )
    spans = tuple(LoopSpan(str(i), start, n, 0, prefill=n > 1) for i, n in enumerate(lengths))
    step = LoopExecution(LoopOp.PRELUDE, spans, {}, {})
    state = SimpleNamespace(num_tokens=sum(lengths), has_prefill=max(lengths) > 1)
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, sum(lengths), None)
    rows = tuple((s.request_id, i, start, s.token_count, s.prefill) for i, s in enumerate(spans))
    actual = builder._pad_graph_inputs(runner, step, state, desc, rows)
    assert step.cudagraph_mode_override.name == mode
    assert actual.num_tokens == width and actual.num_reqs == slots
    if mode == "FULL" and state.has_prefill:
        assert actual.max_query_len == width and actual.uniform_token_count is None
        assert step.prefill_capacity == PrefillCapacity(width, slots)


def test_capacity_reuse_and_guards():
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling2.capacity_prefill import InklingPrefillPlan

    p = object.__new__(InklingPrefillPlan)
    p.capacity = PrefillCapacity(128, 2)
    batch = SimpleNamespace(
        num_reqs=1,
        num_reqs_after_padding=2,
        num_tokens=127,
        num_tokens_after_padding=128,
        max_query_len=128,
        num_scheduled_tokens=[127],
        query_start_loc_np=[0, 127, 127],
        seq_lens_cpu_upper_bound=torch.tensor([127, 0]),
        is_prefilling_np=[True],
    )
    assert p.valid_geometry(batch)
    for name, bad in (
        ("max_query_len", None),
        ("max_query_len", 127),
        ("num_reqs_after_padding", 1),
        ("num_tokens_after_padding", 127),
        ("query_start_loc_np", [0, 127, 128]),
        ("seq_lens_cpu_upper_bound", torch.tensor([127, 1])),
        ("num_scheduled_tokens", [126]),
        ("is_prefilling_np", [False]),
    ):
        assert not p.valid_geometry(SimpleNamespace(**{**vars(batch), name: bad}))
    batch.num_reqs = 2
    batch.num_scheduled_tokens = [58, 69]
    batch.seq_lens_cpu_upper_bound = torch.tensor([58, 69])
    batch.query_start_loc_np = [0, 58, 127]
    batch.is_prefilling_np = [True, True]
    assert p.valid_geometry(batch)
    batch.query_start_loc_np = [0, 57, 127]
    assert not p.valid_geometry(batch)


def test_capacity_capture_restores_attention_after_error():
    pytest.importorskip("vllm")
    from vllm.models.inkling2.nvidia.attention import Inkling2Attention

    from vllm_rlt.models.inkling2.attention_adapter import attention_error, guard_attention_tail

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
    b.num_heads = 4
    assert attention_error(b)
    with pytest.raises(ValueError, match="Incompatible"), guard_attention_tail(model, query):
        pytest.fail("incompatible capture")
    assert "_fa4_attention" not in vars(a)
    b._fa4_attention = previous = object()
    with pytest.raises(ValueError, match="already overridden"), guard_attention_tail(model, query):
        pytest.fail("must not overwrite a preexisting adapter")
    assert b._fa4_attention is previous
    assert "_fa4_attention" not in vars(a)
    Attention._fa4_attention = lambda self, old_api: None
    assert "signature" in attention_error(a)


def test_guard_tail_uses_static_capacity_and_device_length(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling2 import attention_adapter as cp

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

    from vllm_rlt.models.inkling2 import attention_adapter as cp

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


def _split_config(pieces):
    return SimpleNamespace(
        additional_config={
            "rlt_prefill_capacities": [[64, 1], [128, 2], [192, 2], [256, 2]],
        },
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=[1, 2, 4],
            prefill_cudagraph_capture_token_sizes=pieces,
            max_cudagraph_capture_size=512,
            max_decode_cudagraph_capture_tokens=128,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=512),
        model_config=SimpleNamespace(max_model_len=512),
    )


def test_auto_independent_buckets_and_fallback(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

    monkeypatch.setattr(torch.cuda, "Stream", object)
    pieces = (64, 136, 192, 264, 320)
    manager = LoopCudaGraphManager(_split_config(pieces), CUDAGraphMode.FULL_AND_PIECEWISE)
    assert manager.prefill_sizes == pieces
    assert manager.sizes == {1, 2, 4, 64, 128, 136, 192, 256, 264, 320}
    from vllm_rlt.models.inkling2.capacity_prefill import InklingCapacityPrefill

    manager.prefill_provider = InklingCapacityPrefill()
    manager.captured_prefill_capacities = manager.requested_prefill_capacities
    manager.piecewise_sizes = pieces

    def choose(*lengths, start=0):
        spans = tuple(LoopSpan(str(i), start, n, 0, prefill=n > 1) for i, n in enumerate(lengths))
        return manager.select_prefill(spans, sum(lengths))

    assert choose(128) == PrefillCapacity(128, 2)
    assert choose(128, 128) == PrefillCapacity(256, 2)
    assert choose(128, start=1) is None
    assert choose(128, 1) is None
    assert choose(129) is None and manager.padded_piecewise_size(129) == 136
    assert choose(137) == PrefillCapacity(192, 2)
    assert choose(128, 128, 1) is None and manager.padded_piecewise_size(257) == 264
    manager.captured_prefill_capacities = (
        PrefillCapacity(64, 1),
        PrefillCapacity(192, 2),
        PrefillCapacity(256, 2),
    )
    assert choose(128) is None and manager.padded_piecewise_size(128) == 136
    assert manager.padded_piecewise_size(321) is None


@pytest.mark.parametrize("pieces", [(64, 192, 520), ()])
def test_split_capacity_requires_compatible_fallback(monkeypatch, pieces):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

    monkeypatch.setattr(torch.cuda, "Stream", object)
    with pytest.raises(ValueError, match="Incompatible capacity"):
        LoopCudaGraphManager(_split_config(pieces), CUDAGraphMode.FULL_AND_PIECEWISE)


def test_auto_vote_rejects_different_piecewise_grids(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import parallel_graph as pg
    from vllm_rlt.worker.prefill import PrefillPolicy

    runner = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
        device="cpu",
    )
    monkeypatch.setattr(pg, "_tp_graph_error", lambda _: None)
    monkeypatch.setattr(pg, "get_tp_group", lambda: SimpleNamespace(cpu_group="cpu"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 6))

    def gather(votes, local, group):
        assert local.piecewise_sizes == (64, 136, 264)
        votes[:] = [local, replace(local, piecewise_sizes=(64, 128, 256))]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(ValueError, match="Incompatible TP"):
        provider = SimpleNamespace(policy=PrefillPolicy(), validate=lambda *_: ())
        pg.validate_capacity_prefill(
            runner,
            SimpleNamespace(supports_piecewise=True, capacity_prefill=lambda: provider),
            (PrefillCapacity(128, 2), PrefillCapacity(256, 2)),
            piecewise_sizes=(64, 136, 264),
        )


def test_opt_in_prefill_preserves_default_and_invalidates_profile_plans(monkeypatch):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

    monkeypatch.setattr(torch.cuda, "Stream", object)
    config = _split_config((64, 136, 192, 264))
    mode = CUDAGraphMode.FULL_AND_PIECEWISE
    manager = LoopCudaGraphManager(config, mode)
    assert not manager.captured_prefill_capacities
    manager.prefill_plans[PrefillCapacity(64, 1)] = object()
    manager.prefill_provider = object()
    manager.captured_prefill_capacities = manager.requested_prefill_capacities
    manager.discard_profile_captures()
    assert not manager.prefill_plans
    assert manager.prefill_provider is None and not manager.captured_prefill_capacities
    with pytest.raises(ValueError, match="Incompatible capacity"):
        LoopCudaGraphManager(config, CUDAGraphMode.PIECEWISE)
    config.additional_config["rlt_self_speculation"] = True
    with pytest.raises(ValueError, match="Incompatible capacity"):
        LoopCudaGraphManager(config, mode)
    config.additional_config = {}
    assert not LoopCudaGraphManager(config, mode).requested_prefill_capacities


def test_model_owns_query_restrictions(monkeypatch):
    from vllm_rlt.models.inkling2 import capacity_prefill as inkling

    text = SimpleNamespace(
        model_type="inkling2", loop_config={"is_varloop": True}, num_loop_passes=3
    )
    model = SimpleNamespace(hf_text_config=text, runner_type="generate", dtype=torch.bfloat16)
    runner = SimpleNamespace(
        device="cpu",
        model_config=model,
        model=SimpleNamespace(model=SimpleNamespace(layers=[])),
        vllm_config=SimpleNamespace(
            model_config=model, cache_config=SimpleNamespace(enable_prefix_caching=False)
        ),
        extensible_kv_cache=None,
        pcp_manager=None,
        dcp_size=1,
        ubatch_runner=None,
    )
    monkeypatch.setattr(inkling, "supports_triton_attention", lambda _: True)
    provider = inkling.InklingCapacityPrefill()
    capacities = LoopRuntimeConfig.from_additional_config(
        {"rlt_prefill_capacities": [[128, 3], [132, 4], [256, 2]]}
    ).prefill_capacities
    assert provider.validate(runner, capacities[1:]) == ()
    assert "equal query lengths" in provider.validate(runner, capacities)[0]
    assert "synthetic query" in provider.validate(runner, (PrefillCapacity(128, 4),))[0]
    assert not provider.supports_batch((LoopSpan("a", 0, 32, 0, prefill=True),))
    assert provider.supports_batch((LoopSpan("a", 0, 33, 0, prefill=True),))
    assert not provider.supports_batch((LoopSpan("a", 0, 99, 0, prefill=True, coda_remainder=1),))


def test_prefill_policy_has_no_model_or_tensor_dependency():
    from vllm_rlt.worker.prefill import PrefillPolicy

    small, large = PrefillCapacity(64, 1), PrefillCapacity(128, 3)

    def choose(tokens, requests, piecewise=None, ratio=2):
        return PrefillPolicy(ratio).select(
            (small, large), tokens=tokens, requests=requests, piecewise_size=piecewise
        )

    assert choose(32, 1) == small
    assert choose(31, 1) is None
    assert choose(31, 1, ratio=3) == small
    assert choose(64, 2) == large
    assert choose(100, 3, 128) == large
    assert choose(100, 3, 112) is None
    assert choose(100, 4) is None
    with pytest.raises(ValueError, match="max_padding_ratio"):
        PrefillPolicy(0)
    with pytest.raises(ValueError, match="prefer_smaller_piecewise"):
        PrefillPolicy(prefer_smaller_piecewise=1)


def _native_prefill_runner(config):
    """Use MRv2's real input buffers, Ouro adapter and FlashAttention metadata on CPU."""
    from vllm.v1.attention.backends.flash_attn import (
        FlashAttentionBackend,
        FlashAttentionMetadataBuilder,
    )
    from vllm.v1.worker.gpu.input_batch import InputBuffers
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_rlt.models.ouro import _OuroModelState

    runner = _make_runner()
    runner.device = torch.device("cpu")
    runner.parallel_config = config.parallel_config = SimpleNamespace(
        tensor_parallel_size=2,
        data_parallel_size=1,
        world_size=2,
        distributed_executor_backend="mp",
        enable_expert_parallel=False,
    )
    config.lora_config = config.kv_transfer_config = config.speculative_config = None
    runner.vllm_config = config
    runner.pcp_manager = runner.ubatch_runner = runner.speculator = runner.fast_prefill = None
    runner._decode_pipeline = False
    runner.dcp_size = 1
    runner.model_state = object.__new__(_OuroModelState)
    runner.model_state.model_config = config.model_config
    runner.model_state.mm_prefix_ranges = None
    # Only this test opts in. Production Ouro doesn't advertise TP graph padding.
    runner.model_state.supports_tp_graph_padding = lambda _: True
    runner.input_buffers = InputBuffers(3, 65, runner.device)
    tables = (torch.zeros((3, 4), dtype=torch.int32),)
    slots = torch.zeros((1, 65), dtype=torch.int64)
    runner.block_tables = SimpleNamespace(
        input_block_tables=tables,
        slot_mappings=slots,
        cp_size=1,
        get_dummy_block_tables=lambda n: tables,
        get_dummy_slot_mappings=lambda n: slots,
    )
    runner._base_prepare_attn = lambda _: (tables, slots)
    # Skip CUDA-specific initialization and scheduling, keeping the real builder.
    fa = object.__new__(FlashAttentionMetadataBuilder)
    fa.aot_schedule = fa.use_full_cuda_graph = False
    fa.aot_sliding_window = fa.rswa_window = None
    fa.dcp_world_size = 1
    fa.model_config = config.model_config
    group = AttentionGroup(FlashAttentionBackend, ["att"], object(), 0, metadata_builders=[fa])
    runner.attn_groups = [[group]]
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[group])
    return runner


def test_another_model_can_capture_and_bind_nonuniform_resumed_prefill(monkeypatch):
    """Exercise startup validation, capture, input preparation and native metadata reuse."""
    from contextlib import nullcontext

    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.worker import cuda_graph as cg
    from vllm_rlt.worker import parallel_graph as pg
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution
    from vllm_rlt.worker.prefill import PrefillPolicy

    calls = []
    bucket = PrefillCapacity(65, 3)
    mode = CUDAGraphMode.FULL
    config = _split_config((64, 136))
    config.additional_config = {"rlt_prefill_capacities": [[65, 3]]}
    runner = _native_prefill_runner(config)

    class Plan:
        def __init__(self, metadata):
            self.metadata = metadata

        def persistent_storage(self):
            return set()

        def capture_scope(self, model):
            calls.append("capture")
            return nullcontext()

        def bind(self, batch, tables, slots, groups, cache, *, build):
            assert groups is runner.attn_groups and cache is runner.kv_cache_config
            calls.append("bind")
            return build()

    class Provider:
        policy = PrefillPolicy(max_padding_ratio=3, prefer_smaller_piecewise=False)

        def validate(self, runner, capacities):
            assert capacities == (bucket,)
            calls.append("validate")
            return ()

        def supports_batch(self, spans):
            return True

        def create_plan(self, runner, capacity, metadata):
            assert capacity == bucket
            assert metadata["att"].query_start_loc.tolist() == [0, 21, 43, 65]
            assert metadata["att"].max_query_len == bucket.tokens
            return Plan(metadata)

    class Capture(cg.LoopGraphCapture):
        def capacity_prefill(self):
            return Provider()

    def model(**kwargs):
        step = loop_execution.get()
        assert step.prefill_capacity == bucket
        assert step.cudagraph_mode_override is mode
        assert [s.token_count for s in step.spans] == [21, 22, 22]
        calls.append(step.op)

    def gather(votes, local, group):
        assert local.policy == Provider.policy
        votes[:] = [local, local]

    monkeypatch.setattr(torch.cuda, "Stream", object)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 6))
    monkeypatch.setattr(pg, "get_tp_group", lambda: SimpleNamespace(cpu_group="cpu"))
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    monkeypatch.setattr(cg, "set_forward_context", lambda *_a, **_kw: nullcontext())
    assert cg.LoopGraphCapture().capacity_prefill() is None
    graphs = cg.LoopCudaGraphManager(config, CUDAGraphMode.FULL_AND_PIECEWISE)
    runner.model = model
    runner.get_model = lambda: model
    runner._loop_cudagraph_manager = graphs
    capture = Capture()
    graphs.prefill_provider = pg.validate_capacity_prefill(
        runner, capture, graphs.requested_prefill_capacities, graphs.prefill_sizes
    )
    assert graphs._warm_shape(
        runner, capture, LoopLayout(1, False, False, False), 3, 65, True, (1,), capacity=bucket
    )
    assert calls == ["validate", "capture", LoopOp.CORE]
    graphs.captured_prefill_capacities = graphs.requested_prefill_capacities
    graphs.piecewise_sizes = graphs.prefill_sizes
    # The default policy rejects 65 for 30 tokens and prefers PIECEWISE 64.
    assert graphs.select_prefill((LoopSpan("a", 7, 30, 0, prefill=True),), 30) == bucket
    assert graphs.select_prefill((LoopSpan("a", 7, 21, 0, prefill=True),), 21) is None
    builder = runner._loop_input_builder
    builder.tp_graph_padding = True
    # Resumed, uneven queries with a larger live maximum than any dummy row.
    batch = InputBatch.make_dummy(3, 65, runner.input_buffers)
    batch.num_tokens = 51
    batch.num_scheduled_tokens[:] = [8, 11, 32]
    batch.query_start_loc_np[:] = [0, 8, 19, 51]
    batch.query_start_loc.copy_(torch.from_numpy(batch.query_start_loc_np))
    batch.num_computed_tokens_np[:] = 7
    batch.seq_lens.copy_(torch.from_numpy(batch.num_scheduled_tokens) + 7)
    batch.seq_lens_cpu_upper_bound.copy_(batch.seq_lens)
    batch.is_prefilling_np[:] = True
    batch.has_prefill = True
    runner.req_states = SimpleNamespace(num_computed_tokens_np=batch.num_computed_tokens_np)
    runner._base_prepare_inputs = lambda *_: batch
    state = SimpleNamespace(
        num_tokens=batch.num_tokens,
        has_prefill=True,
        req_ids=batch.req_ids,
        num_scheduled_tokens=batch.num_scheduled_tokens,
        idx_mapping_np=batch.idx_mapping_np,
        is_prefilling_np=batch.is_prefilling_np,
        num_draft_tokens_np=None,
    )
    spans = tuple(
        LoopSpan(key, 7, int(n), 0, prefill=True)
        for key, n in zip(batch.req_ids, batch.num_scheduled_tokens, strict=True)
    )
    step = LoopExecution(LoopOp.PRELUDE, spans[::-1], {}, {}, graphs)
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, batch.num_tokens, None)
    rows, _ = builder._resolve_input_rows(runner, step, state, 0)
    with pytest.raises(SystemExit, match="incompatible local rows"):
        bad = LoopExecution(LoopOp.PRELUDE, spans, {}, {}, graphs)
        builder._pad_graph_inputs(runner, bad, state, desc, (("0", 0, 0, 8, True), *rows[1:]))
    token = loop_execution.set(step)
    try:
        assert batch.max_query_len is None
        assert builder.prepare_inputs(runner, None, state, desc, 0) is batch
        assert step.prefill_capacity == bucket and step.ordered_spans == spans
        tables, slots = builder.prepare_attn(runner, batch)

        def bind():
            return runner.model_state.prepare_attn(
                batch, desc.cg_mode, tables, slots, runner.attn_groups, runner.kv_cache_config
            )

        metadata = bind()
        assert metadata is bind() and metadata is not graphs.prefill_plans[bucket].metadata
        assert calls == ["validate", "capture", LoopOp.CORE, "bind"]
        assert metadata["att"].num_actual_tokens == bucket.tokens
        assert metadata["att"].max_query_len == bucket.tokens
        assert metadata["att"].query_start_loc.tolist() == [0, 8, 19, 51]
        assert metadata["att"].seq_lens.tolist() == [15, 18, 39]
        # Recapturing the same capacity still changes the owning plan.
        step.prepared_batch.graph_cache = object()
        graphs.prefill_plans[bucket] = Plan(graphs.prefill_plans[bucket].metadata)
        assert bind() is not metadata and calls.count("bind") == 2
        assert step.prepared_batch.graph_cache is None
        step.prepared_batch.attn_inputs = (tables, slots.clone())
        with pytest.raises(SystemExit, match="frame"):
            bind()
        step.prepared_batch.attn_inputs = (tables, slots)
        graphs.discard_profile_captures()
        with pytest.raises(SystemExit, match="Missing prefill plan"):
            bind()
    finally:
        loop_execution.reset(token)
