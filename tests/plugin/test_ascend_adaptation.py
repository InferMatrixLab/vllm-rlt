"""CPU tests for Ascend NPU plugin compatibility and unified per-depth Ouro ACLGraph execution."""

import sys
from contextlib import contextmanager, nullcontext
from importlib.util import find_spec
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def _default_npu_platform(monkeypatch):
    if (
        find_spec("torch_npu") is None
        and getattr(torch._C, "_get_privateuse1_backend_name", lambda: "")() == "privateuseone"
    ):
        torch.utils.rename_privateuse1_backend("npu")
    if find_spec("vllm") is None:
        return
    import vllm.platforms

    monkeypatch.setattr(vllm.platforms.current_platform, "device_type", "npu")


def test_patch_ascend_additional_config_strips_and_restores_rlt_keys(monkeypatch):
    from vllm_rlt.compat.ascend_patch import patch_ascend_additional_config

    seen_during_init = []

    def fake_init_ascend_config(vllm_config, refresh=False):
        seen_during_init.append(dict(vllm_config.additional_config))
        if vllm_config.additional_config.get("fail"):
            raise RuntimeError("boom")
        return "ascend_cfg"

    pkg = ModuleType("vllm_ascend")
    cfg_mod = ModuleType("vllm_ascend.ascend_config")
    cfg_mod.init_ascend_config = fake_init_ascend_config
    caller_mod = ModuleType("vllm_ascend.platform")
    caller_mod.init_ascend_config = fake_init_ascend_config

    monkeypatch.setitem(sys.modules, "vllm_ascend", pkg)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ascend_config", cfg_mod)
    monkeypatch.setitem(sys.modules, "vllm_ascend.platform", caller_mod)

    patch_ascend_additional_config()
    # Idempotent re-application must not double-wrap.
    wrapped = cfg_mod.init_ascend_config
    patch_ascend_additional_config()
    assert cfg_mod.init_ascend_config is wrapped
    assert caller_mod.init_ascend_config is wrapped

    vllm_config = SimpleNamespace(
        additional_config={"rlt_trace_steps": True, "enable_aclgraph": False}
    )
    assert caller_mod.init_ascend_config(vllm_config) == "ascend_cfg"
    assert seen_during_init == [{"enable_aclgraph": False}]
    assert vllm_config.additional_config == {
        "rlt_trace_steps": True,
        "enable_aclgraph": False,
    }

    failing_config = SimpleNamespace(additional_config={"rlt_trace_steps": False, "fail": True})
    with pytest.raises(RuntimeError, match="boom"):
        cfg_mod.init_ascend_config(failing_config)
    assert failing_config.additional_config == {"rlt_trace_steps": False, "fail": True}


def test_loop_input_builder_delegates_through_runner_base_hooks():
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.worker.input_batch import LoopInputBuilder
    from vllm_rlt.worker.model_runner import LoopModelRunner

    calls = []

    class FakeBase(GPUModelRunner):
        def gather_batch_req_state(self, scheduler_output, dummy_run):
            calls.append(("gather", dummy_run))
            return "batch_state", 1

        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
            calls.append(("prepare_inputs", num_active_loras))
            return SimpleNamespace(req_ids=["r0"])

        def prepare_attn(self, input_batch):
            calls.append(("prepare_attn", input_batch))
            return (("tables",), "slots")

    class FakeRunner(LoopModelRunner, FakeBase):
        pass

    runner = object.__new__(FakeRunner)
    runner._loop_cudagraph_manager = None
    runner._loop_input_builder = LoopInputBuilder()

    assert runner.gather_batch_req_state("sched", False) == ("batch_state", 1)
    batch = runner.prepare_inputs("sched", "state", "desc", 0)
    assert batch.req_ids == ["r0"]
    assert runner.prepare_attn(batch) == (("tables",), "slots")
    assert calls == [
        ("gather", False),
        ("prepare_inputs", 0),
        ("prepare_attn", batch),
    ]


@pytest.fixture
def ascend_worker_classes(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    import vllm_rlt.worker as package

    worker_pkg = ModuleType("vllm_ascend.worker")
    worker_pkg.worker = ModuleType("vllm_ascend.worker.worker")
    worker_pkg.worker.NPUWorker = object
    v2_mod = ModuleType("vllm_ascend.worker.v2")
    v2_runner_mod = ModuleType("vllm_ascend.worker.v2.model_runner")

    class FakeNPUModelRunner(GPUModelRunner):
        pass

    v2_runner_mod.NPUModelRunner = FakeNPUModelRunner
    monkeypatch.setitem(sys.modules, "vllm_ascend", ModuleType("vllm_ascend"))
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ascend_config", SimpleNamespace(get_ascend_config=lambda: None)
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker", worker_pkg)
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.worker", worker_pkg.worker)
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.v2", v2_mod)
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.v2.model_runner", v2_runner_mod)
    for name in ("npu_model_runner", "npu_worker"):
        path = f"{package.__name__}.{name}"
        monkeypatch.setattr(package, name, None, raising=False)
        monkeypatch.setitem(sys.modules, path, None)
        sys.modules.pop(path)

    from vllm_rlt.worker.npu_model_runner import LoopNPUModelRunner
    from vllm_rlt.worker.npu_worker import LoopNPUWorker

    return LoopNPUWorker, LoopNPUModelRunner, FakeNPUModelRunner


def test_device_hooks_and_shared_worker_runner_creation(monkeypatch, ascend_worker_classes):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.worker import model_runner as mr_mod
    from vllm_rlt.worker.npu_graph import LoopAscendGraphManager

    created = []
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            Event=lambda blocking=False: created.append(("npu_event", blocking)) or "npu_ev",
            empty_cache=lambda: created.append(("npu_empty",)),
            mem_get_info=lambda dev: (1234, 4096),
            Stream=lambda: "npu_stream",
        ),
        raising=False,
    )
    monkeypatch.setattr(
        torch.cuda,
        "Event",
        lambda blocking=False: created.append(("cuda_event", blocking)) or "cuda_ev",
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: created.append(("acc_empty",)))
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda: (5678, 9999))

    cuda_runner = object.__new__(mr_mod.LoopModelRunner)
    assert cuda_runner._make_device_event() == "cuda_ev"
    cuda_runner._empty_device_cache()
    assert cuda_runner._free_device_memory() == 5678

    LoopNPUWorker, LoopNPUModelRunner, FakeNPUModelRunner = ascend_worker_classes
    npu_runner = object.__new__(LoopNPUModelRunner)
    npu_runner._loop_cudagraph_manager = None

    def allocate(runner, config, kv_cache_allocation_context):
        with kv_cache_allocation_context:
            tensor = torch.zeros(2, 128, dtype=torch.int8).view(128, 2)
            assert tensor.is_inference() == runner.model_state.rlt_inference_kv_views
            if tensor.is_inference():
                assert tensor._base is None

    with monkeypatch.context() as mp:
        mp.setattr(mr_mod.LoopModelRunner, "initialize_kv_cache", allocate)
        for enabled in (False, True):
            npu_runner.model_state = SimpleNamespace(rlt_inference_kv_views=enabled)
            npu_runner.initialize_kv_cache(None, kv_cache_allocation_context=nullcontext())
            npu_runner.initialize_kv_cache(None, nullcontext())
            assert not torch.is_inference_mode_enabled()

    npu_runner.device = SimpleNamespace(type="npu")
    npu_runner.update_stream = None
    assert npu_runner._use_early_uva_release(None, None) is False
    assert npu_runner._make_device_event() == "npu_ev"
    npu_runner._empty_device_cache()
    assert npu_runner._free_device_memory() == 1234
    assert created == [
        ("cuda_event", True),
        ("acc_empty",),
        ("npu_event", True),
        ("npu_empty",),
    ]

    from vllm.config import ParallelConfig

    worker = object.__new__(LoopNPUWorker)
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="OuroForCausalLM",
            hf_text_config=SimpleNamespace(model_type="ouro", total_ut_steps=4),
        ),
        is_mm_encoder_only=False,
    )
    worker.parallel_config = ParallelConfig(data_parallel_size=2, pipeline_parallel_size=1)
    with pytest.raises(ValueError, match="data_parallel_size=2"):
        worker._make_model_runner()

    worker.parallel_config = ParallelConfig(data_parallel_size=1, pipeline_parallel_size=2)
    with pytest.raises(ValueError, match="pipeline_parallel_size=2"):
        worker._make_model_runner()

    mro = LoopNPUModelRunner.mro()
    assert (
        mro.index(mr_mod.LoopModelRunner)
        < mro.index(FakeNPUModelRunner)
        < mro.index(GPUModelRunner)
    )

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="ouro")),
        additional_config={},
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=(1, 2),
            cudagraph_capture_sizes=None,
            max_decode_cudagraph_capture_tokens=None,
            max_cudagraph_capture_size=2,
            prefill_cudagraph_capture_token_sizes=(),
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=8),
    )
    assert npu_runner._make_loop_graph_manager(cfg, None) is None
    assert npu_runner._make_loop_graph_manager(cfg, CUDAGraphMode.NONE) is None
    assert npu_runner._make_loop_graph_manager(cfg, CUDAGraphMode.PIECEWISE) is None
    mgr = npu_runner._make_loop_graph_manager(cfg, CUDAGraphMode.FULL_DECODE_ONLY)
    assert isinstance(mgr, LoopAscendGraphManager)
    assert npu_runner.update_stream == "npu_stream"

    from vllm_rlt.models.arloop.npu_graph import ARLoopAscendGraphManager

    cfg.model_config.hf_text_config.model_type = "arloop"
    arloop_mgr = npu_runner._make_loop_graph_manager(cfg, CUDAGraphMode.FULL_DECODE_ONLY)
    assert isinstance(arloop_mgr, ARLoopAscendGraphManager)
    assert arloop_mgr.update_stream is npu_runner.update_stream


@pytest.mark.parametrize("operation", ["load_model", "initialize_kv_cache"])
@pytest.mark.parametrize("fail", [False, True])
def test_glm_graph_config_scope(monkeypatch, ascend_worker_classes, operation, fail):
    from vllm.config import CUDAGraphMode, get_current_vllm_config, set_current_vllm_config

    from tests.plugin.test_glm_loop import _glm54_model_config
    from vllm_rlt.worker import model_runner

    _, runner_cls, _ = ascend_worker_classes
    engine = SimpleNamespace(
        model_config=_glm54_model_config(),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            decode_cudagraph_capture_request_sizes=(1, 2),
            max_decode_cudagraph_capture_tokens=None,
            max_cudagraph_capture_size=2,
            static_forward_context={},
            static_all_moe_layers=[],
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=8),
    )
    worker = SimpleNamespace(
        vllm_config=engine,
        parallel_config=SimpleNamespace(data_parallel_size=1, pipeline_parallel_size=1),
        device="cpu",
    )

    def make_runner(config, device, mode):
        runner = object.__new__(runner_cls)
        runner.vllm_config = config
        runner.compilation_config = config.compilation_config
        runner.update_stream = object()
        runner.model_state = SimpleNamespace()
        runner._loop_cudagraph_manager = runner._make_loop_graph_manager(config, mode)
        return runner

    runner = model_runner.create_loop_model_runner(worker, make_runner)
    model = runner._loop_cudagraph_manager.config
    native = worker.compilation_config
    assert model.compilation_config.cudagraph_mode is CUDAGraphMode.FULL_DECODE_ONLY
    assert engine.compilation_config.cudagraph_mode is CUDAGraphMode.FULL_DECODE_ONLY
    assert native is worker.vllm_config.compilation_config is runner.compilation_config
    assert native.cudagraph_mode is CUDAGraphMode.NONE
    assert native.static_forward_context is model.compilation_config.static_forward_context
    assert native.static_all_moe_layers is model.compilation_config.static_all_moe_layers

    def check_scope(self):
        assert self.vllm_config is get_current_vllm_config() is model
        assert worker.vllm_config.compilation_config is self.compilation_config is native
        if fail:
            raise RuntimeError("init failed")

    monkeypatch.setattr(model_runner.LoopModelRunner, operation, check_scope)
    with set_current_vllm_config(worker.vllm_config):
        with pytest.raises(RuntimeError, match="init failed") if fail else nullcontext():
            getattr(runner, operation)()
        assert runner.vllm_config is get_current_vllm_config() is worker.vllm_config


def test_loop_scheduler_accepts_log_stats_and_sliding_window_compat(scheduler_factory):
    pytest.importorskip("vllm")
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    from vllm.v1.metrics.stats import SchedulerStats

    scheduler = scheduler_factory(sliding_window=8, runtime_overrides={})
    retained = [
        retained
        for manager, retained in scheduler._kv_cache_manager._reusable_groups
        if type(manager) is SlidingWindowManager
    ]
    assert retained == [7]

    from vllm_rlt.core.scheduler import LoopScheduler

    log_scheduler = LoopScheduler(
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(
                max_num_seqs=4,
                max_num_batched_tokens=16,
                async_scheduling=False,
                policy="fcfs",
                long_prefill_token_threshold=0,
                scheduler_reserve_full_isl=True,
            ),
            model_config=SimpleNamespace(
                architecture="OuroForCausalLM",
                hf_text_config=SimpleNamespace(model_type="ouro", total_ut_steps=4),
                max_model_len=64,
                return_sampling_mask=False,
            ),
            cache_config=SimpleNamespace(enable_prefix_caching=False),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                use_ubatching=False,
            ),
            kv_transfer_config=None,
            lora_config=None,
            speculative_config=None,
            additional_config={},
        ),
        kv_cache_config=scheduler._kv_cache_manager.kv_cache_config,
        structured_output_manager=None,
        block_size=4,
        hash_block_size=4,
        log_stats=True,
    )
    assert log_scheduler.collect_stats is True
    kv_mgr = log_scheduler._kv_cache_manager
    assert getattr(kv_mgr, "collect_stats", getattr(kv_mgr, "log_stats", None)) is True
    assert isinstance(log_scheduler.make_stats(), SchedulerStats)


def test_register_platform_compat_returns_none_and_patches_when_present(monkeypatch):
    import importlib.util

    from vllm_rlt.compat import ascend_patch

    called = []
    monkeypatch.setattr(ascend_patch, "patch_ascend_additional_config", lambda: called.append(True))

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert ascend_patch.register_platform_compat() is None
    assert called == []

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert ascend_patch.register_platform_compat() is None
    assert called == [True]


def test_ouro_can_replay_decode_graph_covers_fixed_and_adaptive():
    pytest.importorskip("vllm")
    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.models.ouro.model import LoopOuroForCausalLM
    from vllm_rlt.worker.loop_execution import LoopExecution

    model = object.__new__(LoopOuroForCausalLM)
    s0 = LoopSpan("a", 10, 1, depth=1)
    s1 = LoopSpan("b", 12, 1, depth=1, exit_threshold=0.5, min_loops=1)
    s2 = LoopSpan("c", 14, 1, depth=1, last_core=True, sample=True)
    assert model.rlt_can_replay_decode_graph(LoopExecution(LoopOp.CORE, (s0, s1, s2), {}, {}))

    assert not model.rlt_can_replay_decode_graph(
        LoopExecution(LoopOp.CORE, (LoopSpan("a", 0, 1, depth=0, prefill=True),), {}, {})
    )
    assert not model.rlt_can_replay_decode_graph(
        LoopExecution(LoopOp.CORE, (LoopSpan("a", 0, 2, depth=0),), {}, {})
    )
    assert not model.rlt_can_replay_decode_graph(
        LoopExecution(
            LoopOp.CORE,
            (LoopSpan("a", 10, 1, depth=0), LoopSpan("b", 11, 1, depth=1)),
            {},
            {},
        )
    )
    assert not model.rlt_can_replay_decode_graph(LoopExecution(LoopOp.CODA, (s0,), {}, {}))


def test_unified_input_builder_reuses_prepared_batch_and_pads_full_graph_on_npu():
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.worker.input_batch import LoopInputBuilder
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution
    from vllm_rlt.worker.model_runner import LoopModelRunner

    base_prepare_calls = []
    base_attn_calls = []

    class FakeBase(GPUModelRunner):
        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
            base_prepare_calls.append(batch_desc)
            batch = object.__new__(InputBatch)
            batch.req_ids = list(batch_req_state.req_ids)
            batch.num_tokens = batch_req_state.num_tokens
            batch.input_ids = torch.ones(batch_desc.num_tokens, dtype=torch.long)
            batch.positions = torch.ones(batch_desc.num_tokens, dtype=torch.long)
            return batch

        def prepare_attn(self, input_batch):
            base_attn_calls.append(input_batch)
            return (("tables",), "slots")

    class FakeNPURunner(LoopModelRunner, FakeBase):
        pass

    runner = object.__new__(FakeNPURunner)
    runner.device = SimpleNamespace(type="npu")
    runner._decode_pipeline = False
    runner._early_uva_release = False
    runner._first_op = LoopOp.CORE
    runner.parallel_config = SimpleNamespace(
        tensor_parallel_size=1, world_size=1, data_parallel_size=1
    )
    runner.pcp_manager = None
    runner.dcp_size = 1
    runner.ubatch_runner = None
    runner.speculator = None
    runner.fast_prefill = None
    runner._loop_input_builder = LoopInputBuilder()
    runner.req_states = SimpleNamespace(
        req_id_to_index={"a": 0, "b": 1},
        num_computed_tokens_np=np.array([10, 20], dtype=np.int32),
    )
    runner.model = SimpleNamespace(rlt_core_samples=True, rlt_core_fast_path=True)
    runner._loop_cudagraph_manager = SimpleNamespace(
        mode=CUDAGraphMode.FULL_DECODE_ONLY,
        warmed_up=True,
        get_padded_num_reqs=lambda n, q=1: 4 if q == 1 and n <= 4 else None,
        padded_piecewise_size=lambda n: None,
    )

    batch_req_state = SimpleNamespace(
        req_ids=["a", "b"],
        idx_mapping_np=np.array([0, 1], dtype=np.intp),
        num_scheduled_tokens=np.array([1, 1], dtype=np.int32),
        is_prefilling_np=np.array([False, False], dtype=bool),
        has_prefill=False,
        num_tokens=2,
        num_draft_tokens_np=None,
    )
    eager_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE,
        num_reqs=2,
        num_tokens=2,
        uniform_token_count=1,
        max_query_len=1,
    )

    for depth in (0, 1):
        step = LoopExecution(
            LoopOp.CORE,
            (LoopSpan("a", 10, 1, depth), LoopSpan("b", 20, 1, depth)),
            {},
            {},
            runner._loop_cudagraph_manager,
        )
        token = loop_execution.set(step)
        try:
            batch = runner.prepare_inputs(SimpleNamespace(), batch_req_state, eager_desc, 0)
            assert batch.positions.tolist() == [1, 1, 0, 0]
            attn = runner.prepare_attn(batch)
            assert attn == (("tables",), "slots")
            assert step.cudagraph_mode_override is CUDAGraphMode.FULL
            assert step.num_tokens_after_padding == 4
        finally:
            loop_execution.reset(token)

    assert len(base_prepare_calls) == 1
    assert base_prepare_calls[0].cg_mode is CUDAGraphMode.FULL
    assert base_prepare_calls[0].num_tokens == 4
    assert len(base_attn_calls) == 1


@pytest.mark.parametrize("has_backfill_graphs", [True, False])
def test_ouro_unified_per_depth_aclgraph_and_backfill_fallback(monkeypatch, has_backfill_graphs):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.models.ouro import model as ouro_mod
    from vllm_rlt.models.ouro.model import LoopOuroForCausalLM
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    total_ut_steps = 4
    num_layers = 2
    batch_size = 4

    model = LoopOuroForCausalLM.__new__(LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=total_ut_steps)
    model.packed_decode = SimpleNamespace(try_same_depth_backfill=lambda *args: False)

    layers = [
        SimpleNamespace(
            pass_caches=[
                SimpleNamespace(
                    layer_name=f"layer.{layer_idx}.pass.{d}",
                    num_kv_heads=1,
                    head_size=4,
                    head_size_v=4,
                )
                for d in range(1, total_ut_steps)
            ]
        )
        for layer_idx in range(num_layers)
    ]

    def fail_if_called(*args, **kwargs):
        raise AssertionError("embed/gate must be skipped when ACLGraph supplies them")

    model.model = SimpleNamespace(
        layers=layers,
        embed_input_ids=fail_if_called,
        early_exit_gate=fail_if_called,
    )

    static_k = torch.empty((num_layers, batch_size, 4), dtype=torch.float32)
    static_v = torch.empty((num_layers, batch_size, 4), dtype=torch.float32)
    orig_slots = torch.tensor([10, 20, 30, -1], dtype=torch.long)
    ctx = SimpleNamespace(
        slot_mapping={c.layer_name: orig_slots for layer in layers for c in layer.pass_caches},
        attn_metadata={"k": "meta"},
    )
    monkeypatch.setattr(ouro_mod, "get_forward_context", lambda: ctx)

    replays = []
    backfill_graph_calls = []
    eager_writes = []

    def record_kv(key, value, layer_name):
        eager_writes.append(
            (layer_name, ctx.slot_mapping[layer_name].tolist(), key.clone(), value.clone())
        )

    monkeypatch.setattr(ouro_mod, "unified_kv_cache_update", record_kv)

    hazards = {
        0: [0.9, 0.0, 0.0, 0.0],  # a exits depth 0 -> backfill depths 1, 2, 3
        1: [0.0, 0.0, 0.0, 0.0],  # b, c continue
        2: [0.0, 0.9, 0.0, 0.0],  # b exits depth 2 -> backfill depth 3
        3: [0.0, 0.0, 0.0, 0.0],  # c completes final depth
    }

    class FakeGraphs:
        config = SimpleNamespace(lora_config=None)

        def has_graph(self, depth, bs):
            return bs == batch_size and 0 <= depth < total_ut_steps

        def has_backfill_graphs(self, depth, bs):
            return has_backfill_graphs and bs == batch_size and depth + 1 < total_ut_steps

        def replay_pass(self, depth, bs, hidden, attn_metadata):
            assert bs == batch_size
            assert attn_metadata == {"k": "meta"}
            replays.append((depth, hidden is None, hidden.shape if hidden is not None else None))
            base = float((depth + 1) * 100)
            for layer_idx in range(num_layers):
                for row_idx in range(batch_size):
                    static_k[layer_idx, row_idx].fill_(base + layer_idx * 10 + row_idx)
                    static_v[layer_idx, row_idx].fill_(base + 1000 + layer_idx * 10 + row_idx)
            out = torch.full((batch_size, 4), float(depth + 1), dtype=torch.float32)
            gate = (
                torch.tensor(hazards[depth], dtype=torch.float32)
                if depth + 1 < total_ut_steps
                else None
            )
            return out, static_k, static_v, gate

        def replay_backfill(self, depth, bs, src_slots, active=None):
            backfill_graph_calls.append(
                (depth, bs, src_slots.tolist(), active.tolist() if active is not None else None)
            )

    graphs = FakeGraphs()
    states = {}
    ids = torch.zeros(batch_size, dtype=torch.long)
    pos = torch.zeros(batch_size, dtype=torch.long)

    # Step depth 0: a, b, c active -> a exits at depth 0.
    s0 = LoopExecution(
        LoopOp.CORE,
        (
            LoopSpan("a", 0, 1, 0, exit_threshold=0.5, min_loops=1),
            LoopSpan("b", 0, 1, 0, exit_threshold=0.5, min_loops=1),
            LoopSpan("c", 0, 1, 0, exit_threshold=0.5, min_loops=1),
        ),
        states,
        {},
        graphs,
    )
    s0.ordered_spans = s0.spans
    s0.cudagraph_mode_override = CUDAGraphMode.FULL
    tok = loop_execution.set(s0)
    try:
        model(ids, pos)
    finally:
        loop_execution.reset(tok)
    assert s0.exit_depths == {"a": 0}
    assert {k for k, v in states.items() if v} == {"b", "c"}

    # Step depth 1: b, c continue (non-terminal; no backfill).
    s1 = LoopExecution(
        LoopOp.CORE,
        (
            LoopSpan("b", 0, 1, 1, exit_threshold=0.5, min_loops=1),
            LoopSpan("c", 0, 1, 1, exit_threshold=0.5, min_loops=1),
        ),
        states,
        {},
        graphs,
    )
    s1.ordered_spans = s1.spans
    s1.cudagraph_mode_override = CUDAGraphMode.FULL
    tok = loop_execution.set(s1)
    try:
        model(ids, pos)
    finally:
        loop_execution.reset(tok)
    assert s1.exit_depths == {}

    # Step depth 2: b, c active -> b exits at depth 2.
    # For row 0=b, row 1=c, reuse hazards[2] with a 2-row active check by putting b first.
    hazards[2] = [0.9, 0.0, 0.0, 0.0]
    s2 = LoopExecution(
        LoopOp.CORE,
        (
            LoopSpan("b", 0, 1, 2, exit_threshold=0.5, min_loops=1),
            LoopSpan("c", 0, 1, 2, exit_threshold=0.5, min_loops=1),
        ),
        states,
        {},
        graphs,
    )
    s2.ordered_spans = s2.spans
    s2.cudagraph_mode_override = CUDAGraphMode.FULL
    tok = loop_execution.set(s2)
    try:
        model(ids, pos)
    finally:
        loop_execution.reset(tok)
    assert s2.exit_depths == {"b": 2}
    assert {k for k, v in states.items() if v} == {"c"}

    # Step depth 3: c completes final depth (no gate / no backfill).
    s3 = LoopExecution(
        LoopOp.CORE,
        (LoopSpan("c", 0, 1, 3, last_core=True, sample=True),),
        states,
        {},
        graphs,
    )
    s3.ordered_spans = s3.spans
    s3.cudagraph_mode_override = CUDAGraphMode.FULL
    tok = loop_execution.set(s3)
    try:
        out3 = model(ids, pos)
    finally:
        loop_execution.reset(tok)
    assert out3.shape == (4, 4)
    assert not any(states.values())

    assert replays == [
        (0, True, None),
        (1, False, (4, 4)),
        (2, False, (4, 4)),
        (3, False, (4, 4)),
    ]
    if has_backfill_graphs:
        assert eager_writes == []
        assert backfill_graph_calls == [
            (0, 4, [10, 20, 30, -1], [True, False, False, False]),
            (2, 4, [10, 20, 30, -1], [True, False, False, False]),
        ]
    else:
        assert backfill_graph_calls == []
        # Depth 0 (a exits): 3 target depths * 2 layers = 6 writes; depth 2 (b exits): 2 writes.
        assert len(eager_writes) == 8
        for idx, (layer_name, active_slots, key, value) in enumerate(eager_writes[:6]):
            layer_idx = idx // 3
            target_depth = (idx % 3) + 1
            assert layer_name == f"layer.{layer_idx}.pass.{target_depth}"
            assert active_slots == [10, -1, -1, -1]
            assert key[0, 0, 0].item() == pytest.approx(100.0 + layer_idx * 10)
            assert value[0, 0, 0].item() == pytest.approx(1100.0 + layer_idx * 10)
        for layer_idx, (layer_name, active_slots, key, value) in enumerate(eager_writes[6:]):
            assert layer_name == f"layer.{layer_idx}.pass.3"
            assert active_slots == [10, -1, -1, -1]
            assert key[0, 0, 0].item() == pytest.approx(300.0 + layer_idx * 10)
            assert value[0, 0, 0].item() == pytest.approx(1300.0 + layer_idx * 10)
        assert orig_slots.tolist() == [10, 20, 30, -1]


def test_loop_model_runner_update_requests_explicit_positions_without_uva():
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution
    from vllm_rlt.worker.model_runner import LoopModelRunner

    class FakeBaseRunner(GPUModelRunner):
        def update_requests(self, scheduler_output):
            pass

    class FakeNPULoopRunner(LoopModelRunner, FakeBaseRunner):
        pass

    runner = object.__new__(FakeNPULoopRunner)
    runner.device = torch.device("cpu")
    runner._decode_pipeline = False
    runner.req_states = SimpleNamespace(
        req_id_to_index={"r1": 1},
        num_computed_tokens_np=np.array([0, 0, 0], dtype=np.int32),
        num_computed_prefill_tokens=np.array([0, 0, 0], dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.array([0, 8, 0], dtype=np.int32)),
        num_computed_tokens=SimpleNamespace(gpu=torch.zeros(3, dtype=torch.int32)),
    )
    span = LoopSpan("r1", 4, 4, depth=0, prefill=True, explicit_position=True)
    step = LoopExecution(LoopOp.CORE, (span,), {}, {}, None)
    step.explicit_positions = True
    tok = loop_execution.set(step)
    try:
        runner.update_requests(SimpleNamespace())
    finally:
        loop_execution.reset(tok)

    assert runner.req_states.num_computed_tokens_np[1] == 4
    assert runner.req_states.num_computed_prefill_tokens[1] == 4
    assert runner.req_states.num_computed_tokens.gpu.tolist() == [0, 4, 0]


def test_shared_full_decode_sizes_and_padded_size(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
    from vllm_rlt.worker.graph_utils import get_full_decode_sizes, get_padded_size
    from vllm_rlt.worker.npu_graph import LoopAscendGraphManager

    monkeypatch.setattr(torch.cuda, "Stream", lambda: None)

    cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=(1, 2, 4, 8),
            prefill_cudagraph_capture_token_sizes=(),
            cudagraph_capture_sizes=None,
            max_decode_cudagraph_capture_requests=None,
            max_decode_cudagraph_capture_tokens=6,
            max_cudagraph_capture_size=8,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=8),
        model_config=SimpleNamespace(max_model_len=64),
        additional_config=None,
    )
    assert get_full_decode_sizes(cfg) == (1, 2, 4, 6)

    cuda_mgr = LoopCudaGraphManager(cfg, CUDAGraphMode.FULL_DECODE_ONLY)
    npu_mgr = LoopAscendGraphManager(cfg, CUDAGraphMode.FULL_DECODE_ONLY, update_stream=None)
    assert cuda_mgr.decode_sizes == (1, 2, 4, 6)
    assert npu_mgr.decode_sizes == (1, 2, 4, 6)

    npu_mgr.full_decode_sizes = (1, 2, 4)
    npu_mgr.warmed_up = True
    assert get_padded_size((1, 2, 4), 3) == 4
    assert npu_mgr.get_padded_num_reqs(5) is None
    assert npu_mgr.get_padded_num_reqs(2, 2) is None
    cuda_mgr.full_decode_sizes = (1, 2, 4)
    assert cuda_mgr.get_padded_num_reqs(5) is None


def test_loop_ouro_ascend_model_state_prepare_attn_caches_and_sets_attr(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.worker import npu_graph
    from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch, loop_execution

    build_calls: list[CUDAGraphMode] = []

    def fake_base_prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        build_calls.append(cudagraph_mode)
        return {"mode": cudagraph_mode, "n": len(build_calls)}

    if npu_graph.AscendModelState is object:

        class FakeBaseState:
            prepare_attn = fake_base_prepare_attn

        class FakeAscendState(npu_graph.LoopOuroAscendModelState, FakeBaseState):
            pass

        state = object.__new__(FakeAscendState)
    else:
        monkeypatch.setattr(npu_graph.AscendModelState, "prepare_attn", fake_base_prepare_attn)
        state = object.__new__(npu_graph.LoopOuroAscendModelState)

    state.attn_metadata = None
    batch = SimpleNamespace(req_ids=["r1"])
    tables = (torch.zeros((1, 1), dtype=torch.int32),)
    slots = torch.zeros(1, dtype=torch.int32)
    desc = SimpleNamespace(cg_mode=CUDAGraphMode.FULL)
    prepared = PreparedBatch((), desc, batch, attn_inputs=(tables, slots))

    step = LoopExecution(LoopOp.CORE, (LoopSpan("r1", 5, 1, depth=0),), {}, {})
    step.prepared_batch = prepared
    step.cudagraph_mode_override = CUDAGraphMode.FULL
    tok = loop_execution.set(step)
    try:
        meta0 = state.prepare_attn(batch, CUDAGraphMode.NONE, tables, slots, [], None)
        assert meta0 == {"mode": CUDAGraphMode.FULL, "n": 1}
        assert state.attn_metadata is meta0
        state.attn_metadata = None
        meta1 = state.prepare_attn(batch, CUDAGraphMode.NONE, tables, slots, [], None)
        assert meta1 is meta0
        assert state.attn_metadata is meta0
        assert build_calls == [CUDAGraphMode.FULL]

        cap_meta = state.prepare_attn(
            batch, CUDAGraphMode.FULL, tables, slots, [], None, for_capture=True
        )
        assert cap_meta == {"mode": CUDAGraphMode.FULL, "n": 2}
        assert state.attn_metadata is cap_meta
    finally:
        loop_execution.reset(tok)


def _make_ascend_warmup_harness(monkeypatch, *, sizes=(1, 2, 4), num_loops=3):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.models.ouro import model as ouro_mod
    from vllm_rlt.worker import npu_graph

    extra_ctx = SimpleNamespace(capturing=False)
    events: list[tuple] = []

    class FakeUpdatableGraph:
        pass

    class FakeNPUGraph:
        pass

    fake_npu = SimpleNamespace(
        graph_pool_handle=lambda: "pool",
        synchronize=lambda: events.append(("sync",)),
        graph=lambda graph, pool=None, stream=None: nullcontext(),
        NPUGraph=FakeNPUGraph,
    )
    monkeypatch.setattr(npu_graph, "_EXTRA_CTX", extra_ctx)
    monkeypatch.setattr(npu_graph, "UpdatableGraph", FakeUpdatableGraph)
    monkeypatch.setattr(npu_graph, "communicator_switch", nullcontext)
    monkeypatch.setattr(npu_graph, "set_current_vllm_config", lambda cfg: nullcontext())
    monkeypatch.setattr(npu_graph, "set_forward_context", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(npu_graph, "build_slot_mappings_by_layer", lambda s, cfg: {"layer": s})
    monkeypatch.setattr(
        npu_graph,
        "AscendInputBatch",
        SimpleNamespace(
            make_dummy=lambda *,
            num_reqs,
            num_tokens,
            input_buffers,
            max_query_len: SimpleNamespace(
                num_tokens=num_tokens,
                input_ids=torch.zeros(num_tokens, dtype=torch.long),
                positions=torch.zeros(num_tokens, dtype=torch.long),
            )
        ),
    )
    monkeypatch.setattr(npu_graph, "_torch_npu", lambda: fake_npu)
    monkeypatch.setattr(
        npu_graph,
        "_is_stream_resource_capture_error",
        lambda exc: "stream" in str(exc).lower(),
    )
    monkeypatch.setattr(
        ouro_mod,
        "_backfill_kv",
        lambda cache, k, v: events.append(("backfill_kv", cache.layer_name, k.shape[0])),
    )

    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(kv_size=8),
            pass_caches=[
                SimpleNamespace(layer_name=f"layer.0.pass.{d}") for d in range(1, num_loops)
            ],
        )
    ]

    class FakeModel:
        config = SimpleNamespace(hidden_size=4)
        model = SimpleNamespace(layers=layers, early_exit_gate=object())

        def _run_depth0_static(self, input_ids, positions, k_out, v_out, gate_out):
            events.append(("depth0", input_ids.shape[0], k_out is not None, extra_ctx.capturing))
            return torch.zeros((input_ids.shape[0], 4), dtype=torch.float32)

        def _run_pass_static(self, positions, hidden_in, depth, k_out, v_out, gate_out):
            events.append(
                ("depth", depth, positions.shape[0], k_out is not None, extra_ctx.capturing)
            )
            return torch.zeros((positions.shape[0], 4), dtype=torch.float32)

    cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=sizes,
            cudagraph_capture_sizes=None,
            max_decode_cudagraph_capture_tokens=None,
            max_cudagraph_capture_size=max(sizes),
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=16),
    )
    model = FakeModel()
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        model_config=SimpleNamespace(dtype=torch.float32),
        input_buffers=None,
        kv_cache_config=None,
        attn_groups=[],
        get_model=lambda: model,
        prepare_dummy_attn=lambda batch: ((), torch.arange(batch.num_tokens, dtype=torch.long)),
        model_state=SimpleNamespace(
            create_loop_graph_capture=lambda r, *, has_prefill_shapes: True,
            prepare_attn=lambda *a, **kw: {"batch_size": a[0].num_tokens},
        ),
    )
    mgr = npu_graph.LoopAscendGraphManager(cfg, CUDAGraphMode.FULL_DECODE_ONLY, update_stream=None)
    layout = LoopLayout(
        num_loops=num_loops,
        has_prelude=False,
        has_coda=False,
        variable_depth=True,
        early_exit=True,
    )
    return mgr, runner, model, layout, extra_ctx, events


@pytest.mark.parametrize("backend", ["ouro", "arloop"])
def test_per_depth_capture_owns_communicator(monkeypatch, backend):
    pytest.importorskip("vllm")
    from vllm_rlt.models.arloop.npu_graph import ARLoopAscendGraphManager
    from vllm_rlt.worker import npu_graph

    sizes = (1, 2)
    mgr, runner, model, layout, _, _ = _make_ascend_warmup_harness(
        monkeypatch, sizes=sizes, num_loops=2
    )
    if backend == "arloop":
        mgr.config.additional_config = {}
        mgr = ARLoopAscendGraphManager(mgr.config, mgr.mode, None)
        model._core_graph_fns = [lambda s, v, ids, p: torch.zeros_like(ids)] * layout.num_loops
        model._get_scratch_slots = model._get_scratch_ve = lambda size, p: torch.zeros_like(p)
        model.can_pack_decode = lambda groups: False

    active = False
    captures = []

    @contextmanager
    def switch():
        nonlocal active
        assert not active
        active = True
        try:
            yield
        finally:
            active = False

    def record(graph, **kwargs):
        if isinstance(graph, npu_graph.UpdatableGraph):
            captures.append(active)
        return nullcontext()

    monkeypatch.setattr(npu_graph, "communicator_switch", switch)
    monkeypatch.setattr(npu_graph._torch_npu(), "graph", record)
    mgr.warmup(runner, layout)
    assert captures == [True] * (len(sizes) * layout.num_loops)
    assert not active


def test_ascend_warmup_cleanup_scopes_and_profile_only(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro import model as ouro_mod

    # 1. Backfill stream limit preserves per-depth forward graphs & publishes batch_size.
    mgr, runner, _, layout, extra_ctx, _ = _make_ascend_warmup_harness(
        monkeypatch, sizes=(1, 2), num_loops=3
    )
    orig_backfill = ouro_mod._backfill_kv

    def fail_backfill_at_bs2(cache, k, v):
        if k.shape[0] == 2:
            raise RuntimeError("ACL stream resource limit exceeded")
        orig_backfill(cache, k, v)

    monkeypatch.setattr(ouro_mod, "_backfill_kv", fail_backfill_at_bs2)
    mgr.warmup(runner, layout)
    assert mgr.warmed_up is True
    assert mgr.warming_up is False
    assert extra_ctx.capturing is False
    assert mgr.full_decode_sizes == (1, 2)
    assert (2, 1) in mgr.graphs and (2, 2) in mgr.graphs
    assert mgr.graphs[(2, 1)].k_out is None and mgr.graphs[(2, 1)].gate_out is None
    assert mgr.graphs[(0, 1)].k_out is not None and mgr.graphs[(0, 1)].gate_out is not None
    assert mgr.has_backfill_graphs(0, 1) is True
    assert mgr.has_backfill_graphs(0, 2) is False

    # 2. Forward stream limit cleans up partial batch_size=2 & stops before batch_size=4.
    mgr2, runner2, model2, layout2, _, events2 = _make_ascend_warmup_harness(
        monkeypatch, sizes=(1, 2, 4), num_loops=3
    )
    orig_pass = model2._run_pass_static

    def fail_depth1_at_bs2(positions, hidden_in, depth, k_out, v_out, gate_out):
        if positions.shape[0] == 2 and depth == 1:
            raise RuntimeError("ACL stream resource limit exceeded")
        return orig_pass(positions, hidden_in, depth, k_out, v_out, gate_out)

    monkeypatch.setattr(model2, "_run_pass_static", fail_depth1_at_bs2)
    mgr2.warmup(runner2, layout2)
    assert mgr2.warmed_up is True
    assert mgr2.full_decode_sizes == (1,)
    assert mgr2.get_padded_num_reqs(2) is None
    assert all(bs == 1 for _, bs in mgr2.graphs)
    assert all(bs == 1 for _, bs in mgr2.backfill_graphs)
    assert all(e[2] != 4 for e in events2 if e[0] == "depth")

    # 3. Non-stream-limit error resets flags, cleans partial entries, and propagates.
    mgr3, runner3, model3, layout3, extra_ctx3, _ = _make_ascend_warmup_harness(
        monkeypatch, sizes=(1, 2), num_loops=3
    )
    orig_depth0 = model3._run_depth0_static

    def fail_unexpected(input_ids, positions, k_out, v_out, gate_out):
        if input_ids.shape[0] == 2:
            raise RuntimeError("unexpected failure")
        return orig_depth0(input_ids, positions, k_out, v_out, gate_out)

    monkeypatch.setattr(model3, "_run_depth0_static", fail_unexpected)
    with pytest.raises(RuntimeError, match="unexpected failure"):
        mgr3.warmup(runner3, layout3)
    assert mgr3.warming_up is False
    assert extra_ctx3.capturing is False
    assert all(bs == 1 for _, bs in mgr3.graphs)
    assert mgr3.full_decode_sizes == ()

    # 4. profile_only captures only [max, min] temporarily and does not publish warmed_up.
    mgr4, runner4, _, layout4, _, events4 = _make_ascend_warmup_harness(
        monkeypatch, sizes=(1, 2, 4), num_loops=2
    )
    mgr4.warmup(runner4, layout4, profile_only=True)
    assert mgr4.warmed_up is False
    assert mgr4.full_decode_sizes == ()
    assert {bs for _, bs in mgr4.graphs} == {4, 1}
    assert any(e[0] == "backfill_kv" for e in events4)


@pytest.mark.parametrize("sizes", [(), (1, 2)], ids=["eager", "aclgraph"])
def test_arloop_npu_async_dispatches_one_depth_per_step(scheduler_factory, sizes):
    from tests.plugin._scheduler_helpers import complete, request
    from vllm_rlt.core.loop_types import LoopOp
    from vllm_rlt.entrypoints.runtime_args import _default_worker_cls

    assert _default_worker_cls() == "vllm_rlt.worker.npu_worker.LoopNPUWorker"
    scheduler = scheduler_factory(
        async_scheduling=True,
        architecture="ARLoopForCausalLM",
        text_config=SimpleNamespace(model_type="arloop", loop_count=3),
        decode_graph_sizes=sizes,
        long_prefill_token_threshold=2,
    )
    req = request("arloop", prompt=[1, 2, 3], max_tokens=2)
    scheduler.add_request(req)
    # The last prefill chunk and the decode each contain one token.
    for start, count, prefill in [(0, 2, True), (2, 1, True), (3, 1, False)]:
        plan = scheduler.schedule()
        for depth in range(3):
            assert plan.op is LoopOp.CORE
            (span,) = plan.spans
            assert (span.token_start, span.token_count, span.prefill) == (start, count, prefill)
            assert (span.depth, span.last_core) == (depth, depth == 2)
            assert span.sample == (depth == 2 and start != 0)
            # Known successors can be submitted before the previous receipt.
            if depth < 2:
                successor = scheduler.schedule()
                complete(scheduler, plan)
                plan = successor
            else:
                complete(scheduler, plan)
    assert list(req.output_token_ids) == [42, 42]
    assert not scheduler.has_request("arloop")


def test_arloop_prefill_only_keeps_chunks_at_one_depth(scheduler_factory):
    from tests.plugin._scheduler_helpers import request

    scheduler = scheduler_factory(
        async_scheduling=True,
        max_num_seqs=4,
        long_prefill_token_threshold=2,
        architecture="ARLoopForCausalLM",
        text_config=SimpleNamespace(model_type="arloop", loop_count=3),
    )
    assert scheduler._packed_cross_depth_decode
    scheduler.add_request(request("first", prompt=[1, 2, 3, 4], max_tokens=5))
    first = scheduler.schedule()
    assert [s.depth for s in first.spans] == [0]
    scheduler.add_request(request("new", prompt=[5, 6, 7, 8], max_tokens=5))
    second = scheduler.schedule()
    assert [(s.request_id, s.depth, s.prefill) for s in second.spans] == [("first", 1, True)]


@pytest.mark.parametrize("slots", [3, 8], ids=["full", "best-effort"])
def test_arloop_staggered_dispatches_keep_async_lookahead(scheduler_factory, slots):
    from vllm.v1.outputs import ModelRunnerOutput

    from tests.plugin._scheduler_helpers import request
    from vllm_rlt.core.scheduling_policy import ScheduleOp

    scheduler = scheduler_factory(
        async_scheduling=True,
        prefill_lookahead=True,
        max_num_seqs=slots,
        long_prefill_token_threshold=2,
        architecture="ARLoopForCausalLM",
        text_config=SimpleNamespace(model_type="arloop", loop_count=3),
    )
    requests = {
        0: request("a", prompt=[1, 2], max_tokens=7),
        4: request("b", prompt=[3, 4], max_tokens=5),
        5: request("c", prompt=[5, 6, 7], max_tokens=4),
    }
    tokens = {"a": 41, "b": 42, "c": 43}
    seen = []
    pending = None
    for tick in range(40):
        if tick in requests:
            scheduler.add_request(requests[tick])
        # Submit the next plan while the previous receipt is still in flight.
        plan = scheduler.schedule()
        if pending is not None:
            terminal = [s for s in pending.spans if s.last_core]
            scheduler.update_from_output(
                pending,
                ModelRunnerOutput(
                    req_ids=[s.request_id for s in terminal],
                    sampled_token_ids=[
                        [tokens[s.request_id]] if s.sample else [] for s in terminal
                    ],
                ),
            )
        if not plan.spans:
            pending = None
            if not scheduler.has_requests():
                break
            continue
        assert len(plan.spans) == len(plan.num_scheduled_tokens)
        for span in plan.spans:
            assert span.last_core == (span.depth == 2)
            assert not span.sample or span.last_core
        if len(plan.spans) == 3 and all(not span.prefill for span in plan.spans):
            assert scheduler.last_selected_op is (
                ScheduleOp.CROSS_DEPTH_CORE_FULL if slots == 3 else ScheduleOp.CORE_BEST_EFFORT
            )
            seen.append({s.request_id: s.depth for s in plan.spans})
        pending = plan
    else:
        pytest.fail("staggered requests did not drain")
    assert {"a": 2, "b": 1, "c": 0} in seen
    assert {"a": 0, "b": 2, "c": 1} in seen
    for req in requests.values():
        assert list(req.output_token_ids) == [tokens[req.request_id]] * req.max_tokens
        assert req.num_output_placeholders == 0


def test_arloop_grouped_core_is_opt_in_per_backend(monkeypatch, scheduler_config_factory):
    from dataclasses import replace

    from vllm.platforms import current_platform

    from vllm_rlt.config import LoopRuntimeConfig, supports_packed_cross_depth_decode
    from vllm_rlt.models.arloop.config import supports_packed_decode

    options = LoopRuntimeConfig()
    config, cache = scheduler_config_factory(
        async_scheduling=True,
        architecture="ARLoopForCausalLM",
        text_config=SimpleNamespace(model_type="arloop", loop_count=3),
    )
    assert supports_packed_cross_depth_decode(config)
    assert supports_packed_cross_depth_decode(config, cache)
    multi = SimpleNamespace(kv_cache_groups=cache.kv_cache_groups * 2)
    assert not supports_packed_cross_depth_decode(config, multi)
    for flag in ("scheduler_enable_cross_depth", "cross_depth_decode"):
        assert not supports_packed_decode(config, replace(options, **{flag: False}))
    for kwargs in (
        {},
        {"ouro": True},
        {
            "architecture": "ARLoopForCausalLM",
            "text_config": SimpleNamespace(model_type="arloop", loop_count=2),
        },
    ):
        other, _ = scheduler_config_factory(async_scheduling=True, **kwargs)
        assert not supports_packed_cross_depth_decode(other)
        del other.scheduler_config.async_scheduling
        assert not supports_packed_cross_depth_decode(other)
    del config.scheduler_config.async_scheduling
    assert not supports_packed_cross_depth_decode(config)
    config.scheduler_config.async_scheduling = False
    assert not supports_packed_cross_depth_decode(config)
    config.scheduler_config.async_scheduling = True
    config.parallel_config.use_ubatching = True
    assert not supports_packed_cross_depth_decode(config)
    config.parallel_config.use_ubatching = False
    monkeypatch.setattr(current_platform, "device_type", "cuda")
    assert not supports_packed_cross_depth_decode(config)


@pytest.fixture
def arloop_ascend_state(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.models import arloop

    events = []

    class AscendState:
        def initialize_kv_cache(self, config, block_tables):
            events.append((config, block_tables))

        def prepare_attn(self, input_batch, cudagraph_mode, *args, **kwargs):
            return SimpleNamespace(_seq_lens_cpu=input_batch.seq_lens_cpu, mode=cudagraph_mode)

    default_module = "vllm_ascend.worker.v2.model_states.default"
    stub = ModuleType(default_module)
    stub.AscendModelState = AscendState
    monkeypatch.setitem(sys.modules, default_module, stub)
    # Force a fresh lazy import without retaining the fake base in later tests.
    state_module = "vllm_rlt.models.arloop.npu_state"
    monkeypatch.setattr(arloop, "npu_state", None, raising=False)
    monkeypatch.setitem(sys.modules, state_module, None)
    return events, state_module, AscendState


@pytest.mark.parametrize("terminal_first", [True, False])
def test_arloop_grouped_forward_preserves_async_sample(
    monkeypatch, arloop_ascend_state, terminal_first
):
    from unittest.mock import MagicMock

    from vllm.config import CUDAGraphMode
    from vllm.v1.outputs import AsyncModelRunnerOutput
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from tests.plugin._runner_helpers import _make_runner
    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.models.arloop.npu_graph import ARLoopAscendGraphManager

    del sys.modules[arloop_ascend_state[1]]
    from vllm_rlt.models.arloop.npu_state import LoopARLoopAscendModelState

    runner = _make_runner()
    runner.kv_connector = None
    runner.model = SimpleNamespace(rlt_loop_ops=True, rlt_core_samples=True)
    runner.model_state = LoopARLoopAscendModelState()
    runner._loop_states, runner._draft_states = {}, {}
    runner._trace_steps = runner._prefill_pipeline = False
    runner._pending_loop_output = None
    manager = object.__new__(ARLoopAscendGraphManager)
    manager._num_loops = 3
    manager._trace = False
    manager.full_decode_sizes = (1,)
    manager.graphs = {(depth, 1): object() for depth in range(3)}
    runner._loop_cudagraph_manager = manager
    receipt = MagicMock(spec=AsyncModelRunnerOutput)
    spans = [
        LoopSpan("end", 7, 1, 2, last_core=True, sample=True),
        LoopSpan("mid", 8, 1, 1),
        LoopSpan("new", 0, 2, 0, prefill=True),
    ]
    if not terminal_first:
        spans.reverse()
    plan = LoopSchedulerOutput.for_step(LoopOp.CORE, spans)
    plan.finished_req_ids = {"done"}
    seen = []

    def execute(step, group, *args, single_group):
        assert not single_group
        (span,) = step.spans
        assert not step.packed_core and not step.compact_core
        assert group.num_scheduled_tokens == {span.request_id: span.token_count}
        assert group.finished_req_ids == (set() if seen else {"done"})
        step.ordered_spans = step.spans
        step.cudagraph_mode_override = CUDAGraphMode.FULL
        assert manager.mode_for(step) is (
            CUDAGraphMode.NONE if span.prefill else CUDAGraphMode.FULL
        )
        seen.append(span)

    sample = MagicMock(return_value=receipt)
    monkeypatch.setattr(runner, "_execute_loop_group", execute)
    monkeypatch.setattr(GPUModelRunner, "sample_tokens", sample)
    runner.execute_model(plan)
    assert seen == spans
    sample.assert_called_once()
    assert runner.sample_tokens(None) is receipt
    receipt.get_output.assert_not_called()


def test_arloop_packed_dispatch_submits_once_and_samples_physical_rows(
    monkeypatch, scheduler_config_factory
):
    from collections import namedtuple
    from unittest.mock import MagicMock

    from vllm.v1.outputs import AsyncModelRunnerOutput
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from tests.plugin._runner_helpers import _make_runner
    from vllm_rlt.config import supports_packed_cross_depth_decode
    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.models.arloop.model import LoopARLoopForCausalLM

    runner = _make_runner()
    runner._loop_states, runner._draft_states = {}, {}
    runner._trace_steps = runner._prefill_pipeline = False
    runner._pending_loop_output = runner._loop_cudagraph_manager = None

    config, cache = scheduler_config_factory(
        async_scheduling=True,
        architecture="ARLoopForCausalLM",
        text_config=SimpleNamespace(model_type="arloop", loop_count=3),
    )
    runner._async_scheduling = config.scheduler_config.async_scheduling
    runner._packed_cross_depth_decode = supports_packed_cross_depth_decode(config, cache)
    runner.model_state = SimpleNamespace(rlt_single_terminal_group=True)
    runner.attn_groups = [[object()]]
    runner.model = object.__new__(LoopARLoopForCausalLM)
    runner.model.packed_decode = SimpleNamespace(
        kv=SimpleNamespace(ready=lambda groups: groups is runner.attn_groups)
    )
    rows = (
        LoopSpan("first", 7, 1, 2, last_core=True, sample=True),
        LoopSpan("entry", 8, 1, 0),
        LoopSpan("mid", 11, 1, 1),
        LoopSpan("second", 13, 1, 2, last_core=True, sample=True),
    )
    plan = LoopSchedulerOutput.for_step(LoopOp.CORE, rows)
    submissions = []
    receipt = MagicMock(spec=AsyncModelRunnerOutput)
    state = namedtuple("State", ["input_batch"])

    def submit(step, output, *args, single_group):
        assert single_group
        assert step.packed_core and not step.compact_core
        submissions.append(output)
        step.ordered_spans = rows[1], rows[3], rows[2], rows[0]
        runner.execute_model_state = state("batch")

    select = MagicMock(return_value="terminal")
    sample = MagicMock(return_value=receipt)
    monkeypatch.setattr(runner, "_execute_loop_group", submit)
    monkeypatch.setattr(runner._loop_input_builder, "packed_decode_sample_rows", select)
    monkeypatch.setattr(GPUModelRunner, "sample_tokens", sample)
    runner.execute_model(plan)
    assert submissions == [plan]
    select.assert_called_once_with("batch", [1, 3])
    assert runner.execute_model_state.input_batch == "terminal"
    sample.assert_called_once()
    assert runner.sample_tokens(None) is receipt
    receipt.get_output.assert_not_called()


def test_arloop_ascend_state_preserves_host_lengths_and_clears_scratch(
    monkeypatch, arloop_ascend_state
):
    from vllm_rlt.models.arloop import model

    events, state_module, base_cls = arloop_ascend_state
    monkeypatch.setattr(model, "current_platform", SimpleNamespace(device_type="cuda"))
    select = model.LoopARLoopForCausalLM.get_model_state_cls
    assert select() is model.LoopARLoopModelState

    del sys.modules[state_module]
    monkeypatch.setattr(model, "current_platform", SimpleNamespace(device_type="npu"))
    cls = select()
    assert issubclass(cls, base_cls)
    assert hasattr(cls, "create_loop_graph_capture")
    state = cls()
    state.vllm_config = SimpleNamespace(additional_config={})
    state.model = SimpleNamespace(clear_scratch_buffers=lambda: events.append("clear"))
    state.initialize_kv_cache("config", block_tables="tables")
    assert events == [("config", "tables"), "clear"]
    batch = SimpleNamespace(seq_lens_cpu=torch.tensor([3, 1]))
    from vllm.config import CUDAGraphMode

    from vllm_rlt.core.loop_types import LoopOp
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    eager = state.prepare_attn(batch, CUDAGraphMode.NONE, (), None, [], None)
    assert eager._seq_lens_cpu is batch.seq_lens_cpu
    assert eager.mode is CUDAGraphMode.NONE
    step = LoopExecution(LoopOp.CORE, (), {}, {})
    step.cudagraph_mode_override = CUDAGraphMode.FULL
    token = loop_execution.set(step)
    try:
        replay = state.prepare_attn(batch, CUDAGraphMode.NONE, (), None, [], None)
        assert replay._seq_lens_cpu is batch.seq_lens_cpu
        assert replay.mode is CUDAGraphMode.FULL
    finally:
        loop_execution.reset(token)


def test_arloop_ascend_capture_allows_async_decode(monkeypatch, arloop_ascend_state):
    _, state_module, _ = arloop_ascend_state
    del sys.modules[state_module]
    from vllm_rlt.models.arloop.npu_state import LoopARLoopAscendModelState
    from vllm_rlt.worker import npu_graph

    monkeypatch.setattr(npu_graph, "use_updatable_graph", lambda backend: backend == "updatable")
    state = LoopARLoopAscendModelState()
    state.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=True),
        kv_transfer_config=None,
        speculative_config=None,
        lora_config=None,
    )
    state.model_config = SimpleNamespace(enable_sleep_mode=False)
    runner = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        parallel_config=SimpleNamespace(world_size=1),
        pcp_manager=None,
        dcp_size=1,
        ubatch_runner=None,
        attn_groups=[[SimpleNamespace(backend="updatable")]],
    )
    assert state.create_loop_graph_capture(runner, has_prefill_shapes=False)
    assert not state.create_loop_graph_capture(runner, has_prefill_shapes=True)
    runner.attn_groups[0].append(SimpleNamespace(backend="static"))
    assert not state.create_loop_graph_capture(runner, has_prefill_shapes=False)


def test_arloop_npu_kv_trace_counts_distinct_layers_once(monkeypatch, arloop_ascend_state):
    _, state_module, _ = arloop_ascend_state
    del sys.modules[state_module]
    from vllm_rlt.models.arloop.npu_state import LoopARLoopAscendModelState, logger

    messages = []
    monkeypatch.setattr(logger, "info", lambda fmt, *args: messages.append(fmt % args))
    state = LoopARLoopAscendModelState()
    state.model = SimpleNamespace()
    state.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(physical_layers=2, loop_count=3)
    )
    state.vllm_config = SimpleNamespace(additional_config={})
    groups = [
        SimpleNamespace(layer_names=["h.0.attn.pass0", "h.0.attn.pass1", "h.0.attn.pass2"]),
        SimpleNamespace(layer_names=["h.0.attn.pass0", "h.1.attn.pass0", "h.1.attn.pass2"]),
    ]
    cache = SimpleNamespace(kv_cache_groups=groups)
    state.initialize_kv_cache(cache, None)
    assert not messages
    state.vllm_config.additional_config["rlt_trace_steps"] = True
    state.initialize_kv_cache(SimpleNamespace(kv_cache_groups=[]), None)
    assert not messages
    state.initialize_kv_cache(kv_cache_config=cache, block_tables=None)
    state.initialize_kv_cache(cache, None)
    assert messages == [
        "rlt arloop npu kv physical_layers=2 logical_layers=5 pass0=2 pass1=1 pass2=2"
    ]


def test_grouped_forward_delivers_optional_encoder_events_once():
    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.worker.model_runner import LoopModelRunner

    a, b = (LoopSpan(key, 0, 4, 0, prefill=True) for key in ("a", "b"))
    plan = LoopSchedulerOutput.for_step(LoopOp.PRELUDE, (a, b))
    events = [object()]
    if hasattr(plan, "encoder_cache_events"):
        plan.encoder_cache_events = events
    first = LoopModelRunner._build_group_scheduler_output(plan, (a,), first=True)
    second = LoopModelRunner._build_group_scheduler_output(plan, (b,), first=False)
    if hasattr(plan, "encoder_cache_events"):
        assert first.encoder_cache_events is plan.encoder_cache_events is events
        assert second.encoder_cache_events is None
    else:
        assert not hasattr(first, "encoder_cache_events")
        assert not hasattr(second, "encoder_cache_events")
