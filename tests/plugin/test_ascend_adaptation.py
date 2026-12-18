"""CPU tests for Ascend NPU plugin compatibility and Ouro mixed-depth masking."""

import sys
from importlib.util import find_spec
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture(autouse=True)
def _default_npu_platform():
    if (
        find_spec("torch_npu") is None
        and getattr(torch._C, "_get_privateuse1_backend_name", lambda: "")() == "privateuseone"
    ):
        torch.utils.rename_privateuse1_backend("npu")
    if find_spec("vllm") is None:
        yield
        return
    import vllm.platforms

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vllm.platforms.current_platform, "device_type", "npu")
        yield


@pytest.fixture
def scheduler_factory(scheduler_factory):
    def make(*args, npu_ouro=True, **kwargs):
        return scheduler_factory(*args, npu_ouro=npu_ouro, **kwargs)

    return make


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


def test_ouro_forward_mixed_masks_and_restores_attn_metadata_slots(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.models import ouro as ouro_mod
    from vllm_rlt.worker.loop_execution import LoopExecution

    orig_ctx_slots = torch.tensor([10, 20, 30], dtype=torch.int32)
    orig_meta_slots = torch.tensor([10, 20, 30], dtype=torch.int32)
    meta_a = SimpleNamespace(slot_mapping=orig_meta_slots)
    meta_b = SimpleNamespace(slot_mapping=orig_meta_slots)
    ctx = SimpleNamespace(
        slot_mapping={"layer0.pass0": orig_ctx_slots, "layer0.pass1": orig_ctx_slots},
        attn_metadata={"layer0.pass0": meta_a, "layer0.pass1": meta_b},
    )
    monkeypatch.setattr(ouro_mod, "get_forward_context", lambda: ctx)

    observed = {}

    class FakeAttn:
        def __init__(self, depth):
            self.depth = depth

        def __call__(self, query, key, value):
            observed[self.depth] = (
                ctx.slot_mapping["layer0.pass0"].clone(),
                meta_a.slot_mapping.clone(),
                meta_b.slot_mapping.clone(),
            )
            return torch.zeros_like(query)

    class FakeLayer:
        def __init__(self):
            self.attns = {0: FakeAttn(0), 1: FakeAttn(1)}

        def _project_qkv(self, positions, hidden_states, residual):
            return hidden_states, hidden_states, hidden_states, residual

        def _get_attention_for_depth(self, depth):
            return self.attns[depth]

        def _apply_attention_output_and_mlp(self, attention, residual):
            return attention, residual

        def forward_mixed(self, positions, hidden_states, residual, groups, meta_originals=()):
            return ouro_mod._OuroDecoderLayer.forward_mixed(
                self, positions, hidden_states, residual, groups, meta_originals
            )

    model = object.__new__(ouro_mod.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=2)
    model.model = SimpleNamespace(
        embed_input_ids=lambda ids: torch.zeros(ids.numel(), 4),
        layers=[FakeLayer()],
        norm=lambda x, r=None: (x if r is None else x + r, None),
    )

    step = LoopExecution(
        op=LoopOp.CORE,
        spans=(
            LoopSpan("r0", 0, 2, depth=0, last_core=False),
            LoopSpan("r1", 0, 1, depth=1, last_core=True),
        ),
        states_by_request={},
        draft_states_by_request={},
    )
    step.ordered_spans = step.spans

    input_ids = torch.tensor([1, 2, 3], dtype=torch.long)
    positions = torch.tensor([0, 1, 0], dtype=torch.long)
    model._forward_mixed(step, input_ids, positions)

    assert torch.equal(observed[0][0], torch.tensor([10, 20, -1], dtype=torch.int32))
    assert torch.equal(observed[0][1], torch.tensor([10, 20, -1], dtype=torch.int32))
    assert torch.equal(observed[0][2], torch.tensor([10, 20, -1], dtype=torch.int32))
    assert torch.equal(observed[1][0], torch.tensor([-1, -1, 30], dtype=torch.int32))
    assert torch.equal(observed[1][1], torch.tensor([-1, -1, 30], dtype=torch.int32))
    assert torch.equal(observed[1][2], torch.tensor([-1, -1, 30], dtype=torch.int32))
    assert ctx.slot_mapping["layer0.pass0"] is orig_ctx_slots
    assert meta_a.slot_mapping is orig_meta_slots
    assert meta_b.slot_mapping is orig_meta_slots


def test_make_device_event_selects_npu_or_cuda(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import model_runner

    created = []
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(Event=lambda blocking=False: created.append(("npu", blocking)) or "npu_ev"),
        raising=False,
    )
    monkeypatch.setattr(
        torch.cuda,
        "Event",
        lambda blocking=False: created.append(("cuda", blocking)) or "cuda_ev",
    )

    assert model_runner._make_device_event(SimpleNamespace(type="npu")) == "npu_ev"
    assert model_runner._make_device_event(torch.device("cuda:0")) == "cuda_ev"
    assert created == [("npu", True), ("cuda", True)]


def test_ouro_forward_mixed_restores_attn_metadata_on_exception(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.models import ouro as ouro_mod
    from vllm_rlt.worker.loop_execution import LoopExecution

    orig_ctx_slots = torch.tensor([10, 20], dtype=torch.int32)
    orig_meta_slots = torch.tensor([10, 20], dtype=torch.int32)
    meta = SimpleNamespace(slot_mapping=orig_meta_slots)
    ctx = SimpleNamespace(slot_mapping={"l": orig_ctx_slots}, attn_metadata={"l": meta})
    monkeypatch.setattr(ouro_mod, "get_forward_context", lambda: ctx)

    class BoomLayer:
        def _project_qkv(self, positions, hidden_states, residual):
            return hidden_states, hidden_states, hidden_states, residual

        def _get_attention_for_depth(self, depth):
            def raise_err(q, k, v):
                raise RuntimeError("attn failure")

            return raise_err

        def forward_mixed(self, positions, hidden_states, residual, groups, meta_originals=()):
            return ouro_mod._OuroDecoderLayer.forward_mixed(
                self, positions, hidden_states, residual, groups, meta_originals
            )

    model = object.__new__(ouro_mod.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=2)
    model.model = SimpleNamespace(
        embed_input_ids=lambda ids: torch.zeros(ids.numel(), 4),
        layers=[BoomLayer()],
        norm=lambda x, r=None: (x if r is None else x + r, None),
    )
    step = LoopExecution(
        op=LoopOp.CORE,
        spans=(LoopSpan("r0", 0, 1, depth=0), LoopSpan("r1", 0, 1, depth=1)),
        states_by_request={},
        draft_states_by_request={},
    )
    step.ordered_spans = step.spans
    with pytest.raises(RuntimeError, match="attn failure"):
        model._forward_mixed(
            step,
            torch.tensor([1, 2], dtype=torch.long),
            torch.tensor([0, 0], dtype=torch.long),
        )
    assert ctx.slot_mapping["l"] is orig_ctx_slots
    assert meta.slot_mapping is orig_meta_slots


def test_loop_npu_worker_rejects_dp_or_pp():
    pytest.importorskip("vllm")
    pytest.importorskip("vllm_ascend")
    from vllm_rlt.worker.npu_worker import LoopNPUWorker

    worker = object.__new__(LoopNPUWorker)
    worker.parallel_config = SimpleNamespace(data_parallel_size=2, pipeline_parallel_size=1)
    with pytest.raises(ValueError, match="DP=1 and PP=1"):
        worker._make_model_runner()

    worker.parallel_config = SimpleNamespace(data_parallel_size=1, pipeline_parallel_size=2)
    with pytest.raises(ValueError, match="DP=1 and PP=1"):
        worker._make_model_runner()


def test_loop_scheduler_accepts_log_stats_and_sliding_window_compat(scheduler_factory):
    pytest.importorskip("vllm")
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    from vllm.v1.metrics.stats import SchedulerStats

    scheduler = scheduler_factory(sliding_window=8, runtime_overrides={})
    # Verify SlidingWindowManager retained token calculation on both v0.34 and v0.35.
    retained = [
        retained
        for manager, retained in scheduler._kv_cache_manager._reusable_groups
        if type(manager) is SlidingWindowManager
    ]
    assert retained == [7]

    # Verify EngineCore's v0.34 log_stats kwarg configures collect_stats and make_stats().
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
                hf_text_config=SimpleNamespace(model_type="ouro", total_ut_steps=4),
                max_model_len=64,
            ),
            cache_config=SimpleNamespace(enable_prefix_caching=False),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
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
    from vllm_rlt.models.ouro import LoopOuroForCausalLM
    from vllm_rlt.worker.loop_execution import LoopExecution

    model = object.__new__(LoopOuroForCausalLM)
    s0 = LoopSpan("a", 10, 1, depth=1)
    s1 = LoopSpan("b", 12, 1, depth=1, exit_threshold=0.5, min_loops=1)
    s2 = LoopSpan("c", 14, 1, depth=1, last_core=True, sample=True)
    assert model.rlt_can_replay_decode_graph(LoopExecution(LoopOp.CORE, (s0, s1, s2), {}, {}))

    # Rejects prefill, multi-token spans, mixed depths, and non-CORE ops.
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


def test_ouro_forward_same_depth_early_exit_masks_backfill_and_skips_forward_mixed(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.models import ouro as ouro_mod
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    orig_slots = torch.tensor([10, 20, 30], dtype=torch.int32)
    ctx = SimpleNamespace(slot_mapping={"l.pass1": orig_slots, "l.pass2": orig_slots})
    monkeypatch.setattr(ouro_mod, "get_forward_context", lambda: ctx)

    backfill_calls = []
    monkeypatch.setattr(
        ouro_mod,
        "_backfill_kv",
        lambda cache, k, v: backfill_calls.append(
            (cache, ctx.slot_mapping[cache.layer_name].clone(), k.clone())
        ),
    )

    class FakeLayer:
        def __init__(self):
            self.pass_caches = [
                SimpleNamespace(layer_name="l.pass1"),
                SimpleNamespace(layer_name="l.pass2"),
            ]

        def __call__(self, positions, hidden_states, residual, depth):
            k = torch.arange(hidden_states.shape[0], dtype=torch.float32).unsqueeze(-1)
            return hidden_states + 1.0, residual, k, k

    model = object.__new__(ouro_mod.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=3)
    model.packed_decode = SimpleNamespace(try_same_depth_backfill=lambda *args: False)
    # Row 0 exits (large positive gate logit), row 1 continues (large negative gate logit).
    gate_outputs = torch.tensor([[10.0], [-10.0]])
    model.model = SimpleNamespace(
        embed_input_ids=lambda ids: torch.zeros(ids.numel(), 4),
        layers=[FakeLayer()],
        norm=lambda x, r=None: (x if r is None else x + r, None),
        early_exit_gate=lambda x: gate_outputs[: x.shape[0]],
    )
    monkeypatch.setattr(
        model,
        "_forward_mixed",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("_forward_mixed must not run")),
    )

    step = LoopExecution(
        op=LoopOp.CORE,
        spans=(
            LoopSpan("r0", 5, 1, depth=0, exit_threshold=0.5, min_loops=1),
            LoopSpan("r1", 8, 1, depth=0, exit_threshold=0.5, min_loops=1),
        ),
        states_by_request={},
        draft_states_by_request={},
    )
    step.ordered_spans = step.spans
    tok_ctx = loop_execution.set(step)
    try:
        out = model.forward(torch.tensor([11, 22]), torch.tensor([5, 8]))
    finally:
        loop_execution.reset(tok_ctx)

    assert out.shape == (2, 4)
    assert step.exit_depths == {"r0": 0}
    assert not step.states_by_request.get("r0")
    assert "r1" in step.states_by_request and 8 in step.states_by_request["r1"]
    assert len(backfill_calls) == 2
    assert torch.equal(backfill_calls[0][1], torch.tensor([10, -1, -1], dtype=torch.int32))
    assert ctx.slot_mapping["l.pass1"] is orig_slots


def test_npu_input_builder_reuses_prepared_batch_and_pads_full_graph():
    pytest.importorskip("vllm")
    import numpy as np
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
            batch.input_ids = torch.zeros(batch_desc.num_tokens, dtype=torch.long)
            return batch

        def prepare_attn(self, input_batch):
            base_attn_calls.append(input_batch)
            return (("tables",), "slots")

    class FakeNPURunner(LoopModelRunner, FakeBase):
        pass

    runner = object.__new__(FakeNPURunner)
    runner.device = SimpleNamespace(type="npu")
    runner._decode_pipeline = False
    runner._loop_input_builder = LoopInputBuilder()
    runner.req_states = SimpleNamespace(
        req_id_to_index={"a": 0, "b": 1},
        num_computed_tokens_np=np.array([10, 20], dtype=np.int32),
    )
    runner.model = SimpleNamespace(
        rlt_can_replay_decode_graph=lambda step: all(not s.prefill for s in step.spans)
    )
    runner._loop_cudagraph_manager = SimpleNamespace(
        warmed_up=True,
        padded_decode_size=lambda n: 4 if n <= 4 else None,
    )

    batch_req_state = SimpleNamespace(
        req_ids=["a", "b"],
        idx_mapping_np=np.array([0, 1], dtype=np.intp),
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


def test_async_terminal_core_leaves_pending_loop_output_none(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.v1.core.sched.output import CachedRequestData
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.worker import model_runner as mr_mod
    from vllm_rlt.worker.input_batch import LoopInputBuilder
    from vllm_rlt.worker.model_runner import LoopModelRunner

    monkeypatch.setattr(
        mr_mod,
        "_make_device_event",
        lambda device: SimpleNamespace(record=lambda stream=None: None, synchronize=lambda: None),
    )

    sample_tokens_calls = []
    base_out = ModelRunnerOutput(req_ids=["a", "b"], sampled_token_ids=[[11], [22]])

    class FakeBase(GPUModelRunner):
        def execute_model(self, scheduler_output, *args, **kwargs):
            self.execute_model_state = "live_state"
            return None

        def sample_tokens(self, grammar_output):
            sample_tokens_calls.append(grammar_output)
            return base_out

    class FakeRunner(LoopModelRunner, FakeBase):
        pass

    runner = object.__new__(FakeRunner)
    runner.device = torch.device("cpu")
    runner._loop_cudagraph_manager = None
    runner._loop_states = {}
    runner._draft_states = {}
    runner._pending_loop_output = None
    runner._loop_input_builder = LoopInputBuilder()
    runner._uva_pending_events = __import__("collections").deque()
    runner._uva_current_event = None
    runner._uva_current_event_recorded = False
    runner._uva_capacity = 4
    runner._early_uva_release = False
    runner._coda_tail_moe = False
    runner._trace_steps = False
    runner._decode_pipeline = False
    runner._prefill_pipeline = False
    runner.ubatch_runner = None
    runner.fast_prefill = None
    runner.model = SimpleNamespace(rlt_loop_ops=True, rlt_core_samples=True)
    runner.execute_model_state = None
    runner.main_stream = None

    plan = LoopSchedulerOutput.for_step(
        LoopOp.CORE,
        (
            LoopSpan("a", 5, 1, 3, last_core=True, sample=True),
            LoopSpan("b", 6, 1, 3, last_core=True, sample=True),
        ),
    )
    plan.scheduled_cached_reqs = CachedRequestData.make_empty()

    # Non-NPU devices (including CUDA) return native receipt directly via #254 fast path.
    assert runner.execute_model(plan) is None
    pending = runner._pending_loop_output
    assert pending is base_out
    assert sample_tokens_calls == [None]
    assert runner.sample_tokens("grammar") is pending
    assert runner._pending_loop_output is None
    assert sample_tokens_calls == [None]
    sample_tokens_calls.clear()

    # On NPU, terminal CORE delegates sampling directly to MRv2's sample_tokens.
    runner.device = SimpleNamespace(type="npu")
    assert runner.execute_model(plan) is None
    assert runner._pending_loop_output is None
    assert runner.execute_model_state == "live_state"
    assert sample_tokens_calls == []
    assert runner.sample_tokens("grammar") is base_out
    assert sample_tokens_calls == ["grammar"]


@pytest.mark.parametrize(
    ("device_type", "extra_argv", "expected_eager", "expected_cg_mode", "expected_mode"),
    [
        ("npu", [], False, "FULL_DECODE_ONLY", "NONE"),
        ("npu", ["--enforce-eager"], True, None, None),
        ("npu", ["--compilation-config", '{"cudagraph_mode":"NONE"}'], True, "NONE", None),
        ("cuda", [], True, None, None),
    ],
)
def test_cli_npu_aclgraph_default_and_overrides(
    monkeypatch,
    device_type,
    extra_argv,
    expected_eager,
    expected_cg_mode,
    expected_mode,
):
    pytest.importorskip("vllm")
    import sys

    import vllm.platforms
    from vllm.config.compilation import CompilationMode, CUDAGraphMode
    from vllm.entrypoints.cli.serve import ServeSubcommand

    from vllm_rlt.entrypoints.cli import main

    monkeypatch.setattr(vllm.platforms.current_platform, "device_type", device_type)
    if device_type == "npu":
        monkeypatch.setattr(
            vllm.platforms.current_platform, "uses_host_device_handling", lambda: True
        )
    captured = {}

    def check_cmd(args):
        captured["enforce_eager"] = args.enforce_eager
        captured["cudagraph_mode"] = args.compilation_config.cudagraph_mode
        captured["mode"] = args.compilation_config.mode

    monkeypatch.setattr(sys, "argv", ["vllm-rlt", "serve", "model", *extra_argv])
    monkeypatch.setattr(ServeSubcommand, "cmd", staticmethod(check_cmd))
    main()

    assert captured["enforce_eager"] is expected_eager
    expected_cg = getattr(CUDAGraphMode, expected_cg_mode) if expected_cg_mode else None
    expected_comp = getattr(CompilationMode, expected_mode) if expected_mode else None
    assert captured["cudagraph_mode"] is expected_cg
    assert captured["mode"] is expected_comp


def test_ouro_fused_decode_span_vs_prefill_short_and_adaptive(scheduler_factory):
    from tests.plugin._scheduler_helpers import complete, request

    scheduler = scheduler_factory(ouro=True, async_scheduling=True)

    # Full-depth fixed Ouro: prefill uses fused_loops=1 per pass, then decode emits fused_loops=4.
    full_req = request("full")
    scheduler.add_request(full_req)
    for depth in range(4):
        plan = scheduler.schedule()
        assert len(plan.spans) == 1
        assert plan.spans[0].depth == depth
        assert plan.spans[0].fused_loops == 1
        complete(scheduler, plan)

    fused_dec = scheduler.schedule()
    assert len(fused_dec.spans) == 1
    span = fused_dec.spans[0]
    assert span.depth == 0
    assert span.fused_loops == 4
    assert span.last_core and span.sample
    assert scheduler.update_from_output(
        fused_dec,
        __import__("vllm.v1.outputs", fromlist=["ModelRunnerOutput"]).ModelRunnerOutput(
            req_ids=["full"], sampled_token_ids=[[43]]
        ),
    )[0].outputs[0].new_token_ids == [43]

    # Short fixed target_loops=2 and adaptive threshold=0.5 both emit fused decode spans.
    short_req = request("short", loops=2)
    sched_short = scheduler_factory(ouro=True)
    sched_short.add_request(short_req)
    for _ in range(4):
        complete(sched_short, sched_short.schedule())
    short_dec = sched_short.schedule()
    assert short_dec.spans[0].fused_loops == 2
    assert short_dec.spans[0].last_core
    assert short_dec.spans[0].sample

    adap_req = request("adap", threshold=0.5)
    sched_adap = scheduler_factory(ouro=True)
    sched_adap.add_request(adap_req)
    for _ in range(4):
        complete(sched_adap, sched_adap.schedule())
    adap_dec = sched_adap.schedule()
    assert adap_dec.spans[0].fused_loops == 4
    assert adap_dec.spans[0].last_core
    assert adap_dec.spans[0].sample
    assert adap_dec.spans[0].check_exit

    from vllm import SamplingParams

    from vllm_rlt.core.request import LoopRequest

    adap2_req = LoopRequest(
        request_id="adap2",
        priority=0,
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(
            temperature=0,
            max_tokens=3,
            extra_args={"rlt_exit_threshold": 0.5, "rlt_max_loops": 2},
        ),
        pooling_params=None,
    )
    sched_adap2 = scheduler_factory(ouro=True)
    sched_adap2.add_request(adap2_req)
    for _ in range(4):
        complete(sched_adap2, sched_adap2.schedule())
    adap2_dec = sched_adap2.schedule()
    assert adap2_dec.spans[0].fused_loops == 2
    assert adap2_dec.spans[0].last_core
    assert adap2_dec.spans[0].check_exit


def test_ouro_async_scheduler_cross_token_lookahead_and_limits(scheduler_factory):
    from vllm.v1.outputs import ModelRunnerOutput

    from tests.plugin._scheduler_helpers import complete, request
    from vllm_rlt.core.loop_types import LoopOp

    scheduler = scheduler_factory(ouro=True, async_scheduling=True)
    req = request("a", max_tokens=3)
    scheduler.add_request(req)
    for _ in range(4):
        complete(scheduler, scheduler.schedule())
    assert req.num_output_tokens == 1 and req.num_output_placeholders == 0

    dec1 = scheduler.schedule()
    assert dec1.op is LoopOp.CORE and dec1.spans[0].fused_loops == 4
    assert req.num_output_placeholders == 1

    # Next token launches immediately via cross-token lookahead while dec1 is still in flight.
    dec2 = scheduler.schedule()
    assert dec2.op is LoopOp.CORE and dec2.spans[0].fused_loops == 4
    assert dec2.spans[0].token_start == 4
    assert req.num_output_placeholders == 2

    # At max_tokens=3, 1 generated + 2 placeholders == 3, so no 3rd in-flight token is launched.
    assert scheduler.schedule().op is None

    out1 = scheduler.update_from_output(
        dec1, ModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[43]])
    )
    assert out1[0].outputs[0].new_token_ids == [43]
    assert req.num_output_placeholders == 1

    # Adaptive Ouro enables cross-token lookahead when trace_steps=False, but disables when traced.
    sched_adap = scheduler_factory(ouro=True, async_scheduling=True, adaptive_lookahead=True)
    adap = request("adap", threshold=0.5, max_tokens=4)
    sched_adap.add_request(adap)
    for _ in range(4):
        complete(sched_adap, sched_adap.schedule())
    adap_d0 = sched_adap.schedule()
    assert adap_d0.spans[0].fused_loops == 4 and adap_d0.spans[0].check_exit
    adap_d1 = sched_adap.schedule()
    assert adap_d1.op is LoopOp.CORE
    assert adap_d1.spans[0].fused_loops == 4 and adap_d1.spans[0].check_exit
    assert adap_d1.spans[0].token_start == 4
    sched_adap.update_from_output(
        adap_d0, ModelRunnerOutput(req_ids=["adap"], sampled_token_ids=[[44]])
    )
    sched_adap.update_from_output(
        adap_d1, ModelRunnerOutput(req_ids=["adap"], sampled_token_ids=[[45]])
    )

    sched_traced = scheduler_factory(
        ouro=True,
        async_scheduling=True,
        adaptive_lookahead=True,
        runtime_overrides={"trace_steps": True},
    )
    traced_req = request("traced", threshold=0.5, max_tokens=4)
    sched_traced.add_request(traced_req)
    for _ in range(4):
        complete(sched_traced, sched_traced.schedule())
    traced_d0 = sched_traced.schedule()
    assert (
        sched_traced._get_pending_span_for_lookahead(sched_traced._request_states["traced"]) is None
    )
    assert sched_traced.schedule().op is None
    complete(sched_traced, traced_d0)

    # Reduced fixed depth (loops=2) also launches cross-token lookahead with fused_loops=2.
    sched_k2 = scheduler_factory(ouro=True, async_scheduling=True)
    k2_req = request("k2", loops=2, max_tokens=4)
    sched_k2.add_request(k2_req)
    for _ in range(4):
        complete(sched_k2, sched_k2.schedule())
    k2_d0 = sched_k2.schedule()
    assert k2_d0.spans[0].fused_loops == 2
    k2_d1 = sched_k2.schedule()
    assert k2_d1.op is LoopOp.CORE and k2_d1.spans[0].fused_loops == 2


def test_ouro_core_groups_drain_deeper_first_while_inkling_stays_fifo(scheduler_factory):
    from tests.plugin._scheduler_helpers import CORE, seed, view
    from vllm_rlt.core.batch_builder import LoopBatchBuilder

    ouro_s = scheduler_factory(ouro=True)
    st_d0 = seed(ouro_s, "d0", CORE, depth=0, decode=True, threshold=0.5)
    st_d2 = seed(ouro_s, "d2", CORE, depth=2, decode=True, threshold=0.5)
    st_d0.spans[st_d0.request.num_computed_tokens].ready_since_dispatch = 1
    st_d2.spans[st_d2.request.num_computed_tokens].ready_since_dispatch = 5
    ouro_builder = LoopBatchBuilder(ouro_s, view(ouro_s), ouro_s._prefill_capacity())
    assert [g[0].request_id for g in ouro_builder.core_groups] == ["d2", "d0"]

    ink_s = scheduler_factory(ouro=False)
    st_i0 = seed(ink_s, "i0", CORE, depth=0, decode=True)
    st_i2 = seed(ink_s, "i2", CORE, depth=2, decode=True)
    st_i0.spans[st_i0.request.num_computed_tokens].ready_since_dispatch = 1
    st_i2.spans[st_i2.request.num_computed_tokens].ready_since_dispatch = 5
    ink_builder = LoopBatchBuilder(ink_s, view(ink_s), ink_s._prefill_capacity())
    assert [g[0].request_id for g in ink_builder.core_groups] == ["i0", "i2"]


def test_ouro_coalescing_waits_for_inflight_peer_and_skips_when_all_ready(scheduler_factory):
    from tests.plugin._scheduler_helpers import CORE, complete, request, seed
    from vllm_rlt.core.loop_types import LoopOp

    scheduler = scheduler_factory(ouro=True, async_scheduling=True, max_num_seqs=8)
    seed(scheduler, "r1", CORE, depth=0, decode=True)
    # Only r1 exists (0 other running requests) -> must not wait.
    ready_single = scheduler._collect_ready_work(False, scheduler._prefill_capacity())
    assert not scheduler._should_wait_to_coalesce_ouro_decode(ready_single)

    # r2 is running with an in-flight span while r1 is ready at depth=0 -> waits once to coalesce.
    st_r2 = seed(scheduler, "r2", CORE, depth=3, decode=True)
    scheduler._request_states["r2"].num_in_flight_spans = 1
    st_r2.spans[st_r2.request.num_computed_tokens].next_op = None
    ready_split = scheduler._collect_ready_work(False, scheduler._prefill_capacity())
    assert [r.request_id for r in ready_split] == ["r1"]
    assert scheduler._should_wait_to_coalesce_ouro_decode(ready_split)
    assert scheduler.schedule().op is None

    # Once all running requests are ready together, coalescing stops holding them back.
    st_r2.num_in_flight_spans = 0
    st_r2.spans[st_r2.request.num_computed_tokens].next_op = LoopOp.CORE
    st_r2.spans[st_r2.request.num_computed_tokens].next_depth = 0
    ready_both = scheduler._collect_ready_work(False, scheduler._prefill_capacity())
    assert {r.request_id for r in ready_both} == {"r1", "r2"}
    assert not scheduler._should_wait_to_coalesce_ouro_decode(ready_both)

    # Also skip coalescing when max_num_seqs is already filled or prefill/depth>0 is present.
    scheduler_small = scheduler_factory(ouro=True, max_num_seqs=1)
    seed(scheduler_small, "r1", CORE, depth=0, decode=True)
    ready_full = scheduler_small._collect_ready_work(False, scheduler_small._prefill_capacity())
    assert not scheduler_small._should_wait_to_coalesce_ouro_decode(ready_full)

    scheduler.add_request(request("prefill"))
    ready_with_prefill = scheduler._collect_ready_work(False, scheduler._prefill_capacity())
    assert not scheduler._should_wait_to_coalesce_ouro_decode(ready_with_prefill)
    complete(scheduler, scheduler.schedule())


def test_ouro_forward_same_depth_fused_depth0_inlined_gate_and_backfill(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.models import ouro as ouro_mod
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    orig_slots = torch.tensor([11, 22, -1, -1], dtype=torch.int32)
    ctx = SimpleNamespace(attn_metadata={"k": "meta"}, slot_mapping={"l.pass1": orig_slots})
    monkeypatch.setattr(ouro_mod, "get_forward_context", lambda: ctx)

    calls = []

    class FakeGraphManager:
        def has_fused_graph(self, batch_size):
            return batch_size == 4

        def replay_fused(self, batch_size, attn_metadata):
            calls.append(("fused", batch_size, attn_metadata))
            return torch.full((batch_size, 4), 7.0)

        def has_graph(self, depth, batch_size):
            return depth in (0, 1) and batch_size == 4

        def has_backfill_graphs(self, depth, batch_size):
            return depth == 0 and batch_size == 4

        def replay_depth0(self, batch_size, attn_metadata):
            calls.append(("depth0", batch_size))
            out = torch.ones((batch_size, 4))
            k_out = torch.ones((1, batch_size, 2))
            v_out = torch.ones((1, batch_size, 2))
            gate_out = torch.tensor([0.99, 0.01, 0.0, 0.0])
            return out, k_out, v_out, gate_out

        def replay(self, depth, batch_size, hidden, attn_metadata):
            calls.append(("replay", depth, batch_size, hidden.shape[0]))
            return (
                torch.ones((batch_size, 4)),
                torch.ones((1, batch_size, 2)),
                torch.ones((1, batch_size, 2)),
                torch.tensor([0.99, 0.01, 0.0, 0.0]),
            )

        def replay_backfill(self, depth, batch_size, src_slots, active=None):
            calls.append(
                (
                    "backfill",
                    depth,
                    batch_size,
                    src_slots.tolist(),
                    None if active is None else active.tolist(),
                )
            )

    model = object.__new__(ouro_mod.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=2)
    model.model = SimpleNamespace(
        embed_input_ids=lambda ids: (_ for _ in ()).throw(
            AssertionError("must not call eager embed")
        ),
        layers=[SimpleNamespace()],
        norm=lambda x: x,
        early_exit_gate=lambda x: (_ for _ in ()).throw(AssertionError("must not call eager gate")),
    )
    graphs = FakeGraphManager()

    # 1. Fused ACLGraph replay
    fused_step = LoopExecution(
        LoopOp.CORE,
        (
            LoopSpan("a", 5, 1, depth=0, last_core=True, sample=True, fused_loops=2),
            LoopSpan("b", 6, 1, depth=0, last_core=True, sample=True, fused_loops=2),
        ),
        {},
        {},
        graphs,
    )
    fused_step.ordered_spans = fused_step.spans
    fused_step.cudagraph_mode_override = CUDAGraphMode.FULL
    tok_ctx = loop_execution.set(fused_step)
    try:
        out_fused = model.forward(
            torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long)
        )
    finally:
        loop_execution.reset(tok_ctx)
    assert out_fused.shape == (4, 4)
    assert calls[0] == ("fused", 4, {"k": "meta"})

    # 2. Adaptive min_loops=2 at depth=0: replay_depth0 + gate_out, skips backfill & exit sync
    calls.clear()
    min2_step = LoopExecution(
        LoopOp.CORE,
        (
            LoopSpan("a", 5, 1, depth=0, exit_threshold=0.5, min_loops=2),
            LoopSpan("b", 6, 1, depth=0, exit_threshold=0.5, min_loops=2),
        ),
        {},
        {},
        graphs,
    )
    min2_step.ordered_spans = min2_step.spans
    min2_step.cudagraph_mode_override = CUDAGraphMode.FULL
    tok_ctx = loop_execution.set(min2_step)
    try:
        model.forward(torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long))
    finally:
        loop_execution.reset(tok_ctx)
    assert calls == [("depth0", 4)]
    assert min2_step.exit_depths == {}
    assert "a" in min2_step.states_by_request and "b" in min2_step.states_by_request

    # 3. Adaptive min_loops=1 at depth=0: a exits (0.99 >= 0.5) and triggers partial replay_backfill
    calls.clear()
    exit_step = LoopExecution(
        LoopOp.CORE,
        (
            LoopSpan("a", 5, 1, depth=0, exit_threshold=0.5, min_loops=1),
            LoopSpan("b", 6, 1, depth=0, exit_threshold=0.5, min_loops=1),
        ),
        {},
        {},
        graphs,
    )
    exit_step.ordered_spans = exit_step.spans
    exit_step.cudagraph_mode_override = CUDAGraphMode.FULL
    tok_ctx = loop_execution.set(exit_step)
    try:
        model.forward(torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long))
    finally:
        loop_execution.reset(tok_ctx)
    assert exit_step.exit_depths == {"a": 0}
    assert calls == [
        ("depth0", 4),
        ("backfill", 0, 4, [11, 22, -1, -1], [True, False, False, False]),
    ]


def test_ouro_best_core_pack_drains_smaller_deeper_group_first(scheduler_factory):
    from tests.plugin._scheduler_helpers import CORE, seed, view
    from vllm_rlt.core.batch_builder import LoopBatchBuilder

    ouro_s = scheduler_factory(ouro=True, max_num_seqs=8, max_num_batched_tokens=16)
    for name in ("d0a", "d0b", "d0c"):
        st = seed(ouro_s, name, CORE, depth=0, decode=True, threshold=0.5)
        st.spans[st.request.num_computed_tokens].ready_since_dispatch = 1
    st_deep = seed(ouro_s, "d2", CORE, depth=2, decode=True, threshold=0.5)
    st_deep.spans[st_deep.request.num_computed_tokens].ready_since_dispatch = 5
    ouro_builder = LoopBatchBuilder(ouro_s, view(ouro_s), ouro_s._prefill_capacity())
    assert [item.request_id for item in ouro_builder.best_core_pack] == ["d2"]

    ink_s = scheduler_factory(ouro=False, max_num_seqs=8, max_num_batched_tokens=16)
    for name in ("i0a", "i0b", "i0c"):
        st = seed(ink_s, name, CORE, depth=0, decode=True)
        st.spans[st.request.num_computed_tokens].ready_since_dispatch = 1
    st_ideep = seed(ink_s, "i2", CORE, depth=2, decode=True)
    st_ideep.spans[st_ideep.request.num_computed_tokens].ready_since_dispatch = 5
    ink_builder = LoopBatchBuilder(ink_s, view(ink_s), ink_s._prefill_capacity())
    assert [item.request_id for item in next(ink_builder._core_packs(cross=False))] == [
        "i0a",
        "i0b",
        "i0c",
    ]


def test_ouro_adaptive_fused_graph_staggered_exits_and_slot_restore(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.models import ouro as ouro_mod
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    base_slots = torch.tensor([11, 22, -1, -1], dtype=torch.int32)
    meta_view = SimpleNamespace(slot_mapping=base_slots[:2])
    ctx = SimpleNamespace(
        attn_metadata={"l": meta_view},
        slot_mapping={"l": base_slots, "l.pass1": base_slots},
    )
    monkeypatch.setattr(ouro_mod, "get_forward_context", lambda: ctx)

    calls = []
    seen_slots_at_depth = {}

    class FakeGraphManager:
        def has_graph(self, depth, batch_size):
            return 0 <= depth < 4 and batch_size == 4

        def has_backfill_graphs(self, depth, batch_size):
            return 0 <= depth < 3 and batch_size == 4

        def replay_depth0(self, batch_size, attn_metadata):
            calls.append(("depth0", batch_size))
            seen_slots_at_depth[0] = (
                ctx.slot_mapping["l"][:2].tolist(),
                meta_view.slot_mapping.tolist(),
            )
            out = torch.tensor([[1.0, 1.0], [2.0, 2.0], [0.0, 0.0], [0.0, 0.0]])
            gate_out = torch.tensor([0.99, 0.01, 0.0, 0.0])
            return out, None, None, gate_out

        def replay(self, depth, batch_size, hidden, attn_metadata):
            calls.append(("replay", depth, batch_size, hidden.tolist()))
            seen_slots_at_depth[depth] = (
                ctx.slot_mapping["l"][:2].tolist(),
                meta_view.slot_mapping.tolist(),
            )
            out = torch.tensor([[10.0, 10.0], [20.0, 20.0], [0.0, 0.0], [0.0, 0.0]])
            gate_out = torch.tensor([0.0, 0.99, 0.0, 0.0])
            return out, None, None, gate_out

        def replay_backfill(self, depth, batch_size, src_slots, active=None):
            calls.append(
                (
                    "backfill",
                    depth,
                    batch_size,
                    src_slots.tolist(),
                    None if active is None else active.tolist(),
                )
            )

    model = object.__new__(ouro_mod.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=4)
    model.model = SimpleNamespace(
        embed_input_ids=lambda ids: (_ for _ in ()).throw(AssertionError("must not embed eagerly")),
        layers=[SimpleNamespace(), SimpleNamespace()],
        norm=lambda x: x,
        early_exit_gate=lambda x: (_ for _ in ()).throw(AssertionError("must not call eager gate")),
    )

    step = LoopExecution(
        LoopOp.CORE,
        (
            LoopSpan(
                "a", 5, 1, depth=0, last_core=True, sample=True, exit_threshold=0.5, fused_loops=4
            ),
            LoopSpan(
                "b", 6, 1, depth=0, last_core=True, sample=True, exit_threshold=0.5, fused_loops=4
            ),
        ),
        {},
        {},
        FakeGraphManager(),
    )
    step.ordered_spans = step.spans
    step.cudagraph_mode_override = CUDAGraphMode.FULL
    tok = loop_execution.set(step)
    try:
        out = model.forward(torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long))
    finally:
        loop_execution.reset(tok)

    assert step.exit_depths == {"a": 0, "b": 1}
    assert out.shape == (4, 2)
    assert out[0].tolist() == [1.0, 1.0]
    assert out[1].tolist() == [20.0, 20.0]
    assert seen_slots_at_depth[0] == ([11, 22], [11, 22])
    assert seen_slots_at_depth[1] == ([-1, 22], [-1, 22])
    assert 2 not in seen_slots_at_depth and 3 not in seen_slots_at_depth
    assert calls == [
        ("depth0", 4),
        ("backfill", 0, 4, [11, 22, -1, -1], [True, False, False, False]),
        ("replay", 1, 4, [[1.0, 1.0], [2.0, 2.0]]),
        ("backfill", 1, 4, [11, 22, -1, -1], [False, True, False, False]),
    ]
    assert base_slots.tolist() == [11, 22, -1, -1]
    assert meta_view.slot_mapping.tolist() == [11, 22]


def test_ouro_adaptive_fused_min_loops_and_simultaneous_fast_path(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.models import ouro as ouro_mod
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    base_slots = torch.tensor([11, 22, -1, -1], dtype=torch.int32)
    ctx = SimpleNamespace(attn_metadata={}, slot_mapping={"l": base_slots})
    monkeypatch.setattr(ouro_mod, "get_forward_context", lambda: ctx)

    calls = []
    out_d0 = torch.tensor([[3.0], [4.0], [0.0], [0.0]])
    out_d1 = torch.tensor([[5.0], [6.0], [0.0], [0.0]])

    class FakeGraphManager:
        def has_graph(self, depth, batch_size):
            return 0 <= depth < 4 and batch_size == 4

        def has_backfill_graphs(self, depth, batch_size):
            return 0 <= depth < 3 and batch_size == 4

        def replay_depth0(self, batch_size, attn_metadata):
            calls.append(("depth0", batch_size))
            return out_d0, None, None, torch.tensor([0.99, 0.99, 0.0, 0.0])

        def replay(self, depth, batch_size, hidden, attn_metadata):
            calls.append(("replay", depth, batch_size))
            return out_d1, None, None, torch.tensor([0.99, 0.99, 0.0, 0.0])

        def replay_backfill(self, depth, batch_size, src_slots, active=None):
            calls.append(
                ("backfill", depth, batch_size, None if active is None else active.tolist())
            )

    model = object.__new__(ouro_mod.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=4)
    model.model = SimpleNamespace(layers=[SimpleNamespace()], norm=lambda x: x)

    # min_loops=2 skips exit & backfill at depth 0, then exits both at depth 1 (active=None)
    step = LoopExecution(
        LoopOp.CORE,
        (
            LoopSpan(
                "a",
                5,
                1,
                depth=0,
                last_core=True,
                sample=True,
                exit_threshold=0.5,
                min_loops=2,
                fused_loops=4,
            ),
            LoopSpan(
                "b",
                6,
                1,
                depth=0,
                last_core=True,
                sample=True,
                exit_threshold=0.5,
                min_loops=2,
                fused_loops=4,
            ),
        ),
        {},
        {},
        FakeGraphManager(),
    )
    step.ordered_spans = step.spans
    step.cudagraph_mode_override = CUDAGraphMode.FULL
    tok = loop_execution.set(step)
    try:
        out = model.forward(torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long))
    finally:
        loop_execution.reset(tok)

    assert step.exit_depths == {"a": 1, "b": 1}
    assert calls == [("depth0", 4), ("replay", 1, 4), ("backfill", 1, 4, None)]
    assert out is out_d1

    # Single-request cumulative survival probability: (1-0.4) * (1-0.4) = 0.36
    # -> exit score 0.64 >= 0.5 at depth 1
    class CumulativeGraphManager(FakeGraphManager):
        def replay_depth0(self, batch_size, attn_metadata):
            calls.append(("depth0", batch_size))
            return out_d0, None, None, torch.tensor([0.4, 0.0, 0.0, 0.0])

        def replay(self, depth, batch_size, hidden, attn_metadata):
            calls.append(("replay", depth, batch_size))
            return out_d1, None, None, torch.tensor([0.4, 0.0, 0.0, 0.0])

    calls.clear()
    step_cum = LoopExecution(
        LoopOp.CORE,
        (
            LoopSpan(
                "a",
                5,
                1,
                depth=0,
                last_core=True,
                sample=True,
                exit_threshold=0.5,
                min_loops=1,
                fused_loops=4,
            ),
        ),
        {},
        {},
        CumulativeGraphManager(),
    )
    step_cum.ordered_spans = step_cum.spans
    step_cum.cudagraph_mode_override = CUDAGraphMode.FULL
    tok = loop_execution.set(step_cum)
    try:
        out_cum = model.forward(torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long))
    finally:
        loop_execution.reset(tok)
    assert step_cum.exit_depths == {"a": 1}
    assert calls == [("depth0", 4), ("replay", 1, 4), ("backfill", 1, 4, None)]
    assert out_cum is out_d1


def test_ouro_adaptive_fused_eager_fallback_and_forced_exit(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.models import ouro as ouro_mod
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    base_slots = torch.tensor([11, 22], dtype=torch.int32)
    meta = SimpleNamespace(slot_mapping=base_slots)
    ctx = SimpleNamespace(
        attn_metadata={"m": meta},
        slot_mapping={"l.pass1": base_slots, "l.pass2": base_slots, "l.pass3": base_slots},
    )
    monkeypatch.setattr(ouro_mod, "get_forward_context", lambda: ctx)

    backfill_calls = []
    monkeypatch.setattr(
        ouro_mod,
        "_backfill_kv",
        lambda cache_layer, k, v: backfill_calls.append(
            (cache_layer.tag, ctx.slot_mapping["l.pass1"].tolist())
        ),
    )

    model = object.__new__(ouro_mod.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=4)
    pass_slots_seen = {}

    def fake_run_pass(positions, hidden_states, depth, *, capture_kv):
        pass_slots_seen[depth] = ctx.slot_mapping["l.pass1"].tolist()
        out = torch.full((hidden_states.shape[0], 2), float(depth + 1) * 10.0)
        kv = [(torch.ones(2, 2), torch.ones(2, 2))] if capture_kv else []
        return out, kv

    model._run_pass = fake_run_pass
    # depth 0 output=[10,10]: logit for row 0 = +5 (->0.993 exit), row 1 = -5 (->0.006 continue)
    model.model = SimpleNamespace(
        embed_input_ids=lambda ids: torch.ones((ids.shape[0], 2)),
        layers=[
            SimpleNamespace(
                pass_caches=[
                    SimpleNamespace(tag="p1"),
                    SimpleNamespace(tag="p2"),
                    SimpleNamespace(tag="p3"),
                ]
            )
        ],
        norm=lambda x: x,
        early_exit_gate=lambda x: torch.tensor([[5.0], [-5.0]]),
    )

    step = LoopExecution(
        LoopOp.CORE,
        (
            LoopSpan(
                "a", 5, 1, depth=0, last_core=True, sample=True, exit_threshold=0.5, fused_loops=2
            ),
            LoopSpan(
                "b", 6, 1, depth=0, last_core=True, sample=True, exit_threshold=0.5, fused_loops=2
            ),
        ),
        {},
        {},
        None,
    )
    step.ordered_spans = step.spans
    tok = loop_execution.set(step)
    try:
        out = model.forward(torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long))
    finally:
        loop_execution.reset(tok)

    assert step.exit_depths == {"a": 0, "b": 1}
    assert out.tolist() == [[10.0, 10.0], [20.0, 20.0]]
    assert pass_slots_seen == {0: [11, 22], 1: [-1, 22]}
    assert backfill_calls == [
        ("p1", [11, -1]),
        ("p2", [11, -1]),
        ("p3", [11, -1]),
        ("p2", [-1, 22]),
        ("p3", [-1, 22]),
    ]
    assert base_slots.tolist() == [11, 22]


def test_ouro_adaptive_fused_runner_grouping_async_and_completed_depth(scheduler_factory):
    pytest.importorskip("vllm")
    from vllm.v1.outputs import ModelRunnerOutput

    from tests.plugin._scheduler_helpers import complete, request
    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.core.output import LoopModelRunnerOutput
    from vllm_rlt.worker.model_runner import LoopModelRunner

    runner = object.__new__(LoopModelRunner)
    runner._trace_steps = False
    fixed_s = LoopSpan("f", 4, 1, depth=0, last_core=True, sample=True, fused_loops=4)
    adap_s = LoopSpan(
        "a", 5, 1, depth=0, last_core=True, sample=True, exit_threshold=0.5, fused_loops=4
    )
    groups = runner._build_execution_groups(
        (fixed_s, adap_s),
        LoopOp.CORE,
        single_group=False,
        core_samples=True,
        block_l1=set(),
        merge_block_l1=False,
        merge_core=False,
    )
    assert (0, 4, False) in groups and (0, 4, True) in groups
    assert groups[(0, 4, False)] == [fixed_s] and groups[(0, 4, True)] == [adap_s]

    # When only adaptive fused spans are present and _trace_steps=False, async_terminal_core runs.
    sched = scheduler_factory(ouro=True, async_scheduling=True)
    req = request("a", threshold=0.5)
    sched.add_request(req)
    for _ in range(4):
        complete(sched, sched.schedule())
    plan = sched.schedule()
    assert plan.spans[0].fused_loops == 4 and plan.spans[0].last_core and plan.spans[0].check_exit

    runner._trace_steps = False
    can_async = all(
        span.last_core
        and (not span.check_exit or (span.fused_loops > 1 and not runner._trace_steps))
        for span in plan.spans
    )
    assert can_async
    runner._trace_steps = True
    cannot_async_traced = all(
        span.last_core
        and (not span.check_exit or (span.fused_loops > 1 and not runner._trace_steps))
        for span in plan.spans
    )
    assert not cannot_async_traced

    # Scheduler sets work.completed_depth from exit_depths and handles async outputs without them.
    out_traced = sched.update_from_output(
        plan,
        LoopModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[77]], exit_depths=(1,)),
    )
    assert out_traced[0].outputs[0].new_token_ids == [77]

    plan2 = sched.schedule()
    out_async = sched.update_from_output(
        plan2,
        ModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[88]]),
    )
    assert out_async[0].outputs[0].new_token_ids == [88]
    assert req.num_computed_tokens == 5


def test_retry_blocked_entries_does_not_shrink_waiting_prefill_while_running_active(
    batch_scheduler_factory,
):
    from tests.plugin._scheduler_helpers import CORE, aborted, request, seed

    s = batch_scheduler_factory(ouro=True, tokens=16, slots=4)
    running = seed(s, "running", CORE, depth=0, decode=True)
    running.num_in_flight_spans = 1
    next(iter(running.spans.values())).next_op = None

    waiting = request("waiting", prompt=[1] * 8)
    s.add_request(waiting)

    pool = s._kv_cache_manager.block_pool
    free_before = pool.get_num_free_blocks()
    assert free_before >= 2
    held = pool.get_new_blocks(free_before - 1)
    try:
        plan = s.schedule()
        assert plan.spans == ()
        assert pool.get_num_free_blocks() == 1
        assert not s._request_states["waiting"].spans
        s.finish_requests(None, aborted())
    finally:
        pool.free_blocks(held)
    assert pool.get_num_free_blocks() == free_before


def test_ouro_prefill_window_blocks_zeno_slivers_and_honors_inflight(
    batch_scheduler_factory,
):
    from tests.plugin._scheduler_helpers import complete, request

    s = batch_scheduler_factory(ouro=True, tokens=8, slots=4, prefill_window=40, num_loops=4)
    s.add_request(request("r1", prompt=[1] * 8, max_tokens=1))
    s.add_request(request("r2", prompt=[2] * 8, max_tokens=1))

    p0 = s.schedule()
    assert [(sp.request_id, sp.depth, sp.token_count) for sp in p0.spans] == [("r1", 0, 8)]

    # While r1 is in flight at depth 0, r2 (8 tokens > prefill_capacity=2) is not Zeno-chunked,
    # whereas a short 2-token prompt r_short (2 <= prefill_capacity=2) can still be admitted.
    blocked_plan = s.schedule()
    assert blocked_plan.spans == ()
    assert not s._request_states["r2"].spans

    s.add_request(request("r_short", prompt=[3] * 2, max_tokens=1))
    short_plan = s.schedule()
    assert [(sp.request_id, sp.depth, sp.token_count) for sp in short_plan.spans] == [
        ("r_short", 0, 2)
    ]
    for _ in range(3):
        complete(s, short_plan)
        short_plan = s.schedule()
    complete(s, short_plan)

    cur = p0
    for expected_depth in (1, 2, 3):
        complete(s, cur)
        cur = s.schedule()
        assert [(sp.request_id, sp.depth, sp.token_count) for sp in cur.spans] == [
            ("r1", expected_depth, 8)
        ]
        assert not s._request_states["r2"].spans

    complete(s, cur)
    p_r2 = s.schedule()
    assert [(sp.request_id, sp.depth, sp.token_count) for sp in p_r2.spans] == [("r2", 0, 8)]


def test_ouro_depth0_core_groups_separate_prefill_and_decode(batch_scheduler_factory):
    from tests.plugin._scheduler_helpers import CORE, request, seed, view
    from vllm_rlt.core.batch_builder import LoopBatchBuilder

    # Low concurrency (< 16 depth-0 decodes): prefill splits from decode and sorts ahead.
    s_low = batch_scheduler_factory(ouro=True, tokens=32, slots=4, prefill_window=128, num_loops=4)
    seed(s_low, "dec1", CORE, depth=0, decode=True)
    seed(s_low, "dec2", CORE, depth=0, decode=True)
    s_low.add_request(request("pre", prompt=[1] * 6))

    builder_low = LoopBatchBuilder(s_low, view(s_low), s_low._prefill_capacity())
    packs_low = list(builder_low._core_packs(cross=False))
    assert len(packs_low) == 2
    assert packs_low[0][0].prefill is True and len(packs_low[0]) == 1
    assert packs_low[1][0].prefill is False and len(packs_low[1]) == 2

    plan_low = s_low.schedule()
    assert len(plan_low.spans) == 1 and plan_low.spans[0].prefill is True

    # High concurrency (>= 16 depth-0 decodes): fresh prefill (age < 6) sorts after decode,
    # and promotes ahead of decode once age >= 6 dispatches without mixing.
    s_hi = batch_scheduler_factory(ouro=True, tokens=32, slots=20, prefill_window=128, num_loops=4)
    for idx in range(16):
        seed(s_hi, f"dec{idx}", CORE, depth=0, decode=True)
    s_hi.add_request(request("pre_hi", prompt=[1] * 6))

    builder_fresh = LoopBatchBuilder(s_hi, view(s_hi), s_hi._prefill_capacity())
    packs_fresh = list(builder_fresh._core_packs(cross=False))
    assert len(packs_fresh) == 2
    assert packs_fresh[0][0].prefill is False and len(packs_fresh[0]) == 16
    assert packs_fresh[1][0].prefill is True and len(packs_fresh[1]) == 1

    s_hi._num_dispatches = 6
    s_hi._request_states["pre_hi"].ready_since_dispatch = 0
    builder_aged = LoopBatchBuilder(s_hi, view(s_hi), s_hi._prefill_capacity())
    packs_aged = list(builder_aged._core_packs(cross=False))
    assert len(packs_aged) == 2
    assert packs_aged[0][0].prefill is True and len(packs_aged[0]) == 1
    assert packs_aged[1][0].prefill is False and len(packs_aged[1]) == 16

    plan_hi = s_hi.schedule()
    assert len(plan_hi.spans) == 1 and plan_hi.spans[0].prefill is True


def test_ouro_aging_prefill_splits_from_unreserved_decodes(batch_scheduler_factory):
    from tests.plugin._scheduler_helpers import PRE, dispatch, seed
    from vllm_rlt.core.scheduling_policy import ScheduleOp as Op

    s = batch_scheduler_factory(
        ouro=True,
        tokens=8,
        slots=4,
        policy="priority",
        runtime_overrides={"scheduler_aging_steps": 8},
    )
    prompt = seed(s, "prompt", PRE, prompt=[1] * 8)
    seed(s, "d1", PRE, decode=True)
    seed(s, "d2", PRE, decode=True)
    s._num_dispatches = 8
    prompt.ready_since_dispatch = 0

    plan = dispatch(s, Op.AGING_SUBMIT)
    assert plan.num_scheduled_tokens == {"prompt": 8}


def test_ouro_coalescing_ignores_unadmittable_waiting_prefill(batch_scheduler_factory):
    from tests.plugin._scheduler_helpers import CORE, aborted, request, seed

    s = batch_scheduler_factory(ouro=True, tokens=16, slots=4)
    seed(s, "dec_ready", CORE, depth=0, decode=True)
    dec_inflight = seed(s, "dec_inflight", CORE, depth=0, decode=True)
    dec_inflight.num_in_flight_spans = 1
    next(iter(dec_inflight.spans.values())).next_op = None

    for idx in range(3):
        s.add_request(request(f"wait_{idx}", prompt=[1] * 8))

    pool = s._kv_cache_manager.block_pool
    free_before = pool.get_num_free_blocks()
    held = pool.get_new_blocks(free_before - 1)
    try:
        ready = s._collect_ready_work(False, s._prefill_capacity())
        assert len(ready) == 3  # 2 running (1 ready, 1 inflight) + 2 waiting scans with slots=4
        assert s._should_wait_to_coalesce_ouro_decode(ready) is True
        assert s._should_wait_to_coalesce_ouro_decode([*ready, ready[-1]]) is True
        plan = s.schedule()
        assert plan.spans == ()
        s.finish_requests(None, aborted())
    finally:
        pool.free_blocks(held)


def test_ouro_adaptive_fused_preresolves_and_forwards_tasks(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.models import ouro as ouro_mod
    from vllm_rlt.worker import npu_graph as npu_graph_mod
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    base_slots = torch.tensor([11, 22, -1, -1], dtype=torch.int32)
    meta_view = SimpleNamespace(slot_mapping=base_slots[:2])
    ctx = SimpleNamespace(
        attn_metadata={"l": meta_view},
        slot_mapping={"l": base_slots},
    )
    monkeypatch.setattr(ouro_mod, "get_forward_context", lambda: ctx)

    events = []

    class FakeGraphManager:
        def has_graph(self, depth, batch_size):
            return 0 <= depth < 4 and batch_size == 4

        def has_backfill_graphs(self, depth, batch_size):
            return 0 <= depth < 3 and batch_size == 4

        def resolve_tasks(self, depth, batch_size, attn_metadata):
            events.append(("resolve", depth, batch_size))
            return f"task-{depth}"

        def replay_depth0(self, batch_size, attn_metadata):
            events.append(("depth0", batch_size))
            return (
                torch.tensor([[1.0, 1.0], [2.0, 2.0], [0.0, 0.0], [0.0, 0.0]]),
                None,
                None,
                torch.tensor([0.99, 0.01, 0.0, 0.0]),
            )

        def replay(self, depth, batch_size, hidden, attn_metadata, resolved_tasks=None):
            events.append(("replay", depth, batch_size, resolved_tasks))
            return (
                torch.tensor([[10.0, 10.0], [20.0, 20.0], [0.0, 0.0], [0.0, 0.0]]),
                None,
                None,
                torch.tensor([0.0, 0.99, 0.0, 0.0]),
            )

        def replay_backfill(self, depth, batch_size, src_slots, active=None):
            events.append(("backfill", depth))

    model = object.__new__(ouro_mod.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=4)
    model.model = SimpleNamespace(
        embed_input_ids=lambda ids: ids,
        layers=[SimpleNamespace(), SimpleNamespace()],
        norm=lambda x: x,
        early_exit_gate=lambda x: x,
    )
    step = LoopExecution(
        LoopOp.CORE,
        (
            LoopSpan(
                "a", 5, 1, depth=0, last_core=True, sample=True, exit_threshold=0.5, fused_loops=4
            ),
            LoopSpan(
                "b", 6, 1, depth=0, last_core=True, sample=True, exit_threshold=0.5, fused_loops=4
            ),
        ),
        {},
        {},
        FakeGraphManager(),
    )
    step.ordered_spans = step.spans
    step.cudagraph_mode_override = CUDAGraphMode.FULL
    tok = loop_execution.set(step)
    try:
        out = model.forward(torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long))
    finally:
        loop_execution.reset(tok)

    assert step.exit_depths == {"a": 0, "b": 1}
    assert out[1].tolist() == [20.0, 20.0]
    assert events == [
        ("depth0", 4),
        ("resolve", 1, 4),
        ("backfill", 0),
        ("replay", 1, 4, "task-1"),
        ("resolve", 2, 4),
        ("backfill", 1),
    ]

    # Also verify LoopAscendGraphManager.resolve_tasks avoids redundant graph.resolve_tasks calls.
    graph_calls = []

    class FakeUpdatableGraph:
        def resolve_tasks(self, src):
            graph_calls.append(("resolve", src))
            return "precomputed-task"

        def replay(self):
            graph_calls.append(("replay",))

        def update(self, stream, tasks):
            graph_calls.append(("update", tasks))

    monkeypatch.setattr(npu_graph_mod, "ContextSource", lambda m: ("ctx", id(m)))
    monkeypatch.setattr(
        npu_graph_mod.torch,
        "npu",
        SimpleNamespace(current_stream=lambda: "cur"),
        raising=False,
    )
    mgr = object.__new__(npu_graph_mod.LoopAscendGraphManager)
    entry = SimpleNamespace(
        graph=FakeUpdatableGraph(),
        hidden_in=torch.zeros(4, 2),
        output=torch.ones(4, 2),
        k_out=None,
        v_out=None,
        gate_out=None,
    )
    mgr.graphs = {(1, 4): entry}
    mgr.update_stream = SimpleNamespace(wait_stream=lambda s: None)

    pre = mgr.resolve_tasks(1, 4, ctx.attn_metadata)
    assert pre == "precomputed-task"
    mgr.replay(1, 4, torch.ones(2, 2), ctx.attn_metadata, resolved_tasks=pre)
    assert [c[0] for c in graph_calls] == ["resolve", "replay", "update"]
    assert graph_calls[2] == ("update", "precomputed-task")


def test_ouro_kv_failed_waiting_resets_aging(batch_scheduler_factory):
    from tests.plugin._scheduler_helpers import CORE, aborted, request, seed

    s = batch_scheduler_factory(ouro=True, tokens=16, slots=4)
    run = seed(s, "run", CORE, depth=0, decode=True)
    run.num_in_flight_spans = 1
    next(iter(run.spans.values())).next_op = None

    waiting = request("waiting", prompt=[1] * 8)
    s.add_request(waiting)
    w_state = s._request_states["waiting"]
    w_state.ready_since_dispatch = 0
    s._num_dispatches = 10

    pool = s._kv_cache_manager.block_pool
    free_before = pool.get_num_free_blocks()
    held = pool.get_new_blocks(free_before - 1)
    try:
        plan = s.schedule()
        assert plan.spans == ()
        assert w_state.ready_since_dispatch is None
        s.finish_requests(None, aborted())
    finally:
        pool.free_blocks(held)


def test_ouro_fixed_reduced_fused_graph_and_eager_backfill(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.models import ouro as ouro_mod
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    base_slots = torch.tensor([11, 22, -1, -1], dtype=torch.int32)
    ctx = SimpleNamespace(
        attn_metadata={"l": SimpleNamespace(slot_mapping=base_slots[:2])},
        slot_mapping={"l": base_slots},
    )
    monkeypatch.setattr(ouro_mod, "get_forward_context", lambda: ctx)

    events = []

    class FakeReducedGraphManager:
        def has_fused_graph(self, batch_size):
            return batch_size == 4

        def has_graph(self, depth, batch_size):
            return 0 <= depth < 4 and batch_size == 4

        def has_backfill_graphs(self, depth, batch_size):
            return depth == 2 and batch_size == 4

        def resolve_tasks(self, depth, batch_size, attn_metadata):
            events.append(("resolve", depth, batch_size))
            return f"task-{depth}"

        def replay_depth0(self, batch_size, attn_metadata):
            events.append(("depth0", batch_size))
            return torch.full((4, 2), 1.0), None, None, None

        def replay(self, depth, batch_size, hidden, attn_metadata, resolved_tasks=None):
            events.append(("replay", depth, batch_size, resolved_tasks, hidden.tolist()))
            return torch.full((4, 2), float(depth + 1)), None, None, None

        def replay_backfill(self, depth, batch_size, src_slots, active=None):
            events.append(("backfill", depth, batch_size, src_slots.tolist(), active))

    model = object.__new__(ouro_mod.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=4)
    model.model = SimpleNamespace(
        embed_input_ids=lambda ids: (_ for _ in ()).throw(AssertionError("must not embed eagerly")),
        layers=[
            SimpleNamespace(pass_caches=["l0_d1", "l0_d2", "l0_d3"]),
            SimpleNamespace(pass_caches=["l1_d1", "l1_d2", "l1_d3"]),
        ],
    )
    spans = (
        LoopSpan("a", 5, 1, depth=0, last_core=True, sample=True, fused_loops=3),
        LoopSpan("b", 6, 1, depth=0, last_core=True, sample=True, fused_loops=3),
    )
    step = LoopExecution(LoopOp.CORE, spans, {}, {}, FakeReducedGraphManager())
    step.ordered_spans = spans
    step.cudagraph_mode_override = CUDAGraphMode.FULL
    tok = loop_execution.set(step)
    try:
        out = model.forward(torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long))
    finally:
        loop_execution.reset(tok)

    assert out.tolist()[0] == [3.0, 3.0]
    assert events == [
        ("depth0", 4),
        ("resolve", 1, 4),
        ("replay", 1, 4, "task-1", [[1.0, 1.0], [1.0, 1.0]]),
        ("resolve", 2, 4),
        ("replay", 2, 4, "task-2", [[2.0, 2.0], [2.0, 2.0]]),
        ("backfill", 2, 4, [11, 22, -1, -1], None),
    ]

    # Eager fallback captures KV on the final pass (d=2) and backfills pass_caches[2].
    eager_calls = []
    backfills = []
    model.model.embed_input_ids = lambda ids: torch.ones(ids.shape[0], 2)
    monkeypatch.setattr(
        model,
        "_run_pass",
        lambda pos, hid, d, capture_kv=False: (
            eager_calls.append((d, capture_kv))
            or (
                hid + 1.0,
                [(f"k{d}_0", f"v{d}_0"), (f"k{d}_1", f"v{d}_1")] if capture_kv else (),
            )
        ),
    )
    monkeypatch.setattr(
        ouro_mod, "_backfill_kv", lambda cache, k, v: backfills.append((cache, k, v))
    )

    step_eager = LoopExecution(LoopOp.CORE, spans, {}, {}, None)
    step_eager.ordered_spans = spans
    tok = loop_execution.set(step_eager)
    try:
        out_eager = model.forward(
            torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long)
        )
    finally:
        loop_execution.reset(tok)

    assert out_eager.shape == (2, 2) and out_eager[0].tolist() == [4.0, 4.0]
    assert eager_calls == [(0, False), (1, False), (2, True)]
    assert backfills == [("l0_d3", "k2_0", "v2_0"), ("l1_d3", "k2_1", "v2_1")]


def test_ouro_fused_prefill_merges_full_depth_splits_dynamic_and_lookahead(
    scheduler_factory, batch_scheduler_factory, monkeypatch
):
    from tests.plugin._scheduler_helpers import CORE, aborted, complete, request, seed, view
    from vllm_rlt.core.batch_builder import LoopBatchBuilder

    # 1. Full and chunked prefill emit fused_loops=4, last_core=True, sample=last_chunk_only.
    sched = scheduler_factory(
        ouro=True,
        async_scheduling=True,
        prefill_lookahead=True,
        fuse_ouro_prefill=True,
        max_num_batched_tokens=4,
        prefill_window=64,
    )
    sched.add_request(request("full", prompt=[1] * 4, max_tokens=2))
    p_full = sched.schedule()
    assert len(p_full.spans) == 1
    sp_full = p_full.spans[0]
    assert (
        sp_full.prefill,
        sp_full.depth,
        sp_full.fused_loops,
        sp_full.last_core,
        sp_full.sample,
    ) == (
        True,
        0,
        4,
        True,
        True,
    )
    complete(sched, p_full)
    sched.finish_requests(None, aborted())

    # 2. async_prefill_lookahead schedules chunk 2 while chunk 1 is still in flight.
    sched.add_request(request("chunked", prompt=[2] * 8, max_tokens=2))
    c1 = sched.schedule()
    assert len(c1.spans) == 1
    assert (
        c1.spans[0].token_start,
        c1.spans[0].token_count,
        c1.spans[0].fused_loops,
        c1.spans[0].last_core,
        c1.spans[0].sample,
        c1.spans[0].explicit_position,
    ) == (0, 4, 4, True, False, False)

    c2 = sched.schedule()
    assert len(c2.spans) == 1
    assert (
        c2.spans[0].token_start,
        c2.spans[0].token_count,
        c2.spans[0].fused_loops,
        c2.spans[0].last_core,
        c2.spans[0].sample,
        c2.spans[0].explicit_position,
    ) == (4, 4, 4, True, True, False)
    assert c2.scheduled_cached_reqs.num_computed_tokens == [4]
    complete(sched, c1)
    complete(sched, c2)
    sched.finish_requests(None, aborted())

    # 3. Depth-0 pre+dec merges for full-depth decodes, and splits for k=3 or adaptive decodes.
    s_merge = batch_scheduler_factory(
        ouro=True, tokens=16, slots=8, prefill_window=64, fuse_ouro_prefill=True
    )
    seed(s_merge, "dec_k4", CORE, depth=0, decode=True)
    s_merge.add_request(request("pre", prompt=[1] * 6))
    packs_merge = list(
        LoopBatchBuilder(s_merge, view(s_merge), s_merge._prefill_capacity())._core_packs(
            cross=False
        )
    )
    assert len(packs_merge) == 1 and len(packs_merge[0]) == 2

    s_k3 = batch_scheduler_factory(
        ouro=True, tokens=16, slots=8, prefill_window=64, fuse_ouro_prefill=True
    )
    seed(s_k3, "dec_k3", CORE, depth=0, decode=True, loops=3)
    s_k3.add_request(request("pre", prompt=[1] * 6))
    packs_k3 = list(
        LoopBatchBuilder(s_k3, view(s_k3), s_k3._prefill_capacity())._core_packs(cross=False)
    )
    assert len(packs_k3) == 2

    s_adap = batch_scheduler_factory(
        ouro=True, tokens=16, slots=8, prefill_window=64, fuse_ouro_prefill=True
    )
    seed(s_adap, "dec_adap", CORE, depth=0, decode=True, threshold=0.5)
    s_adap.add_request(request("pre", prompt=[1] * 6))
    packs_adap = list(
        LoopBatchBuilder(s_adap, view(s_adap), s_adap._prefill_capacity())._core_packs(cross=False)
    )
    assert len(packs_adap) == 2

    # 4. KV-unadmittable WAITING prefill is skipped in O(1) while RUNNING decodes are active.
    s_kv = batch_scheduler_factory(
        ouro=True, tokens=16, slots=8, prefill_window=64, fuse_ouro_prefill=True
    )
    seed(s_kv, "run_dec", CORE, depth=0, decode=True)
    s_kv.add_request(request("wait_big", prompt=[1] * 8))
    pool = s_kv._kv_cache_manager.block_pool
    free_before = pool.get_num_free_blocks()
    held = pool.get_new_blocks(free_before - 1)
    alloc_calls = []
    orig_alloc = s_kv._kv_cache_manager.allocate_slots
    monkeypatch.setattr(
        s_kv._kv_cache_manager,
        "allocate_slots",
        lambda req, *a, **kw: alloc_calls.append(req.request_id) or orig_alloc(req, *a, **kw),
    )
    try:
        ready = s_kv._collect_ready_work(False, s_kv._prefill_capacity())
        assert [r.request_id for r in ready] == ["run_dec"]
        plan = s_kv.schedule()
        assert plan.num_scheduled_tokens == {"run_dec": 1}
        assert "wait_big" not in alloc_calls
        s_kv.finish_requests(None, aborted())
    finally:
        pool.free_blocks(held)


def test_loop_model_runner_update_requests_explicit_positions_without_uva():
    pytest.importorskip("vllm")
    import numpy as np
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
    span = LoopSpan("r1", 4, 4, depth=0, prefill=True, explicit_position=True, fused_loops=4)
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


def test_ouro_coalescing_ignores_finishing_and_fused_prefill_peers(batch_scheduler_factory):
    from tests.plugin._scheduler_helpers import CORE, aborted, request, seed

    # Case A: finishing peer at max_tokens must not stall ready decodes.
    s_fin = batch_scheduler_factory(ouro=True, tokens=16, slots=4, fuse_ouro_prefill=True)
    seed(s_fin, "dec_ready", CORE, depth=0, decode=True, max_tokens=4)
    fin = seed(s_fin, "dec_finishing", CORE, depth=0, decode=True, max_tokens=2)
    fin.num_in_flight_spans = 1
    next(iter(fin.spans.values())).next_op = None
    fin.request.num_output_placeholders = 1

    ready_fin = s_fin._collect_ready_work(False, s_fin._prefill_capacity())
    assert s_fin._should_wait_to_coalesce_ouro_decode(ready_fin) is False
    plan_fin = s_fin.schedule()
    assert plan_fin.num_scheduled_tokens == {"dec_ready": 1}
    s_fin.finish_requests(None, aborted())

    # Case B: in-flight fused prefill peer must not stall ready decodes.
    s_pre = batch_scheduler_factory(ouro=True, tokens=16, slots=4, fuse_ouro_prefill=True)
    seed(s_pre, "dec_ready", CORE, depth=0, decode=True, max_tokens=4)
    pre_req = request("pre_inflight", prompt=[1] * 4, max_tokens=4)
    s_pre.add_request(pre_req)
    pre_state = s_pre._request_states["pre_inflight"]
    work = s_pre._reserve_span(pre_state, 4, [], allow_preemption=False)
    assert work is not None and work.prefill is True
    pre_state.num_in_flight_spans = 1
    work.next_op = None

    ready_pre = s_pre._collect_ready_work(False, s_pre._prefill_capacity())
    assert s_pre._should_wait_to_coalesce_ouro_decode(ready_pre) is False
    plan_pre = s_pre.schedule()
    assert plan_pre.num_scheduled_tokens == {"dec_ready": 1}


def test_ouro_fused_prefill_to_decode_lookahead(scheduler_factory):
    from tests.plugin._scheduler_helpers import aborted, complete, request

    # 1. Finishing fused prefill with max_tokens > 1 yields an immediate decode lookahead span.
    sched = scheduler_factory(
        ouro=True,
        async_scheduling=True,
        fuse_ouro_prefill=True,
        prefill_window=64,
    )
    sched.add_request(request("req1", loops=3, prompt=[1, 2, 3, 4], max_tokens=3))
    plan_pre = sched.schedule()
    assert len(plan_pre.spans) == 1
    assert (
        plan_pre.spans[0].prefill,
        plan_pre.spans[0].fused_loops,
        plan_pre.spans[0].sample,
    ) == (True, 4, True)

    plan_dec1 = sched.schedule()
    assert len(plan_dec1.spans) == 1
    sp_dec1 = plan_dec1.spans[0]
    assert (
        sp_dec1.request_id,
        sp_dec1.token_start,
        sp_dec1.token_count,
        sp_dec1.prefill,
        sp_dec1.fused_loops,
        sp_dec1.sample,
    ) == ("req1", 4, 1, False, 3, True)
    assert plan_dec1.scheduled_cached_reqs.req_ids == ["req1"]
    assert plan_dec1.scheduled_cached_reqs.num_computed_tokens == [4]
    assert sched._request_states["req1"].spans[4].awaiting_commit_at == 0

    complete(sched, plan_pre)
    assert sched._request_states["req1"].spans[4].awaiting_commit_at is None
    complete(sched, plan_dec1)
    sched.finish_requests(None, aborted())

    # 2. Finishing fused prefill with max_tokens == 1 does NOT schedule a lookahead decode span.
    sched.add_request(request("req_max1", prompt=[1, 2, 3, 4], max_tokens=1))
    plan_max1 = sched.schedule()
    assert len(plan_max1.spans) == 1
    assert sched.schedule().total_num_scheduled_tokens == 0
    complete(sched, plan_max1)
    assert not sched.has_request("req_max1")

    # 3. EOS committed from the fused prefill releases cleanly after lookahead decode completes.
    sched.add_request(request("req_eos", prompt=[1, 2, 3, 4], max_tokens=4, stop_token_ids=[99]))
    p_eos_pre = sched.schedule()
    p_eos_dec = sched.schedule()
    assert len(p_eos_dec.spans) == 1
    complete(sched, p_eos_pre, token=99)
    assert sched.has_request("req_eos")
    complete(sched, p_eos_dec, token=99)
    assert not sched.has_request("req_eos")

    # 4. With fuse_ouro_prefill=False, prefill-to-decode lookahead remains disabled.
    sched_no_fuse = scheduler_factory(
        ouro=True,
        async_scheduling=True,
        fuse_ouro_prefill=False,
        prefill_window=64,
    )
    sched_no_fuse.add_request(request("req_nf", prompt=[1, 2, 3, 4], max_tokens=3))
    p_nf = sched_no_fuse.schedule()
    for _ in range(3):
        p_nf = sched_no_fuse.schedule()
        assert len(p_nf.spans) == 1
    assert p_nf.spans[0].depth == 3 and p_nf.spans[0].prefill is True
    assert sched_no_fuse.schedule().total_num_scheduled_tokens == 0
    sched_no_fuse.finish_requests(None, aborted())


def test_ouro_uniform_decode_fast_path(monkeypatch, batch_scheduler_factory):
    from vllm.v1.request import RequestStatus

    from tests.plugin._scheduler_helpers import aborted, request
    from vllm_rlt.core import scheduler as sched_mod
    from vllm_rlt.core.scheduling_policy import ScheduleOp

    def _add_ready_ouro_decode(sched, name, *, max_tokens=8):
        req = request(name, prompt=[1, 2], max_tokens=max_tokens)
        req.arrival_time = len(sched._request_states)
        sched.add_request(req)
        st = sched._request_states[name]
        work = sched._reserve_span(st, 2, [], allow_preemption=False)
        assert work is not None
        req.append_output_token_ids(11)
        req.num_computed_tokens = req.num_prompt_tokens
        req.status = RequestStatus.RUNNING
        st.new_block_ids = None
        del st.spans[0]
        sched._num_active_prefill_spans -= 1
        return st

    # 1. Partial uniform decode hits _uniform_batch_op -> CORE_BEST_EFFORT without LoopBatchBuilder.
    sched = batch_scheduler_factory(ouro=True, tokens=64, slots=4, prefill_window=256)
    for idx in range(2):
        _add_ready_ouro_decode(sched, f"dec_{idx}")

    monkeypatch.setattr(
        sched_mod,
        "LoopBatchBuilder",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("LoopBatchBuilder should be bypassed")
        ),
    )
    plan_partial = sched.schedule()
    assert len(plan_partial.spans) == 2
    assert sched.last_selected_op is ScheduleOp.CORE_BEST_EFFORT
    assert all(sp.fused_loops == 4 and not sp.prefill for sp in plan_partial.spans)

    # 2. Full uniform decode (len == max_num_seqs) selects SAME_DEPTH_CORE_FULL on fast path.
    sched_full = batch_scheduler_factory(ouro=True, tokens=64, slots=2, prefill_window=256)
    for idx in range(2):
        _add_ready_ouro_decode(sched_full, f"full_{idx}")

    plan_full = sched_full.schedule()
    assert len(plan_full.spans) == 2
    assert sched_full.last_selected_op is ScheduleOp.SAME_DEPTH_CORE_FULL

    # 3. Partial KV reservation failure yields CORE_BEST_EFFORT; total failure falls back to retry.
    sched_kv = batch_scheduler_factory(ouro=True, tokens=64, slots=2, prefill_window=256)
    for idx in range(2):
        _add_ready_ouro_decode(sched_kv, f"kv_{idx}")

    ready_kv = sched_kv._collect_ready_work(False, sched_kv._prefill_capacity())
    assert sched_kv._uniform_batch_op(ready_kv) is ScheduleOp.SAME_DEPTH_CORE_FULL

    orig_reserve = sched_kv._reserve_span
    calls = {"n": 0}

    def fail_second(state, budget, selected, *, allow_preemption=True):
        calls["n"] += 1
        if calls["n"] == 2:
            return None
        return orig_reserve(state, budget, selected, allow_preemption=allow_preemption)

    monkeypatch.setattr(sched_kv, "_reserve_span", fail_second)
    plan_half = sched_kv.schedule()
    assert len(plan_half.spans) == 1
    assert sched_kv.last_selected_op is ScheduleOp.CORE_BEST_EFFORT

    # Restore and test mixed batch (decode + prefill) returning None from _uniform_batch_op.
    monkeypatch.undo()
    sched.finish_requests(None, aborted())
    sched_mix = batch_scheduler_factory(ouro=True, tokens=64, slots=4, prefill_window=256)
    _add_ready_ouro_decode(sched_mix, "d0")
    sched_mix.add_request(request("p0", prompt=[3, 4], max_tokens=8))
    ready_mix = sched_mix._collect_ready_work(False, sched_mix._prefill_capacity())
    assert sched_mix._uniform_batch_op(ready_mix) is None

    # Total KV reservation failure under fast path invokes _retry_blocked_entries cleanly.
    sched_fail = batch_scheduler_factory(ouro=True, tokens=64, slots=2, prefill_window=256)
    _add_ready_ouro_decode(sched_fail, "f0")
    _add_ready_ouro_decode(sched_fail, "f1")

    retry_seen = []
    monkeypatch.setattr(sched_fail, "_reserve_span", lambda *a, **kw: None)
    monkeypatch.setattr(
        sched_fail,
        "_retry_blocked_entries",
        lambda failed: retry_seen.extend(failed) or ([], None, set()),
    )
    empty_plan = sched_fail.schedule()
    assert empty_plan.op is None
    assert {item.request_id for item in retry_seen} == {"f0", "f1"}
    sched_full.finish_requests(None, aborted())
    sched_mix.finish_requests(None, aborted())
    sched_fail.finish_requests(None, aborted())


def test_cuda_ouro_preserves_unfused_per_pass_scheduling_and_runner_behavior(
    monkeypatch, scheduler_factory
):
    pytest.importorskip("vllm")
    import vllm.platforms
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.outputs import ModelRunnerOutput

    from tests.plugin._scheduler_helpers import aborted, complete, request
    from vllm_rlt.core.loop_types import LoopOp
    from vllm_rlt.models import ouro as ouro_mod
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    monkeypatch.setattr(vllm.platforms.current_platform, "device_type", "cuda")

    sched = scheduler_factory(
        ouro=True,
        async_scheduling=True,
        npu_ouro=None,
        fuse_ouro_prefill=None,
        adaptive_lookahead=None,
    )
    assert not sched.npu_fused_ouro
    assert not sched.fuse_ouro_prefill
    assert not sched.async_adaptive_lookahead
    req = request("cuda_r", max_tokens=4)
    sched.add_request(req)
    for depth in range(4):
        plan = sched.schedule()
        assert plan.op is LoopOp.CORE
        assert plan.spans[0].depth == depth and plan.spans[0].fused_loops == 1
        complete(sched, plan)

    # Decode on CUDA runs 4 separate passes without NPU prefill-to-decode lookahead.
    d0 = sched.schedule()
    assert d0.spans[0].depth == 0 and d0.spans[0].fused_loops == 1
    assert sched.schedule().spans[0].depth == 1
    assert sched._get_pending_span_for_lookahead(sched._request_states["cuda_r"]) is None
    sched.finish_requests(None, aborted())

    # On NPU, production defaults auto-enable npu_fused_ouro, fuse_ouro_prefill, and
    # async_adaptive_lookahead, while async adaptive fused decode guards prefix publication.
    monkeypatch.setattr(vllm.platforms.current_platform, "device_type", "npu")
    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    npu_sched = scheduler_factory(
        ouro=True,
        prefix=True,
        async_scheduling=True,
        npu_ouro=None,
        fuse_ouro_prefill=None,
        adaptive_lookahead=None,
        prefill_window=64,
    )
    assert npu_sched.npu_fused_ouro
    assert npu_sched.fuse_ouro_prefill
    assert npu_sched.async_adaptive_lookahead

    adap = request("npu_adap", prompt=[1, 2, 3], threshold=0.5, max_tokens=4, block_hasher=hasher)
    npu_sched.add_request(adap)
    complete(npu_sched, npu_sched.schedule())
    adap_dec = npu_sched.schedule()
    assert adap_dec.spans[0].check_exit and adap_dec.spans[0].fused_loops == 4
    npu_sched.update_from_output(
        adap_dec, ModelRunnerOutput(req_ids=["npu_adap"], sampled_token_ids=[[42]])
    )
    assert npu_sched._request_states["npu_adap"].has_shallow_decode is True
    npu_sched.finish_requests(["npu_adap"], aborted())

    full = request("npu_full", prompt=[1, 2, 3], max_tokens=4, block_hasher=hasher)
    npu_sched.add_request(full)
    complete(npu_sched, npu_sched.schedule())
    full_dec = npu_sched.schedule()
    assert not full_dec.spans[0].check_exit and full_dec.spans[0].fused_loops == 4
    complete(npu_sched, full_dec)
    assert npu_sched._request_states["npu_full"].has_shallow_decode is False
    npu_sched.finish_requests(None, aborted())

    monkeypatch.setattr(vllm.platforms.current_platform, "device_type", "cuda")

    # Model state and forward stay on the upstream CUDA path.
    assert ouro_mod.LoopOuroForCausalLM.get_model_state_cls() is ouro_mod._OuroModelState
    hidden = torch.zeros((2, 4))
    seen_pass = []
    model = object.__new__(ouro_mod.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=4)
    model.model = SimpleNamespace(embed_input_ids=lambda ids: hidden)
    monkeypatch.setattr(
        model,
        "_forward_npu",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("CUDA must not enter _forward_npu")),
    )
    monkeypatch.setattr(
        model,
        "_run_pass",
        lambda pos, h, depth, *, capture_kv=False: (
            seen_pass.append((depth, capture_kv)) or (h + 1.0, [])
        ),
    )
    from vllm_rlt.core.loop_types import LoopSpan

    step = LoopExecution(
        LoopOp.CORE,
        (
            LoopSpan("cuda_a", 4, 1, 0, last_core=True, sample=True),
            LoopSpan("cuda_b", 5, 1, 0, last_core=True, sample=True),
        ),
        {},
        {},
    )
    step.ordered_spans = step.spans
    ctx = loop_execution.set(step)
    try:
        out = model.forward(torch.tensor([1, 2]), torch.tensor([4, 5]))
    finally:
        loop_execution.reset(ctx)
    assert seen_pass == [(0, False)]
    assert out.shape == (2, 4)


def test_loop_input_builder_supports_layout_skips_npu():
    pytest.importorskip("vllm")
    from vllm_rlt.core.loop_types import LoopSpan
    from vllm_rlt.worker.input_batch import LoopInputBuilder

    builder = LoopInputBuilder()
    spans = (LoopSpan("r1", 0, 4, depth=0, prefill=True, last_core=True, sample=True),)

    def make_runner(dev_type):
        return SimpleNamespace(
            device=SimpleNamespace(type=dev_type),
            _decode_pipeline=False,
            model=SimpleNamespace(rlt_core_samples=True, rlt_core_fast_path=True),
            pcp_manager=None,
            dcp_size=1,
            ubatch_runner=None,
            speculator=None,
        )

    assert builder.supports_layout(make_runner("npu"), spans) is False
    assert builder.supports_layout(make_runner("cuda"), spans) is True


def test_loop_npu_model_runner_mro_and_graph_manager(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.worker.model_runner import LoopModelRunner
    from vllm_rlt.worker.npu_graph import LoopAscendGraphManager

    class FakeNPUModelRunner(GPUModelRunner):
        pass

    class FakeNPUWorker:
        pass

    monkeypatch.setitem(sys.modules, "vllm_ascend", ModuleType("vllm_ascend"))
    ascend_cfg = ModuleType("vllm_ascend.ascend_config")
    ascend_cfg.get_ascend_config = lambda: None
    monkeypatch.setitem(sys.modules, "vllm_ascend.ascend_config", ascend_cfg)
    worker_pkg = ModuleType("vllm_ascend.worker")
    worker_pkg.worker = ModuleType("vllm_ascend.worker.worker")
    worker_pkg.worker.NPUWorker = FakeNPUWorker
    v2_mod = ModuleType("vllm_ascend.worker.v2")
    v2_runner_mod = ModuleType("vllm_ascend.worker.v2.model_runner")
    v2_runner_mod.NPUModelRunner = FakeNPUModelRunner
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker", worker_pkg)
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.worker", worker_pkg.worker)
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.v2", v2_mod)
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.v2.model_runner", v2_runner_mod)
    sys.modules.pop("vllm_rlt.worker.npu_model_runner", None)
    sys.modules.pop("vllm_rlt.worker.npu_worker", None)

    from vllm_rlt.worker.npu_model_runner import LoopNPUModelRunner

    mro = LoopNPUModelRunner.mro()
    assert mro.index(LoopModelRunner) < mro.index(FakeNPUModelRunner) < mro.index(GPUModelRunner)

    monkeypatch.setattr(torch, "npu", SimpleNamespace(Stream=lambda: "npu_stream"), raising=False)
    runner = object.__new__(LoopNPUModelRunner)
    runner.update_stream = None
    cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=(1, 2),
            cudagraph_capture_sizes=None,
            max_decode_cudagraph_capture_requests=None,
            max_decode_cudagraph_capture_tokens=None,
            max_cudagraph_capture_size=2,
            prefill_cudagraph_capture_token_sizes=(),
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=8),
    )
    assert runner._make_loop_graph_manager(cfg, None) is None
    assert runner._make_loop_graph_manager(cfg, CUDAGraphMode.NONE) is None
    assert runner._make_loop_graph_manager(cfg, CUDAGraphMode.PIECEWISE) is None
    mgr = runner._make_loop_graph_manager(cfg, CUDAGraphMode.FULL_DECODE_ONLY)
    assert isinstance(mgr, LoopAscendGraphManager)
    assert runner.update_stream == "npu_stream"


def _make_ouro_adaptive_backfill_harness(
    monkeypatch, *, num_layers: int = 2, total_ut_steps: int = 4
):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.models import ouro
    from vllm_rlt.worker.loop_execution import LoopExecution

    model = ouro.LoopOuroForCausalLM.__new__(ouro.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=total_ut_steps)
    model.rlt_can_replay_decode_graph = lambda step: True

    layers = []
    for layer_idx in range(num_layers):
        pass_caches = [
            SimpleNamespace(
                layer_name=f"layer.{layer_idx}.pass.{depth}",
                num_kv_heads=1,
                head_size=4,
                head_size_v=4,
            )
            for depth in range(1, total_ut_steps)
        ]
        layers.append(SimpleNamespace(pass_caches=pass_caches))
    model.model = SimpleNamespace(layers=layers)

    batch_size = 4
    static_k = torch.empty((num_layers, batch_size, 4), dtype=torch.float32)
    static_v = torch.empty((num_layers, batch_size, 4), dtype=torch.float32)

    slot_tensor = torch.tensor([10, 20, 30, -1], dtype=torch.long)
    ctx_slots = {cache.layer_name: slot_tensor for layer in layers for cache in layer.pass_caches}
    ctx = SimpleNamespace(slot_mapping=ctx_slots, attn_metadata={})
    monkeypatch.setattr(ouro, "get_forward_context", lambda: ctx)

    writes: list[tuple[str, list[int], torch.Tensor, torch.Tensor]] = []

    def record_kv_update(key, value, layer_name):
        active_slots = ctx.slot_mapping[layer_name].clone()
        writes.append((layer_name, active_slots.tolist(), key.clone(), value.clone()))

    monkeypatch.setattr(ouro, "unified_kv_cache_update", record_kv_update)

    spans = (
        LoopSpan("a", 0, 1, depth=0, exit_threshold=0.5, min_loops=1),
        LoopSpan("b", 0, 1, depth=0, exit_threshold=0.5, min_loops=1),
        LoopSpan("c", 0, 1, depth=0, exit_threshold=0.5, min_loops=1),
    )

    class FakeGraphs:
        def __init__(self, hazards_by_depth: dict[int, list[float]]):
            self.hazards_by_depth = hazards_by_depth

        def has_graph(self, depth: int, bs: int) -> bool:
            return bs == batch_size and 0 <= depth < total_ut_steps

        def has_backfill_graphs(self, depth: int, bs: int) -> bool:
            return False

        def _fill_depth(self, depth: int):
            base = float((depth + 1) * 100)
            for layer_idx in range(num_layers):
                for row_idx in range(batch_size):
                    static_k[layer_idx, row_idx].fill_(base + layer_idx * 10 + row_idx)
                    static_v[layer_idx, row_idx].fill_(base + 1000 + layer_idx * 10 + row_idx)
            out = torch.full((batch_size, 4), float(depth + 1), dtype=torch.float32)
            gate = torch.tensor(self.hazards_by_depth[depth], dtype=torch.float32)
            return out, static_k, static_v, gate

        def replay_depth0(self, bs: int, attn_metadata):
            assert bs == batch_size
            return self._fill_depth(0)

        def replay(self, depth: int, bs: int, hidden, attn_metadata, resolved_tasks=None):
            assert bs == batch_size
            return self._fill_depth(depth)

    def make_step(graphs):
        step = LoopExecution(LoopOp.CORE, spans, {}, {})
        step.ordered_spans = spans
        step.cudagraph_manager = graphs
        step.cudagraph_mode_override = CUDAGraphMode.FULL
        return step

    return model, slot_tensor, writes, FakeGraphs, make_step


def test_ouro_adaptive_fused_graph_preserves_kv_for_eager_backfill(monkeypatch):
    pytest.importorskip("vllm")
    model, slot_tensor, writes, FakeGraphs, make_step = _make_ouro_adaptive_backfill_harness(
        monkeypatch
    )
    graphs = FakeGraphs(
        {
            0: [0.9, 0.0, 0.0, 0.0],  # Row a exits at depth 0 -> backfill depths 1, 2, 3
            1: [0.0, 0.0, 0.0, 0.0],
            2: [0.0, 0.9, 0.0, 0.0],  # Row b exits at depth 2 -> backfill depth 3
            3: [0.0, 0.0, 0.0, 0.0],  # Row c finishes depth 3 -> no backfill
        }
    )
    step = make_step(graphs)
    out = model._forward_adaptive_fused(
        step,
        torch.zeros(4, dtype=torch.long),
        torch.zeros(4, dtype=torch.long),
        fused_loops=4,
        num_real=3,
        batch_size=4,
    )

    assert out.shape == (4, 4)
    assert step.exit_depths == {"a": 0, "b": 2, "c": 3}
    assert slot_tensor.tolist() == [10, 20, 30, -1]
    assert len(writes) == 8

    # First 6 writes: depth 0 backfill for row a across target depths 1, 2, 3 and 2 layers.
    expected_d0 = [
        (f"layer.{layer_idx}.pass.{target_depth}", layer_idx)
        for target_depth in (1, 2, 3)
        for layer_idx in (0, 1)
    ]
    for write, (expected_name, layer_idx) in zip(writes[:6], expected_d0, strict=True):
        layer_name, active_slots, key, value = write
        assert layer_name == expected_name
        assert active_slots == [10, -1, -1, -1]
        assert key[0, 0, 0].item() == pytest.approx(100.0 + layer_idx * 10)
        assert value[0, 0, 0].item() == pytest.approx(1100.0 + layer_idx * 10)

    # Last 2 writes: depth 2 backfill for row b across target depth 3 and 2 layers.
    for write, layer_idx in zip(writes[6:], (0, 1), strict=True):
        layer_name, active_slots, key, value = write
        assert layer_name == f"layer.{layer_idx}.pass.3"
        assert active_slots == [-1, 20, -1, -1]
        assert key[1, 0, 0].item() == pytest.approx(300.0 + layer_idx * 10 + 1)
        assert value[1, 0, 0].item() == pytest.approx(1300.0 + layer_idx * 10 + 1)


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

    # Capture stopped at 4: 5 must return None even though 6 was planned.
    npu_mgr.full_decode_sizes = (1, 2, 4)
    npu_mgr.warmed_up = True
    assert get_padded_size((1, 2, 4), 3) == 4
    assert npu_mgr.padded_decode_size(5) is None
    cuda_mgr.full_decode_sizes = (1, 2, 4)
    assert cuda_mgr.padded_decode_size(5) is None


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
        # Simulate another component clearing self.attn_metadata before next depth.
        state.attn_metadata = None
        meta1 = state.prepare_attn(batch, CUDAGraphMode.NONE, tables, slots, [], None)
        assert meta1 is meta0
        assert state.attn_metadata is meta0
        assert build_calls == [CUDAGraphMode.FULL]

        # Capture bypasses the prepared metadata cache.
        cap_meta = state.prepare_attn(
            batch, CUDAGraphMode.FULL, tables, slots, [], None, for_capture=True
        )
        assert cap_meta == {"mode": CUDAGraphMode.FULL, "n": 2}
        assert state.attn_metadata is cap_meta
    finally:
        loop_execution.reset(tok)


def test_input_builder_shared_helpers():
    pytest.importorskip("vllm")
    import numpy as np
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.worker.input_batch import LoopInputBuilder, _graph_descriptor
    from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch

    eager_desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, 4, 4)
    full_desc = _graph_descriptor(eager_desc, CUDAGraphMode.FULL, 4)
    assert (
        full_desc.cg_mode,
        full_desc.num_tokens,
        full_desc.num_reqs,
        full_desc.uniform_token_count,
        full_desc.max_query_len,
    ) == (CUDAGraphMode.FULL, 4, 4, 1, 1)

    verify_desc = _graph_descriptor(eager_desc, CUDAGraphMode.FULL, 8, query_width=2)
    assert (verify_desc.num_tokens, verify_desc.num_reqs, verify_desc.uniform_token_count) == (
        8,
        4,
        2,
    )

    pw_desc = _graph_descriptor(full_desc, CUDAGraphMode.PIECEWISE, 8)
    assert (
        pw_desc.cg_mode,
        pw_desc.num_tokens,
        pw_desc.num_reqs,
        pw_desc.uniform_token_count,
        pw_desc.max_query_len,
    ) == (CUDAGraphMode.PIECEWISE, 8, None, None, None)

    builder = LoopInputBuilder()
    runner = SimpleNamespace(
        req_states=SimpleNamespace(num_computed_tokens_np=np.array([10, 20], dtype=np.int32))
    )
    batch_state = SimpleNamespace(
        req_ids=["b", "a"], idx_mapping_np=np.array([1, 0], dtype=np.intp)
    )
    by_id = {"a": LoopSpan("a", 10, 1, 0), "b": LoopSpan("b", 20, 1, 0)}
    keys = builder._build_input_row_keys(runner, batch_state, by_id, (1, 1), (False, False))
    assert keys == (("b", 1, 20, 1, False), ("a", 0, 10, 1, False))

    step = LoopExecution(LoopOp.CORE, (by_id["a"], by_id["b"]), {}, {})
    prepared = PreparedBatch(keys, full_desc, SimpleNamespace(req_ids=["b", "a"]))
    reused = builder._reuse_prepared_batch(step, prepared)
    assert reused is prepared.input_batch
    assert step.prepared_batch is prepared
    assert tuple(s.request_id for s in step.ordered_spans) == ("b", "a")


def test_ouro_adaptive_fused_partial_loops_eager_backfill(monkeypatch):
    pytest.importorskip("vllm")
    model, slot_tensor, writes, FakeGraphs, make_step = _make_ouro_adaptive_backfill_harness(
        monkeypatch
    )
    graphs = FakeGraphs(
        {
            0: [0.9, 0.0, 0.0, 0.0],  # Row a exits at depth 0 -> backfill depths 1, 2, 3 (6 writes)
            1: [0.0, 0.0, 0.0, 0.0],  # fused_loops=2 ends here -> b, c backfill depths 2, 3 (4)
        }
    )
    step = make_step(graphs)
    model._forward_adaptive_fused(
        step,
        torch.zeros(4, dtype=torch.long),
        torch.zeros(4, dtype=torch.long),
        fused_loops=2,
        num_real=3,
        batch_size=4,
    )

    assert step.exit_depths == {"a": 0, "b": 1, "c": 1}
    assert slot_tensor.tolist() == [10, 20, 30, -1]
    assert len(writes) == 10
    expected_tail = [
        (f"layer.{layer_idx}.pass.{target_depth}", layer_idx)
        for target_depth in (2, 3)
        for layer_idx in (0, 1)
    ]
    for write, (expected_name, layer_idx) in zip(writes[6:], expected_tail, strict=True):
        layer_name, active_slots, key, value = write
        assert layer_name == expected_name
        assert active_slots == [-1, 20, 30, -1]
        assert key[1, 0, 0].item() == pytest.approx(200.0 + layer_idx * 10 + 1)
        assert key[2, 0, 0].item() == pytest.approx(200.0 + layer_idx * 10 + 2)
        assert value[1, 0, 0].item() == pytest.approx(1200.0 + layer_idx * 10 + 1)
        assert value[2, 0, 0].item() == pytest.approx(1200.0 + layer_idx * 10 + 2)


def _make_ascend_warmup_harness(monkeypatch, *, sizes=(1, 2, 4), num_loops=3):
    from contextlib import nullcontext

    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.models import ouro as ouro_mod
    from vllm_rlt.worker import npu_graph

    extra_ctx = SimpleNamespace(capturing=False)
    events: list[tuple] = []

    class FakeUpdatableGraph:
        def __init__(self):
            self.kind = "updatable"

    class FakeNPUGraph:
        def __init__(self):
            self.kind = "npu"

    fake_npu = SimpleNamespace(
        graph_pool_handle=lambda: "pool",
        synchronize=lambda: events.append(("sync",)),
        graph=lambda graph, pool=None: nullcontext(),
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

        def _run_all_passes_static(self, input_ids, positions):
            events.append(("fused", input_ids.shape[0], extra_ctx.capturing))
            return torch.zeros((input_ids.shape[0], 4), dtype=torch.float32)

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


def test_ascend_warmup_cleanup_scopes_and_profile_only(monkeypatch):
    pytest.importorskip("vllm")

    # 1. Backfill stream limit preserves forward graphs & publishes batch_size.
    mgr, runner, model, layout, extra_ctx, events = _make_ascend_warmup_harness(
        monkeypatch, sizes=(1, 2), num_loops=3
    )

    from vllm_rlt.models import ouro as ouro_mod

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
    assert set(mgr.fused_graphs) == {1, 2}
    assert (2, 1) in mgr.graphs and (2, 2) in mgr.graphs
    # Last depth (depth=2) leaves k_out/v_out/gate_out disabled.
    assert mgr.graphs[(2, 1)].k_out is None and mgr.graphs[(2, 1)].gate_out is None
    assert mgr.graphs[(0, 1)].k_out is not None and mgr.graphs[(0, 1)].gate_out is not None
    # Backfill graphs kept for batch_size=1, cleaned up for batch_size=2.
    assert mgr.has_backfill_graphs(0, 1) is True
    assert mgr.has_backfill_graphs(0, 2) is False

    # 2. Forward stream limit cleans up partial batch_size=2 & stops before batch_size=4.
    mgr2, runner2, model2, layout2, extra_ctx2, events2 = _make_ascend_warmup_harness(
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
    assert mgr2.padded_decode_size(2) is None
    assert 2 not in mgr2.fused_graphs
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
    assert 2 not in mgr3.fused_graphs
    assert mgr3.full_decode_sizes == ()

    # 4. profile_only captures only [max, min] temporarily and does not publish warmed_up.
    mgr4, runner4, _, layout4, _, events4 = _make_ascend_warmup_harness(
        monkeypatch, sizes=(1, 2, 4), num_loops=2
    )
    mgr4.warmup(runner4, layout4, profile_only=True)
    assert mgr4.warmed_up is False
    assert mgr4.full_decode_sizes == ()
    assert set(mgr4.fused_graphs) == {4, 1}
    assert any(e[0] == "backfill_kv" for e in events4)
