from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_rlt.models.sensenova import SENSENOVA_ARCH

INKLING = SimpleNamespace(
    model_type="inkling2", num_loop_passes=3, loop_config={"is_varloop": True}
)
OURO = SimpleNamespace(model_type="ouro", total_ut_steps=4)
SENSENOVA = SimpleNamespace(model_type="sensenova_loop", sensenova_layer_visits=(0, 1, 1, 2))


def _config(text, batch_depth, *, optional_pools, async_scheduling=False):
    architecture = {
        "ouro": "OuroForCausalLM",
        "inkling2": "Inkling2LoopForConditionalGeneration",
        "sensenova_loop": SENSENOVA_ARCH,
    }[text.model_type]
    return Mock(
        model_config=Mock(
            architecture=architecture,
            hf_text_config=text,
            hf_config=SimpleNamespace(loop_settings={"eval_count": 2}),
            dtype=torch.float32,
            max_model_len=32,
            masked_token_ids=None,
            get_vocab_size=lambda: 128,
            get_inputs_embeds_size=lambda: 8,
            is_encoder_decoder=False,
            supports_multimodal_inputs=False,
            runner_type="generate",
            enable_return_routed_experts=False,
            enable_prompt_embeds=optional_pools,
            uses_mrope=optional_pools,
            mrope_num_dims=3,
            multimodal_config=None,
            logits_processors=(
                (
                    "vllm.model_executor.models.unlimited_ocr2:PageCountGuardLogitsProcessor",
                    "vllm.model_executor.models.ming_v3_asr_logits_processor:"
                    "NoRepeatNGramLogitsProcessor",
                )
                if optional_pools
                else ()
            ),
            enable_trace_replay=optional_pools,
        ),
        parallel_config=Mock(
            world_size=1,
            data_parallel_size=1,
            pipeline_parallel_size=1,
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
            use_ubatching=False,
            enable_eplb=False,
            enable_batch_sharded_sampling=False,
        ),
        scheduler_config=Mock(
            max_num_seqs=64, max_num_batched_tokens=128, async_scheduling=async_scheduling
        ),
        cache_config=Mock(cache_dtype="auto", kv_sharing_fast_prefill=False),
        compilation_config=Mock(static_forward_context={}),
        max_concurrent_batches=batch_depth,
        num_speculative_tokens=0,
        num_spec_tokens_for_verification=0,
        num_prefill_lookahead_tokens=0,
        lora_config=None,
        kv_transfer_config=None,
        speculative_config=None,
        reasoning_config=(
            SimpleNamespace(
                reasoning_start_token_ids=[1],
                natural_reasoning_end_token_ids=[2],
                reasoning_end_token_ids=[3],
            )
            if optional_pools
            else None
        ),
        watermark_config=Mock() if optional_pools else None,
        additional_config={},
    )


def _patch_cpu_runner(monkeypatch, buffer_utils, model_runner):
    # Use MRv2's actual constructors and storage shapes on its pageable CPU path.
    monkeypatch.setattr(buffer_utils, "is_uva_available", lambda: False)
    monkeypatch.setattr(buffer_utils, "is_pin_memory_available", lambda: False)
    monkeypatch.setattr(model_runner.current_platform, "device_type", "cpu")
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(
        model_runner, "get_pp_group", lambda: Mock(is_first_rank=True, is_last_rank=True)
    )
    monkeypatch.setattr(
        model_runner, "DeviceMemoryProfiler", lambda: nullcontext(Mock(consumed_memory=0))
    )
    monkeypatch.setattr(model_runner, "get_model_loader", Mock())
    monkeypatch.setattr(model_runner, "log_layer_backends", Mock())
    monkeypatch.setattr(model_runner, "create_offloader", Mock())
    monkeypatch.setattr(model_runner, "set_offloader", Mock())
    monkeypatch.setattr(model_runner, "get_offloader", Mock())
    monkeypatch.setattr(model_runner, "create_watermarker", Mock())
    monkeypatch.setattr(model_runner, "init_attn_backend", Mock(return_value=([], Mock(), [])))
    monkeypatch.setattr(model_runner, "init_kv_cache", Mock(return_value={}))
    monkeypatch.setattr(model_runner, "ModelCudaGraphManager", Mock())


@pytest.mark.parametrize(
    ("text", "batch_depth", "capacity", "groups", "optional_pools"),
    [
        (INKLING, 2, 10, 12, False),
        (OURO, 2, 8, 1, True),
        (OURO, 1, 8, 1, False),
        (INKLING, 4, 20, 12, False),
        (SENSENOVA, 2, 8, 2, False),
    ],
    ids=[
        "inkling-wave1",
        "ouro-optional-pools",
        "sync-floor",
        "async-depth-four",
        "sensenova-async",
    ],
)
def test_runner_allocates_every_uva_slot(
    monkeypatch, text, batch_depth, capacity, groups, optional_pools
):
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu import buffer_utils, model_runner
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_rlt.worker.model_runner import LoopModelRunner

    _patch_cpu_runner(monkeypatch, buffer_utils, model_runner)

    pools, writers = [], []

    def track(cls, created):
        init = cls.__init__

        def record(self, *args, **kwargs):
            init(self, *args, **kwargs)
            created.append(self)

        monkeypatch.setattr(cls, "__init__", record)

    track(buffer_utils.UvaBufferPool, pools)
    track(buffer_utils.StagedWriteTensor, writers)
    # A native runner may own a different default before *each* phase.
    monkeypatch.setattr(buffer_utils, "_DEFAULT_MAX_CONCURRENCY", 3)
    config = _config(
        text,
        batch_depth,
        optional_pools=optional_pools,
        async_scheduling=text is SENSENOVA,
    )
    runner = LoopModelRunner(config, torch.device("cpu"), graph_mode=None)
    assert runner._uva_capacity == capacity
    position_pools = 2 if runner._prefill_pipeline or text is SENSENOVA else 0
    assert len(pools) == 14 + position_pools
    assert buffer_utils._DEFAULT_MAX_CONCURRENCY == 3

    model = torch.nn.Module()
    model.get_model_state_cls = lambda: DefaultModelState
    model.supports_mrope = True
    model.get_mrope_input_positions = Mock()
    buffer_utils.set_default_max_concurrency(4)
    runner.load_model(model=model)
    assert buffer_utils._DEFAULT_MAX_CONCURRENCY == 4
    # Normal sampler has 43 pools. Extras cover prompt embeds, M-RoPE,
    # trace replay, reasoning budget, watermarking and the pinned custom processors.
    sampler_and_state = 43 + (3 + 5 + 5 + 1 + 1 + 9 if optional_pools else 0)
    # MRv2 0.36 also stages grammar row indices and bitmask words through UVA.
    grammar_pools = (
        2
        if isinstance(runner.structured_outputs_worker.logits_indices, buffer_utils.UvaBufferPool)
        else 0
    )
    before_kv = len(pools)
    assert before_kv == 14 + position_pools + sampler_and_state + grammar_pools

    group = SimpleNamespace(
        block_size=16,
        uses_slot_mapping=True,
        dcp_sharded=True,
        sliding_window_reach=0,
        block_table_width=lambda *_: 2,
        kv_cache_specs={},
    )
    buffer_utils.set_default_max_concurrency(5)
    runner.initialize_kv_cache(SimpleNamespace(kv_cache_groups=[group] * groups), is_profiling=True)
    assert buffer_utils._DEFAULT_MAX_CONCURRENCY == 5
    assert config.max_concurrent_batches == batch_depth
    assert len(pools) - before_kv == 4 * groups + 1 + (5 if groups > 1 else 0)
    assert len(writers) == 3 + 7 + groups + (4 if optional_pools else 0)
    for writer in writers:
        assert writer.max_concurrency == capacity
    for pool in pools:
        assert pool.max_concurrency == len(pool._uva_bufs) == capacity
    if groups == 12:
        # Wave 1 dimensions. Only the staging slots grow with ring depth.
        grammar_bytes = 20 if grammar_pools else 0
        assert sum(pool._uva_bufs[0].cpu.nbytes for pool in pools) == 37_724 + grammar_bytes


def test_overlapping_model_loads_keep_their_own_uva_default(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu import buffer_utils, model_runner

    from vllm_rlt.worker.model_runner import LoopModelRunner

    monkeypatch.setattr(buffer_utils, "is_uva_available", lambda: False)
    monkeypatch.setattr(buffer_utils, "is_pin_memory_available", lambda: False)
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    monkeypatch.setattr(buffer_utils, "_DEFAULT_MAX_CONCURRENCY", 3)
    loading = Barrier(3, timeout=5)
    proceed = Event()

    def load_model(self):
        loading.wait()
        assert proceed.wait(timeout=5)
        return buffer_utils.UvaBufferPool(1, torch.int32).max_concurrency

    monkeypatch.setattr(model_runner.GPUModelRunner, "load_model", load_model)

    def load(capacity):
        runner = object.__new__(LoopModelRunner)
        runner._uva_capacity = capacity
        return runner.load_model()

    with ThreadPoolExecutor(max_workers=2) as workers:
        inkling = workers.submit(load, 10)
        ouro = workers.submit(load, 8)
        try:
            loading.wait()
            model_runner.set_default_max_concurrency(6)
            assert buffer_utils.UvaBufferPool(1, torch.int32).max_concurrency == 6
        finally:
            proceed.set()
        assert (inkling.result(), ouro.result()) == (10, 8)
    assert buffer_utils._DEFAULT_MAX_CONCURRENCY == 6

    def fail_during_allocation(self):
        buffer_utils.StagedWriteTensor(1, torch.complex64, torch.device("cpu"))

    monkeypatch.setattr(model_runner.GPUModelRunner, "load_model", fail_during_allocation)
    with pytest.raises(ValueError, match="Unsupported dtype"):
        load(10)
    assert buffer_utils.UvaBufferPool(1, torch.int32).max_concurrency == 6


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_runner_allocates_position_pools_for_async_prefill_lookahead(monkeypatch, async_scheduling):
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu import buffer_utils, model_runner

    from vllm_rlt.worker.model_runner import LoopModelRunner

    _patch_cpu_runner(monkeypatch, buffer_utils, model_runner)
    shared_coda = SimpleNamespace(
        model_type="inkling2",
        num_loop_passes=3,
        loop_config={"is_varloop": True},
        loop_share_cache=True,
    )
    runner = LoopModelRunner(
        _config(shared_coda, 2, optional_pools=False, async_scheduling=async_scheduling),
        torch.device("cpu"),
        graph_mode=None,
    )
    assert not runner._prefill_pipeline
    assert hasattr(runner, "_loop_position_slots") is async_scheduling
    assert hasattr(runner, "_loop_positions") is async_scheduling


def test_runner_update_requests_writes_explicit_position_pools(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu import buffer_utils, model_runner

    from vllm_rlt.worker.loop_execution import loop_execution
    from vllm_rlt.worker.model_runner import LoopModelRunner

    _patch_cpu_runner(monkeypatch, buffer_utils, model_runner)
    monkeypatch.setattr(model_runner.GPUModelRunner, "update_requests", lambda self, output: None)
    shared_coda = SimpleNamespace(
        model_type="inkling2",
        num_loop_passes=3,
        loop_config={"is_varloop": True},
        loop_share_cache=True,
    )
    runner = LoopModelRunner(
        _config(shared_coda, 2, optional_pools=False, async_scheduling=True),
        torch.device("cpu"),
        graph_mode=None,
    )
    runner.req_states = SimpleNamespace(
        req_id_to_index={"r0": 1},
        num_computed_tokens_np=[0, 0],
        num_computed_prefill_tokens=[0, 0],
        prefill_len=SimpleNamespace(np=[0, 8]),
        num_computed_tokens=SimpleNamespace(gpu=torch.zeros(4, dtype=torch.int32)),
    )
    step = SimpleNamespace(
        explicit_positions=True,
        spans=[
            SimpleNamespace(request_id="r0", token_start=4),
            SimpleNamespace(request_id="r0", token_start=6),
        ],
    )
    token = loop_execution.set(step)
    try:
        runner.update_requests(Mock())
    finally:
        loop_execution.reset(token)

    assert runner.req_states.num_computed_tokens_np[1] == 4
    assert runner.req_states.num_computed_prefill_tokens[1] == 4
    assert int(runner.req_states.num_computed_tokens.gpu[1]) == 4


@pytest.mark.parametrize(
    ("tp", "world", "dp", "ep", "expect_uva", "expect_coda_moe"),
    [
        (1, 1, 1, False, True, True),
        (4, 4, 1, False, True, False),
        (4, 4, 1, True, True, False),
        (2, 2, 2, True, False, False),
        (2, 4, 1, False, False, False),
    ],
    ids=["single-gpu", "tp4", "tp4-ep4", "dp2-tp2", "pp2-tp2"],
)
def test_early_uva_release_tp_decoupled_from_coda_tail_moe(
    monkeypatch, tp, world, dp, ep, expect_uva, expect_coda_moe
):
    pytest.importorskip("vllm")
    from vllm import envs

    from vllm_rlt.config import LoopRuntimeConfig
    from vllm_rlt.worker.model_runner import LoopModelRunner

    monkeypatch.setattr(envs, "VLLM_MOE_SKIP_PADDING", True)
    config = _config(INKLING, 2, optional_pools=False, async_scheduling=True)
    config.parallel_config.tensor_parallel_size = tp
    config.parallel_config.world_size = world
    config.parallel_config.data_parallel_size = dp
    config.parallel_config.enable_expert_parallel = ep
    config.cache_config.enable_prefix_caching = False

    runner = object.__new__(LoopModelRunner)
    runner.parallel_config = config.parallel_config
    runner.model_config = config.model_config
    options = LoopRuntimeConfig.from_additional_config({})

    assert runner._use_early_uva_release(config, options) is expect_uva
    assert runner._use_coda_tail_moe(config, options) is expect_coda_moe


def test_submit_forward_installs_early_uva_release_only_on_prelude_and_core(monkeypatch):
    pytest.importorskip("vllm")
    from collections import deque

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.core.loop_types import LoopOp
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution
    from vllm_rlt.worker.model_runner import LoopModelRunner

    seen: list[tuple[LoopOp, object]] = []

    def _fake_super_execute(self, _output, *_args, **_kwargs):
        step = loop_execution.get()
        assert step is not None
        seen.append((step.op, step.release_uva_inputs))
        return None

    monkeypatch.setattr(GPUModelRunner, "execute_model", _fake_super_execute)

    runner = object.__new__(LoopModelRunner)
    runner._uva_capacity = 4
    runner._uva_pending_events = deque()
    runner._uva_current_event = None
    runner._uva_current_event_recorded = False
    runner._early_uva_release = True
    runner.ubatch_runner = None
    runner.model = SimpleNamespace(rlt_core_samples=False)
    runner.main_stream = object()
    runner._make_device_event = lambda: SimpleNamespace(
        record=lambda _s: None, synchronize=lambda: None
    )

    for op in (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CODA):
        step = LoopExecution(op, (), {}, {}, None)
        tok = loop_execution.set(step)
        try:
            runner._submit_forward(SimpleNamespace())
        finally:
            loop_execution.reset(tok)

    assert seen[0] == (LoopOp.PRELUDE, runner._record_uva_completion)
    assert seen[1] == (LoopOp.CORE, runner._record_uva_completion)
    assert seen[2] == (LoopOp.CODA, None)


def test_model_state_mixins_share_uva_release_and_cached_attn() -> None:
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.core.loop_types import LoopOp
    from vllm_rlt.models.arloop.model_state import LoopARLoopModelState
    from vllm_rlt.models.glm_loop.model_state import LoopGlmModelState
    from vllm_rlt.models.inkling2.model_state import LoopInklingModelState
    from vllm_rlt.models.looped_qwen35.model_state import LoopQwen3_5ModelState
    from vllm_rlt.worker.loop_execution import (
        CachedAttnMetadataMixin,
        EarlyUvaReleaseMixin,
        LoopExecution,
        PreparedBatch,
        loop_execution,
    )

    assert issubclass(LoopGlmModelState, (EarlyUvaReleaseMixin, CachedAttnMetadataMixin))
    assert issubclass(LoopQwen3_5ModelState, (EarlyUvaReleaseMixin, CachedAttnMetadataMixin))
    assert issubclass(LoopInklingModelState, EarlyUvaReleaseMixin)
    assert not issubclass(LoopInklingModelState, CachedAttnMetadataMixin)
    assert issubclass(LoopARLoopModelState, CachedAttnMetadataMixin)
    assert not issubclass(LoopARLoopModelState, EarlyUvaReleaseMixin)

    events: list[str] = []

    class _Base:
        def prepare_inputs(self, input_batch, req_states):
            events.append("super_inputs")
            return {"positions": input_batch}

        def prepare_attn(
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
            events.append(f"super_attn:{cudagraph_mode.name}")
            return {"mode": cudagraph_mode}

    class _Combined(EarlyUvaReleaseMixin, CachedAttnMetadataMixin, _Base):
        pass

    state = _Combined()
    batch, tables, slots = object(), (object(),), object()
    step = LoopExecution(LoopOp.PRELUDE, (), {}, {}, None)
    step.release_uva_inputs = lambda: events.append("release_uva")
    step.prepared_batch = PreparedBatch(
        row_keys=(),
        descriptor=SimpleNamespace(cg_mode=CUDAGraphMode.FULL),
        input_batch=batch,
        attn_inputs=(tables, slots),
    )

    tok = loop_execution.set(step)
    try:
        out = state.prepare_inputs(batch, None)
        assert out == {"positions": batch}
        assert step.release_uva_inputs is None
        # Second call does not fire UVA release again.
        state.prepare_inputs(batch, None)

        first = state.prepare_attn(batch, CUDAGraphMode.FULL, tables, slots, [], None)
        second = state.prepare_attn(batch, CUDAGraphMode.FULL, tables, slots, [], None)
        assert first is second
    finally:
        loop_execution.reset(tok)

    assert events == ["super_inputs", "release_uva", "super_inputs", "super_attn:FULL"]
