from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

INKLING = SimpleNamespace(
    model_type="inkling2", num_loop_passes=3, loop_config={"is_varloop": True}
)
OURO = SimpleNamespace(model_type="ouro", total_ut_steps=4)
SENSENOVA = SimpleNamespace(model_type="sensenova_loop", sensenova_layer_visits=(0, 1, 1, 2))


def _config(text, batch_depth, *, optional_pools, async_scheduling=False):
    return Mock(
        model_config=Mock(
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
    ("text", "batch_depth", "capacity", "groups", "optional_pools", "full_forward"),
    [
        (INKLING, 2, 10, 12, False, False),
        (OURO, 2, 8, 1, True, False),
        (OURO, 1, 8, 1, False, False),
        (INKLING, 4, 20, 12, False, False),
        (SENSENOVA, 2, 8, 2, False, False),
        (SENSENOVA, 2, 2, 2, False, True),
    ],
    ids=[
        "inkling-wave1",
        "ouro-optional-pools",
        "sync-floor",
        "async-depth-four",
        "sensenova-async",
        "sensenova-full-forward",
    ],
)
def test_runner_allocates_every_uva_slot(
    monkeypatch, text, batch_depth, capacity, groups, optional_pools, full_forward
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
    if full_forward:
        config.additional_config = {"rlt_sensenova_full_forward": True}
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
    before_kv = len(pools)
    assert before_kv == 14 + position_pools + sampler_and_state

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
        assert sum(pool._uva_bufs[0].cpu.nbytes for pool in pools) == 37_724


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
