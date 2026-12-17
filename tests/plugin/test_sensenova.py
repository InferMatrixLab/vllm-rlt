"""CPU coverage for the SenseNova checkpoint and split execution contracts."""

import json
from math import log
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution


@pytest.fixture
def checkpoint_config():
    return {
        "model_type": "sensenova_loop",
        "architectures": ["SenseNovaLoopForConditionalGeneration"],
        "auto_map": {"AutoConfig": "modeling_sensenova_loop.SenseNovaLoopConfig"},
        "loop_settings": {"start": 4, "end": 28, "eval_count": 2, "counts": [2]},
        "mhc": {"start": 4, "end": 28, "streams": 2, "iterations": 20, "fixed_identity": False},
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 32,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 8,
        },
    }


def test_checkpoint_registration_and_layer_visits(checkpoint_config, tmp_path, monkeypatch):
    pytest.importorskip("vllm")
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.transformers_utils.config import _CONFIG_REGISTRY, get_config

    from vllm_rlt.plugin import register

    # Limit registry changes to this test, including lazy model class entries.
    monkeypatch.setattr(ModelRegistry, "models", ModelRegistry.models.copy())
    monkeypatch.setattr(CONFIG_MAPPING, "_extra_content", CONFIG_MAPPING._extra_content.copy())
    monkeypatch.setattr("vllm_rlt.compat.request_patch.replace_request_class", lambda: None)
    monkeypatch.setitem(_CONFIG_REGISTRY, "sensenova_loop", None)
    monkeypatch.setitem(MODELS_CONFIG_MAP, "SenseNovaLoopForConditionalGeneration", None)
    register()
    (tmp_path / "config.json").write_text(json.dumps(checkpoint_config))
    config = get_config(tmp_path, trust_remote_code=False)
    text = config.get_text_config()
    assert text.sensenova_layer_visits == (*range(28), *range(4, 28), *range(28, 32))
    assert text.num_hidden_layers == 56
    assert text.layer_types.count("linear_attention") == 42
    assert text.layer_types.count("full_attention") == 14
    assert LoopLayout.from_model_config(SimpleNamespace(hf_config=config, hf_text_config=text)) == (
        LoopLayout(2, True, True, False, supports_adaptive_prefill=True)
    )
    assert type(config).from_dict(config.to_dict()).get_text_config().num_hidden_layers == 56
    info = ModelRegistry._try_inspect_model_cls(checkpoint_config["architectures"][0])
    assert info.is_text_generation_model and info.is_hybrid and not info.supports_multimodal


@pytest.mark.parametrize(
    ("field", "updates"),
    [("loop_settings", {"counts": [1, 2]}), ("mhc", {"start": 3})],
)
def test_rejects_variable_depth_and_mhc_across_phases(checkpoint_config, field, updates):
    pytest.importorskip("vllm")
    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    checkpoint_config[field].update(updates)
    with pytest.raises(ValueError, match="SenseNova"):
        SenseNovaLoopConfig.from_dict(checkpoint_config).get_text_config()


def test_mhc_routes_and_merges_bf16_with_fp32_parameters():
    pytest.importorskip("vllm")
    from vllm_rlt.models.sensenova.model import _MHCRouter

    with torch.inference_mode():
        router = _MHCRouter(3, {"streams": 2, "iterations": 20, "fixed_identity": False})
        router.weight.zero_()
        router.bias.zero_()
        router.bias[4:].copy_(torch.tensor([log(3), 0.0, 0.0, log(3)]))
        residual = torch.arange(12, dtype=torch.bfloat16).reshape(2, 2, 3)
        branch, post, mix = router(residual)
        assert router.weight.dtype == router.bias.dtype == torch.float32
        assert branch.dtype == torch.bfloat16
        torch.testing.assert_close(branch, residual.mean(-2))
        torch.testing.assert_close(
            mix, torch.tensor([[0.75, 0.25], [0.25, 0.75]]).expand(2, -1, -1)
        )
        expected = 0.75 * residual + 0.25 * residual.flip(-2) + branch[:, None]
        torch.testing.assert_close(router.merge(residual, branch, post, mix), expected)


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", (1, 33))
def test_cuda_mhc_matches_torch_reference(tokens):
    pytest.importorskip("vllm")
    from vllm_rlt.models.sensenova.model import _MHCRouter

    with torch.inference_mode():
        rng = torch.Generator().manual_seed(0)
        router = _MHCRouter(128, {"streams": 2, "iterations": 20, "fixed_identity": False})
        router.weight.copy_(torch.randn(router.weight.shape, generator=rng) * 0.1)
        router.bias.copy_(torch.randn(router.bias.shape, generator=rng))
        residual = torch.randn((tokens, 2, 128), generator=rng).bfloat16()
        expected = router(residual)
        branch, post, mix = router.cuda()(residual.cuda())
        torch.testing.assert_close(branch.cpu(), expected[0])
        torch.testing.assert_close(post.cpu(), expected[1], atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(mix.cpu(), expected[2], atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(
            router.merge(residual.cuda(), branch, post, mix).cpu(),
            router.merge(residual, *expected),
            atol=0.02,
            rtol=0.02,
        )


def test_hybrid_metadata_reused_only_for_matching_prepared_inputs(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    from vllm_rlt.models.sensenova.model_state import SenseNovaModelState
    from vllm_rlt.worker.loop_execution import PreparedBatch

    calls = []

    def build(_state, batch, mode, tables, slots, groups, config, *, for_capture, **kwargs):
        result = {"tables": tables, "for_capture": for_capture}
        calls.append(result)
        return result

    monkeypatch.setattr(MambaHybridModelState, "prepare_attn", build)
    state = object.__new__(SenseNovaModelState)
    state._packed_cache_checked = True
    mode = CUDAGraphMode.NONE
    batch, tables, slots, new_tables = object(), object(), object(), object()
    step = LoopExecution(LoopOp.PRELUDE, (), {}, {})
    step.prepared_batch = PreparedBatch((), SimpleNamespace(cg_mode=mode), batch, (tables, slots))
    token = loop_execution.set(step)
    try:
        first = state.prepare_attn(batch, mode, tables, slots, (), None)
        assert state.prepare_attn(batch, mode, tables, slots, (), None) is first
        step.prepared_batch.graph_cache = object()
        assert state.prepare_attn(batch, mode, new_tables, slots, (), None) is not first
        assert step.prepared_batch.attn_metadata is None
        assert step.prepared_batch.graph_cache is None
        assert state.prepare_attn(batch, mode, tables, slots, (), None) is not first
        capture = state.prepare_attn(batch, mode, tables, slots, (), None, for_capture=True)
        assert capture["for_capture"] is True
        assert step.prepared_batch.attn_metadata is None
        assert len(calls) == 4
    finally:
        loop_execution.reset(token)


def test_sensenova_decode_graph_requires_exact_batch_size():
    pytest.importorskip("vllm")
    from vllm_rlt.models.sensenova.graph import SenseNovaGraphCapture
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

    graphs = object.__new__(LoopCudaGraphManager)
    graphs.full_decode_sizes = (1, 2, 4)
    assert graphs.get_padded_num_reqs(3) == 4
    graphs.supports_decode_padding = SenseNovaGraphCapture([]).supports_decode_padding
    assert graphs.get_padded_num_reqs(3) is None
    assert graphs.get_padded_num_reqs(4) == 4


def test_graph_reuses_only_triton_builder_scratch():
    pytest.importorskip("vllm")
    from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadataBuilder

    from vllm_rlt.models.sensenova.graph import SenseNovaGraphCapture

    def builder_with_scratch(builder):
        builder.softmax_segm_output = torch.empty(4)
        builder.softmax_segm_max = torch.empty(4)
        builder.softmax_segm_expsum = torch.empty(4)
        return builder

    triton_builder = builder_with_scratch(object.__new__(TritonAttentionMetadataBuilder))
    other_builder = builder_with_scratch(SimpleNamespace())
    groups = [
        [SimpleNamespace(get_metadata_builder=lambda: triton_builder)],
        [SimpleNamespace(get_metadata_builder=lambda: other_builder)],
    ]
    assert SenseNovaGraphCapture(groups).persistent_metadata_storage() == {
        tensor.untyped_storage().data_ptr() for tensor in vars(triton_builder).values()
    }


@pytest.mark.parametrize("async_scheduling", (False, True))
def test_full_forward_respects_fixed_depth_and_chunk_boundaries(
    checkpoint_config, scheduler_factory, async_scheduling
):
    from vllm_rlt.core.scheduling_policy import ScheduleOp
    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    scheduler = scheduler_factory(
        async_scheduling,
        sensenova_config=SenseNovaLoopConfig.from_dict(checkpoint_config),
        long_prefill_token_threshold=4,
        additional_config={"rlt_sensenova_full_forward": True},
    )
    assert scheduler.layout.num_loops == 2
    assert scheduler.layout.has_prelude and scheduler.layout.has_coda
    assert scheduler.layout.dispatch_count == 1
    assert scheduler._schedule_ops == (
        ScheduleOp.AGING_SUBMIT,
        ScheduleOp.SAME_DEPTH_CORE_FULL,
        ScheduleOp.CROSS_DEPTH_CORE_FULL,
        ScheduleOp.CORE_BEST_EFFORT,
    )
    assert scheduler.layout.first_op is LoopOp.CORE
    for depth in (1, 3):
        scheduler.add_request(request(f"unsupported-{depth}", loops=depth))
    rejected = scheduler._rejected_outputs_by_client[0]
    assert [out.request_id for out in rejected] == ["unsupported-1", "unsupported-3"]
    assert all(out.error.code == "validation_error" for out in rejected)
    scheduler.add_request(request("explicit", loops=2, prompt=[1] * 9, max_tokens=2))
    scheduler.add_request(request("default", prompt=[2] * 9, max_tokens=2))
    recurrent = scheduler._kv_cache_manager.coordinator.single_type_managers[1]
    blocks = {}
    for start, count, sample in ((0, 4, False), (4, 4, False), (8, 1, True), (9, 1, True)):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE
        assert {span.request_id for span in plan.spans} == {"explicit", "default"}
        for span in plan.spans:
            assert span.last_core and span.depth == 1
            assert (span.token_start, span.token_count, span.sample) == (start, count, sample)
            (block,) = recurrent.req_to_blocks[span.request_id]
            assert block == blocks.setdefault(span.request_id, block)
        assert blocks["explicit"] != blocks["default"]
        complete(scheduler, plan)
    assert not recurrent.req_to_blocks
    assert scheduler.get_num_unfinished_requests() == 0


@pytest.mark.parametrize("abort", (False, True))
def test_full_forward_overlapping_chunks_keep_hybrid_cache_until_completion(
    checkpoint_config, scheduler_factory, abort
):
    from vllm.v1.request import RequestStatus

    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    scheduler = scheduler_factory(
        True,
        sensenova_config=SenseNovaLoopConfig.from_dict(checkpoint_config),
        prefill_lookahead=True,
        max_num_batched_tokens=8,
        additional_config={"rlt_sensenova_full_forward": True},
    )
    req = request("r", prompt=[1] * 17, max_tokens=2)
    scheduler.add_request(req)
    kv = scheduler._kv_cache_manager
    first = scheduler.schedule()
    second = scheduler.schedule()
    assert first.spans[0].token_start == 0
    assert second.spans[0].token_start == 8
    assert second.scheduled_cached_reqs.num_computed_tokens == [8]
    assert not second.spans[0].explicit_position
    assert not first.spans[0].sample and not second.spans[0].sample
    assert req.num_computed_tokens == 0
    reserved = kv.get_block_ids("r")
    assert all(reserved)
    if abort:
        scheduler.finish_requests("r", RequestStatus.FINISHED_ABORTED)
    assert not complete(scheduler, first)
    assert kv.get_block_ids("r") == reserved
    if abort:
        assert not complete(scheduler, second)
    else:
        last = scheduler.schedule()
        assert last.spans[0].token_start == 16 and last.spans[0].sample
        assert not complete(scheduler, second)
        decode = scheduler.schedule()
        assert decode.spans[0].token_start == 17 and decode.spans[0].sample
        assert complete(scheduler, last, 7)[0].outputs[0].new_token_ids == [7]
        assert complete(scheduler, decode, 8)[0].outputs[0].new_token_ids == [8]
    assert not scheduler.has_request("r")
    assert not any(kv.get_block_ids("r"))


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_full_forward_prefill_uses_live_request_share(
    scheduler_factory, checkpoint_config, adaptive, async_scheduling
):
    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    scheduler = scheduler_factory(
        async_scheduling,
        sensenova_config=SenseNovaLoopConfig.from_dict(checkpoint_config),
        max_num_batched_tokens=12,
        long_prefill_token_threshold=4,
        long_prefill_token_threshold_adaptive=adaptive,
        additional_config={"rlt_sensenova_full_forward": True},
    )
    scheduler.add_request(request("long", prompt=[1] * 41, max_tokens=1))
    first = scheduler.schedule()
    assert [(s.token_start, s.token_count) for s in first.spans] == [(0, 12)]
    complete(scheduler, first)
    scheduler.add_request(request("short", prompt=[2] * 3, max_tokens=1))
    shared = scheduler.schedule()
    size = 6 if adaptive else 4
    assert {s.request_id: s.token_count for s in shared.spans} == {"long": size, "short": 3}
    complete(scheduler, shared)
    sole = scheduler.schedule()
    assert [(s.token_start, s.token_count) for s in sole.spans] == [(12 + size, 12)]


def test_cancelled_prefill_keeps_kv_but_releases_budget_share(scheduler_factory, checkpoint_config):
    from vllm.v1.request import RequestStatus

    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    scheduler = scheduler_factory(
        True,
        sensenova_config=SenseNovaLoopConfig.from_dict(checkpoint_config),
        max_num_batched_tokens=8,
        long_prefill_token_threshold=4,
        long_prefill_token_threshold_adaptive=True,
        prefill_lookahead=True,
        additional_config={"rlt_sensenova_full_forward": True},
    )
    for name in ("abort", "keep"):
        scheduler.add_request(request(name, prompt=[1] * 16, max_tokens=1))
    first = scheduler.schedule()
    assert [s.token_count for s in first.spans] == [4, 4]
    kv = scheduler._kv_cache_manager
    blocks = kv.get_block_ids("abort")
    scheduler.finish_requests("abort", RequestStatus.FINISHED_ABORTED)
    second = scheduler.schedule()
    assert [(s.request_id, s.token_start, s.token_count) for s in second.spans] == [("keep", 4, 8)]
    assert all(blocks) and kv.get_block_ids("abort") == blocks
    assert not complete(scheduler, first)
    assert not any(kv.get_block_ids("abort"))
    assert not complete(scheduler, second)
    last = scheduler.schedule()
    assert [(s.token_start, s.token_count, s.sample) for s in last.spans] == [(12, 4, True)]
    complete(scheduler, last)
    assert not scheduler.get_num_unfinished_requests()


@pytest.mark.parametrize("cdb", [False, True])
def test_staged_adaptive_prefill_respects_waiting_requests(
    scheduler_factory, checkpoint_config, cdb
):
    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    scheduler = scheduler_factory(
        sensenova_config=SenseNovaLoopConfig.from_dict(checkpoint_config),
        max_num_batched_tokens=12,
        max_num_seqs=1,
        long_prefill_token_threshold=2,
        long_prefill_token_threshold_adaptive=True,
        additional_config={"rlt_sensenova_cdb": cdb},
    )
    for name in ("first", "waiting"):
        scheduler.add_request(request(name, prompt=[1] * 19))
    plan = scheduler.schedule()
    assert plan.op is LoopOp.PRELUDE
    assert [(s.request_id, s.token_count) for s in plan.spans] == [("first", 6)]


def test_adaptive_prefill_respects_visit_window_on_replay(scheduler_factory, checkpoint_config):
    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    scheduler = scheduler_factory(
        sensenova_config=SenseNovaLoopConfig.from_dict(checkpoint_config),
        max_num_batched_tokens=16,
        long_prefill_token_threshold=4,
        long_prefill_token_threshold_adaptive=True,
        prefill_window=16,
        additional_config={"rlt_sensenova_full_forward": True},
    )
    scheduler.add_request(request("r", prompt=[1] * 25, max_tokens=1))
    first = scheduler.schedule()
    assert first.spans[0].token_count == 8
    complete(scheduler, first)
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    scheduler.add_request(request("s", prompt=[2] * 17, max_tokens=1))
    scheduler.add_request(request("t", prompt=[3] * 17, max_tokens=1))
    replay = scheduler.schedule()
    assert replay.spans[0].request_id == "r"
    assert (replay.spans[0].token_start, replay.spans[0].token_count) == (0, 5)
    assert replay.total_num_scheduled_tokens <= 8


@pytest.mark.parametrize("ouro", [False, True])
def test_adaptive_flag_preserves_other_layout_chunk_limits(scheduler_factory, ouro):
    scheduler = scheduler_factory(
        ouro=ouro,
        max_num_batched_tokens=16,
        long_prefill_token_threshold=4,
        long_prefill_token_threshold_adaptive=True,
    )
    scheduler.add_request(request("r", prompt=[1] * 23))
    assert scheduler.schedule().spans[0].token_count == 4


def test_full_forward_rejects_other_models(scheduler_factory):
    with pytest.raises(ValueError, match="requires SenseNova"):
        scheduler_factory(ouro=True, additional_config={"rlt_sensenova_full_forward": True})


@pytest.mark.parametrize("async_scheduling", (False, True))
def test_chunked_prefill_and_decode_keep_one_recurrent_state_per_request(
    checkpoint_config, scheduler_factory, async_scheduling
):
    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    config = SenseNovaLoopConfig.from_dict(checkpoint_config)
    scheduler = scheduler_factory(
        async_scheduling, sensenova_config=config, long_prefill_token_threshold=4
    )
    first = request("first", prompt=[1] * 9, max_tokens=2)
    second = request("second", prompt=[2] * 9, max_tokens=2)
    scheduler.add_request(first)
    scheduler.add_request(second)
    recurrent = scheduler._kv_cache_manager.coordinator.single_type_managers[1]
    original_blocks = {}
    phases = ((LoopOp.PRELUDE, 0), (LoopOp.CORE, 0), (LoopOp.CORE, 1), (LoopOp.CODA, 1))
    for start, count, sample in ((0, 4, False), (4, 4, False), (8, 1, True), (9, 1, True)):
        for op, depth in phases:
            plan = scheduler.schedule()
            assert plan.op is op and len(plan.spans) == 2
            if op is LoopOp.PRELUDE and start != 9:
                attention = scheduler._kv_cache_manager.coordinator.single_type_managers[0]
                new_attention_blocks = {
                    attention.req_to_blocks[span.request_id][-1].block_id for span in plan.spans
                }
                assert set(plan.new_block_ids_to_zero) == new_attention_blocks
            else:
                assert plan.new_block_ids_to_zero is None
            for span in plan.spans:
                assert (span.token_start, span.token_count, span.depth) == (start, count, depth)
                assert span.sample == (sample and op is LoopOp.CODA)
                (block,) = recurrent.req_to_blocks[span.request_id]
                assert block == original_blocks.setdefault(span.request_id, block)
            assert original_blocks["first"] != original_blocks["second"]
            complete(scheduler, plan)
    assert not recurrent.req_to_blocks


def test_split_forward_reorders_request_state_and_loads_shared_weights(
    checkpoint_config, monkeypatch
):
    pytest.importorskip("vllm")
    from vllm_rlt.models.sensenova import model as sensenova
    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    class DecoderLayer(nn.Module):
        def __init__(self, vllm_config, layer_type, prefix, physical_index):
            super().__init__()
            self.register_parameter("weight", nn.Parameter(torch.zeros(())))
            self.cache_name = prefix
            self.visit = int(prefix.rsplit(".", 1)[1])

        def forward(self, hidden, residual, positions, groups=()):
            hidden = hidden if residual is None else hidden + residual
            return hidden + self.weight + self.visit, positions[:, None].float()

    class Norm(nn.Module):
        def __init__(self, hidden_size, eps):
            super().__init__()

        def forward(self, hidden, residual):
            return hidden + residual, residual

    monkeypatch.setattr(sensenova, "_SenseNovaDecoderLayer", DecoderLayer)
    monkeypatch.setattr(sensenova, "VocabParallelEmbedding", nn.Embedding)
    monkeypatch.setattr(sensenova, "ParallelLMHead", nn.Embedding)
    monkeypatch.setattr(sensenova, "Qwen3_5RMSNorm", Norm)
    monkeypatch.setattr(sensenova, "LogitsProcessor", lambda _: nn.Identity())
    checkpoint_config["text_config"].update(hidden_size=2, vocab_size=16)
    config = SenseNovaLoopConfig.from_dict(checkpoint_config)
    model = sensenova.LoopSenseNovaForConditionalGeneration(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(hf_config=config, hf_text_config=config.get_text_config())
        )
    )
    layers = model.model.layers
    assert layers[4].weight is layers[28].weight
    assert layers[4].cache_name != layers[28].cache_name
    loaded = model.load_weights(
        iter((f"model.language_model.layers.{i}.weight", torch.tensor(float(i))) for i in range(32))
    )
    assert len(loaded) == 32
    assert layers[28].weight.item() == 4
    assert layers[52].weight.item() == 28

    tokens = torch.tensor([2, 3, 4])
    positions = torch.tensor([0, 7, 8])
    a = LoopSpan("a", 0, 1, 0, prefill=True)
    b = LoopSpan("b", 7, 2, 0, prefill=True)
    states = {}

    def run(op, spans, order, *, graphs=None, prepared=None):
        step = LoopExecution(op, spans, states, {}, graphs)
        step.ordered_spans = spans
        step.prepared_batch = prepared
        step.is_uniform_decode = graphs is not None
        token = loop_execution.set(step)
        try:
            return model(tokens[order], positions[order])
        finally:
            loop_execution.reset(token)

    with torch.inference_mode():
        expected = model(tokens, positions)
        full = sensenova.LoopSenseNovaForConditionalGeneration(
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_config=config, hf_text_config=config.get_text_config()
                ),
                additional_config={"rlt_sensenova_full_forward": True},
            )
        )
        full.load_state_dict(model.state_dict())
        assert full.rlt_core_samples and not model.rlt_core_samples
        step = LoopExecution(LoopOp.CORE, (a, b), {}, {})
        context = loop_execution.set(step)
        try:
            torch.testing.assert_close(full(tokens, positions), expected)
            assert not step.states_by_request
        finally:
            loop_execution.reset(context)
        run(LoopOp.PRELUDE, (a, b), [0, 1, 2])
        run(LoopOp.CORE, (b, a), [1, 2, 0])
        run(LoopOp.CORE, (LoopSpan("a", 0, 1, 1), LoopSpan("b", 7, 2, 1)), [0, 1, 2])
        actual = run(LoopOp.CODA, (a, b), [0, 1, 2])
        torch.testing.assert_close(actual, expected)
        assert states == {"a": {}, "b": {}}

        # A stable batch should hand off the entire tensor. On turnover,
        # unpack by absolute token position before the next request ordering.
        from vllm_rlt.worker.loop_execution import PreparedBatch

        prepared = PreparedBatch((), SimpleNamespace(), SimpleNamespace())
        states.clear()
        run(LoopOp.PRELUDE, (a, b), [0, 1, 2], prepared=prepared)
        run(LoopOp.CORE, (a, b), [0, 1, 2], prepared=prepared)
        assert not states
        prepared.unpack_state()
        assert set(states["b"]) == {7}
        run(LoopOp.CORE, (LoopSpan("b", 7, 2, 1), LoopSpan("a", 0, 1, 1)), [1, 2, 0])
        actual = run(LoopOp.CODA, (a, b), [0, 1, 2])
        torch.testing.assert_close(actual, expected)

        class DecodeGraphs:
            full_decode_sizes = (1,)
            warming_up = False

            def __init__(self):
                self.outputs = {}

            def run(self, variant, step, compute, *inputs, **kwargs):
                assert inputs[kwargs["positions_index"]].ndim == 1
                outputs = compute(*inputs)
                buffers = self.outputs.setdefault(variant, tuple(t.clone() for t in outputs))
                for target, source in zip(buffers, outputs, strict=True):
                    target.copy_(source)
                return buffers, True

        graphs = DecodeGraphs()
        states.clear()
        # Two requests can reuse a phase's graph output before either one
        # consumes its saved state. They must retain independent activations.
        phases = ((LoopOp.PRELUDE, 0), (LoopOp.CORE, 0), (LoopOp.CORE, 1), (LoopOp.CODA, 1))
        for op, depth in phases:
            for index, name in enumerate(("a", "b")):
                span = LoopSpan(name, int(positions[index]), 1, depth)
                actual = run(op, (span,), [index], graphs=graphs)
                if op is LoopOp.CODA:
                    torch.testing.assert_close(actual, expected[index : index + 1])
        assert len(graphs.outputs) == 4
        assert states == {"a": {}, "b": {}}


def test_sensenova_capture_uses_mrope_positions():
    pytest.importorskip("vllm")
    from vllm_rlt.models.sensenova.graph import SenseNovaGraphCapture
    from vllm_rlt.worker.cuda_graph import LoopGraphCapture

    positions = torch.zeros(3, 4)
    runner = SimpleNamespace(
        input_buffers=SimpleNamespace(positions=torch.arange(8)),
        model_state=SimpleNamespace(prepare_dummy_inputs=lambda n, t: {"positions": positions}),
    )
    assert SenseNovaGraphCapture([]).capture_positions(runner, 4, 4) is positions
    torch.testing.assert_close(LoopGraphCapture().capture_positions(runner, 4, 4), torch.arange(4))


def test_cdb_requires_sensenova_and_staged_execution(scheduler_factory):
    from vllm_rlt.config import LoopRuntimeConfig

    options = {"rlt_sensenova_cdb": True}
    with pytest.raises(ValueError, match="mutually exclusive"):
        LoopRuntimeConfig.from_additional_config({**options, "rlt_sensenova_full_forward": True})
    with pytest.raises(ValueError, match="requires SenseNova"):
        scheduler_factory(ouro=True, additional_config=options)


@pytest.mark.parametrize("async_scheduling", (False, True))
def test_sensenova_cdb_overlaps_chunks_and_preserves_visits(
    checkpoint_config, scheduler_factory, async_scheduling
):
    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    scheduler = scheduler_factory(
        async_scheduling,
        sensenova_config=SenseNovaLoopConfig.from_dict(checkpoint_config),
        max_num_batched_tokens=8,
        long_prefill_token_threshold=4,
        additional_config={"rlt_sensenova_cdb": True},
    )
    scheduler.add_request(request("r", prompt=[1] * 17, max_tokens=2))
    visits = {}
    mixed = False
    for _ in range(40):
        if not scheduler.get_num_unfinished_requests():
            break
        plan = scheduler.schedule()
        if plan.op is LoopOp.CORE:
            mixed |= len({s.depth for s in plan.spans}) > 1
        for span in plan.spans:
            visits.setdefault(span.token_start, []).append((plan.op, span.depth))
            assert span.sample == (plan.op is LoopOp.CODA and span.token_start >= 16)
        complete(scheduler, plan)
    assert not scheduler.get_num_unfinished_requests()
    assert mixed
    phases = [(LoopOp.PRELUDE, 0), (LoopOp.CORE, 0), (LoopOp.CORE, 1), (LoopOp.CODA, 1)]
    assert visits == {i: phases for i in (0, 4, 8, 12, 16, 17)}
    assert not any(scheduler._kv_cache_manager.get_block_ids("r"))


def test_sensenova_cdb_slices_rows_and_tokens_by_visit():
    from vllm_rlt.models.sensenova.model_state import core_batch_slices

    spans = (LoopSpan("r", 4, 3, 0), LoopSpan("s", 0, 5, 0), LoopSpan("r", 0, 4, 1))
    assert list(core_batch_slices(spans)) == [
        (0, slice(0, 2), slice(0, 8), spans[:2]),
        (1, slice(2, 3), slice(8, 12), spans[2:]),
    ]
    with pytest.raises(ValueError, match="ordered by depth"):
        list(core_batch_slices(spans[::-1]))


def test_mixed_core_combines_prelude_and_completed_visit_residuals(monkeypatch):
    from vllm_rlt.models.sensenova import model as sensenova

    spans = (LoopSpan("r", 4, 2, 0), LoopSpan("r", 0, 4, 1))
    prelude = torch.ones(2, 3)
    previous = torch.full((4, 3), 5.0)
    states = {"r": {4: (prelude, 2 * prelude), 0: (previous, None)}}
    step = LoopExecution(LoopOp.CORE, spans, states, {})
    step.ordered_spans = spans
    step.compact_core = True
    positions = torch.arange(18).reshape(3, 6)
    slots = {"a": torch.arange(6), "b": torch.arange(6) + 7}
    context = SimpleNamespace(slot_mapping=slots)
    monkeypatch.setattr(sensenova, "get_forward_context", lambda: context)

    def first_layer(hidden, residual, pos, groups):
        assert residual is None
        assert pos is positions
        assert groups == ((first_layer, slice(0, 2)), (second_layer, slice(2, 6)))
        torch.testing.assert_close(context.slot_mapping["a"], slots["a"][:2])
        torch.testing.assert_close(context.slot_mapping["b"], slots["b"][2:])
        return hidden, None

    second_layer = object()
    model = object.__new__(sensenova.LoopSenseNovaForConditionalGeneration)
    nn.Module.__init__(model)
    model.full_forward = False
    model.core_start = 0
    model.core_size = 1
    model.core_cache_names = [{"a"}, {"b"}]
    model.model = SimpleNamespace(layers=[first_layer, second_layer])
    token = loop_execution.set(step)
    try:
        actual = model(None, positions)
    finally:
        loop_execution.reset(token)
    assert context.slot_mapping is slots
    torch.testing.assert_close(actual, torch.cat((3 * prelude, previous)))
    torch.testing.assert_close(states["r"][4][0], 3 * prelude)
    torch.testing.assert_close(states["r"][0][0], previous)


@pytest.mark.gpu
def test_packed_core_routes_attention_and_gdn_to_their_own_pass_pages():
    from dataclasses import dataclass

    from vllm_rlt.models.sensenova.cache import SenseNovaPackedCache

    @dataclass
    class Group:
        layer_names: list[str]
        kernel_block_size: int | None = None

    attn = torch.zeros((8, 2, 4), device="cuda")
    conv = torch.zeros((8, 3, 2), device="cuda")
    ssm = torch.zeros((8, 2, 2, 2), device="cuda")
    owners = [
        [(f"a{d}", SimpleNamespace(kv_cache=attn[d * 4 : d * 4 + 4])) for d in range(2)],
        [
            (f"g{d}", SimpleNamespace(kv_cache=(conv[d * 4 : d * 4 + 4], ssm[d * 4 : d * 4 + 4])))
            for d in range(2)
        ],
    ]
    cache_groups = [
        SimpleNamespace(layer_names=["a0", "a1"], block_size=4, uses_slot_mapping=True),
        SimpleNamespace(layer_names=["g0", "g1"], block_size=4, uses_slot_mapping=False),
    ]
    cache = SenseNovaPackedCache(
        owners,
        [[Group(group.layer_names)] for group in cache_groups],
        SimpleNamespace(kv_cache_groups=cache_groups),
    )
    # One request may appear twice, but each row has its own position and cache pass.
    spans = (LoopSpan("r", 2, 1, 1), LoopSpan("r", 6, 2, 0))
    batch = SimpleNamespace(
        num_reqs=2, num_tokens=3, query_start_loc=torch.tensor([0, 1, 3], device="cuda")
    )
    table = torch.tensor([[2, 0], [1, 3]], device="cuda", dtype=torch.int32)
    slots = torch.tensor([[10, 13, -1], [-1, -1, -1]], device="cuda")
    tables, mapped = cache.route(spans, batch, (table, table), slots)
    assert tables[0].tolist() == tables[1].tolist() == [[6, 0], [1, 3]]
    assert mapped[0].tolist() == [26, 13, -1]
    assert torch.equal(mapped[1], slots[1])
    for routed, original in zip(cache.layers["g0"], (conv, ssm), strict=True):
        routed[6].fill_(2)
        assert torch.all(original[6] == 2)
        assert torch.all(original[2] == 0)


@pytest.mark.parametrize("shape", [(5, 3), (5, 2, 3), (5, 2, 2, 3, 2)])
def test_hybrid_view_keeps_nonstandard_page_shapes_local(shape):
    from vllm_rlt.models.sensenova.cache import _hybrid_view
    from vllm_rlt.worker.kv_cache_view import _PagedView

    storage = torch.zeros((2, *shape))
    planes = (storage[1], storage[0])
    assert _PagedView.from_passes(planes) is None
    view = _hybrid_view(planes)
    assert view.first_pages == (5, 0)
    assert view.cache.shape == (10, *shape[1:])
    view.cache[6].fill_(1)
    assert torch.all(storage[1, 1] == 1)
    assert not torch.any(storage[0])
    assert _hybrid_view((storage[1], storage[0].clone())) is None


def test_sensenova_packed_core_requires_cdb():
    from vllm_rlt.config import LoopRuntimeConfig

    with pytest.raises(ValueError, match="requires SenseNova CDB"):
        LoopRuntimeConfig.from_additional_config({"rlt_sensenova_packed_core": True})
