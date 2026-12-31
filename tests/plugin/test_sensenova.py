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


@pytest.mark.parametrize("trust_remote_code", [False, True])
@pytest.mark.parametrize(
    "architecture", ["SenseNovaLoopForConditionalGeneration", "Qwen3_5LoopForConditionalGeneration"]
)
def test_checkpoint_registration_and_layer_visits(
    sensenova_checkpoint, tmp_path, monkeypatch, trust_remote_code, architecture
):
    pytest.importorskip("vllm")
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.transformers_utils.config import get_config

    from vllm_rlt.plugin import register

    # Limit registry changes to this test, including lazy model class entries.
    monkeypatch.setattr(ModelRegistry, "models", ModelRegistry.models.copy())
    monkeypatch.setattr(CONFIG_MAPPING, "_extra_content", CONFIG_MAPPING._extra_content.copy())
    monkeypatch.setattr("vllm_rlt.compat.request_patch.replace_request_class", lambda: None)
    monkeypatch.setattr("vllm_rlt.compat.output_patch.patch_output_processor", lambda: None)
    monkeypatch.setitem(MODELS_CONFIG_MAP, "SenseNovaLoopForConditionalGeneration", None)
    monkeypatch.setitem(MODELS_CONFIG_MAP, "Qwen3_5LoopForConditionalGeneration", None)
    monkeypatch.setitem(MODELS_CONFIG_MAP, "SenseNovaLoopVLForConditionalGeneration", None)
    register()
    sensenova_checkpoint["architectures"] = [architecture]
    (tmp_path / "config.json").write_text(json.dumps(sensenova_checkpoint))
    config = get_config(tmp_path, trust_remote_code=trust_remote_code)
    text = config.get_text_config()
    assert text.sensenova_layer_visits == (*range(28), *range(4, 28), *range(28, 32))
    assert text.num_hidden_layers == 56
    assert text.layer_types.count("linear_attention") == 42
    assert text.layer_types.count("full_attention") == 14
    model_config = SimpleNamespace(
        architecture=config.architectures[0], hf_config=config, hf_text_config=text
    )
    assert LoopLayout.from_model_config(model_config) == LoopLayout(
        2,
        True,
        True,
        False,
        prefer_running_core=True,
        supports_prefill_wavefront=True,
    )
    assert type(config).from_dict(config.to_dict()).get_text_config().num_hidden_layers == 56
    info = ModelRegistry._try_inspect_model_cls(sensenova_checkpoint["architectures"][0])
    assert info.is_text_generation_model and info.is_hybrid and not info.supports_multimodal
    vision = ModelRegistry._try_inspect_model_cls("SenseNovaLoopVLForConditionalGeneration")
    assert vision.is_hybrid and vision.supports_multimodal and vision.is_text_generation_model


def test_awq_embedding_dequantizes_selected_rows():
    pytest.importorskip("vllm")
    from vllm_rlt.models.sensenova.awq import SenseNovaAWQEmbedding

    layer = nn.Module()
    layer.embedding_dim = 32
    layer.params_dtype = torch.bfloat16
    method = SenseNovaAWQEmbedding(group_size=4)
    method.create_weights(layer, 32, [3], 32, 3, layer.params_dtype)

    codes = (torch.arange(96).reshape(3, 32) + torch.arange(3)[:, None]) % 16
    zeros = (torch.arange(24).reshape(3, 8) + 3) % 16
    scales = torch.arange(1, 25).reshape(3, 8) / 32
    shifts = torch.arange(0, 32, 4)
    layer.qweight.copy_((codes.reshape(3, 4, 8) << shifts).sum(-1).to(torch.int32))
    layer.qzeros.copy_((zeros << shifts).sum(-1, keepdim=True).to(torch.int32))
    layer.scales.copy_(scales)
    ids = torch.tensor([[2, 0], [1, 2]])

    dense = (codes - zeros.repeat_interleave(4, dim=-1)) * scales.repeat_interleave(4, dim=-1)
    torch.testing.assert_close(method.embedding(layer, ids), dense[ids].bfloat16(), atol=0, rtol=0)


@pytest.mark.parametrize(
    ("field", "updates"),
    [("loop_settings", {"counts": [1, 2]}), ("mhc", {"start": 3})],
)
def test_rejects_variable_depth_and_mhc_across_phases(sensenova_checkpoint, field, updates):
    pytest.importorskip("vllm")
    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    sensenova_checkpoint[field].update(updates)
    with pytest.raises(ValueError, match="SenseNova"):
        SenseNovaLoopConfig.from_dict(sensenova_checkpoint).get_text_config()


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


@pytest.mark.gpu
@pytest.mark.parametrize("outputs", (4, 8, 24))
def test_cuda_mhc_projection_is_exact_across_batch_widths(outputs):
    pytest.importorskip("vllm")
    from vllm_rlt.models.sensenova.mhc_kernels import mhc_project_triton

    rng = torch.Generator(device="cuda").manual_seed(0)
    rows = torch.randn((129, 8192), device="cuda", generator=rng)
    weight = torch.randn((outputs, rows.shape[1]), device="cuda", generator=rng)
    bias = torch.randn(outputs, device="cuda", generator=rng)
    expected = torch.cat(
        [mhc_project_triton(row, weight, bias, batch_invariant=True) for row in rows.split(1)]
    )
    actual = mhc_project_triton(rows, weight, bias, batch_invariant=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", (1, 33, 64, 512))
def test_cuda_mhc_fused_projection_matches_separate_gates_exactly(tokens):
    pytest.importorskip("vllm")
    from vllm_rlt.models.sensenova.mhc_kernels import (
        mhc_gates_triton,
        mhc_project_gates_triton,
        mhc_project_triton,
    )

    rng = torch.Generator(device="cuda").manual_seed(0)
    rows = torch.randn(tokens, 8192, device="cuda", generator=rng)
    weight = torch.randn(8, 8192, device="cuda", generator=rng) * 0.025
    bias = torch.randn(8, device="cuda", generator=rng)
    logits = mhc_project_triton(rows, weight, bias, batch_invariant=True)
    expected = mhc_gates_triton(logits, 2, 20)
    actual = mhc_project_gates_triton(rows, weight, bias, 20)
    for fused, separate in zip(actual, expected, strict=True):
        torch.testing.assert_close(fused, separate, atol=0, rtol=0)


def test_hybrid_metadata_reused_only_for_matching_prepared_inputs(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    from vllm_rlt.models.sensenova.model_state import SenseNovaModelState
    from vllm_rlt.worker.loop_execution import PreparedBatch

    calls = []

    def build(
        _state,
        batch,
        mode,
        tables,
        slots,
        groups,
        config,
        for_capture=False,
        ubatch_idx=None,
        model_specific_attn_metadata=None,
    ):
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


def test_sensenova_decode_graph_pads_to_captured_size():
    pytest.importorskip("vllm")
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

    graphs = object.__new__(LoopCudaGraphManager)
    graphs.full_decode_sizes = (1, 2, 4, 8, 16, 32)
    assert graphs.get_padded_num_reqs(12) == 16
    assert graphs.get_padded_num_reqs(16) == 16
    assert graphs.get_padded_num_reqs(33) is None


def test_cancelled_prefill_keeps_kv_but_releases_budget_share(
    scheduler_factory, sensenova_checkpoint
):
    from vllm.v1.request import RequestStatus

    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    scheduler = scheduler_factory(
        True,
        sensenova_config=SenseNovaLoopConfig.from_dict(sensenova_checkpoint),
        max_num_batched_tokens=8,
        long_prefill_token_threshold=4,
        long_prefill_token_threshold_adaptive=True,
        prefill_lookahead=True,
    )
    for name in ("abort", "keep"):
        scheduler.add_request(request(name, prompt=[1] * 16, max_tokens=1))
    first = scheduler.schedule()
    assert [s.token_count for s in first.spans] == [4, 4]
    kv = scheduler._kv_cache_manager
    blocks = kv.get_block_ids("abort")
    scheduler.finish_requests("abort", RequestStatus.FINISHED_ABORTED)
    second = scheduler.schedule()
    assert scheduler.prefill_chunk_size == 8
    assert {s.request_id for s in second.spans} == {"keep"}
    assert all(blocks) and kv.get_block_ids("abort") == blocks
    assert not complete(scheduler, first)
    assert not any(kv.get_block_ids("abort"))
    assert not complete(scheduler, second)
    for _ in range(16):
        if not scheduler.get_num_unfinished_requests():
            break
        complete(scheduler, scheduler.schedule())
    assert not scheduler.get_num_unfinished_requests()


def test_staged_adaptive_prefill_respects_waiting_requests(scheduler_factory, sensenova_checkpoint):
    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    scheduler = scheduler_factory(
        sensenova_config=SenseNovaLoopConfig.from_dict(sensenova_checkpoint),
        max_num_batched_tokens=12,
        max_num_seqs=1,
        long_prefill_token_threshold=2,
        long_prefill_token_threshold_adaptive=True,
    )
    for name in ("first", "waiting"):
        scheduler.add_request(request(name, prompt=[1] * 19))
    plan = scheduler.schedule()
    assert plan.op is LoopOp.PRELUDE
    assert [(s.request_id, s.token_count) for s in plan.spans] == [("first", 6)]


def test_adaptive_prefill_respects_visit_window_on_replay(scheduler_factory, sensenova_checkpoint):
    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    scheduler = scheduler_factory(
        sensenova_config=SenseNovaLoopConfig.from_dict(sensenova_checkpoint),
        max_num_batched_tokens=16,
        long_prefill_token_threshold=4,
        long_prefill_token_threshold_adaptive=True,
        prefill_window=16,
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


def test_media_waits_for_encoder_capacity_and_reuses_embeddings(
    scheduler_factory, sensenova_checkpoint
):
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange

    from vllm_rlt.core.encoder import LoopEncoder
    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    scheduler = scheduler_factory(
        True,
        sensenova_config=SenseNovaLoopConfig.from_dict(sensenova_checkpoint),
        max_num_batched_tokens=8,
        long_prefill_token_threshold=4,
    )
    scheduler._encoder = LoopEncoder(cache_size=6, compute_budget=6)
    for name, image in (("a", "red"), ("b", "red"), ("c", "blue")):
        req = request(name, prompt=[1] * 8, max_tokens=1)
        req.mm_features = [
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier=image,
                mm_position=PlaceholderRange(offset=0, length=6),
            )
        ]
        scheduler.add_request(req)

    first = scheduler.schedule()
    assert first.op is LoopOp.PRELUDE
    assert set(first.num_scheduled_tokens) == {"a", "b"}
    assert first.scheduled_encoder_inputs == {"a": [0]}
    complete(scheduler, first)

    encoded_blue = False
    for _ in range(40):
        if not scheduler.get_num_unfinished_requests():
            break
        output = scheduler.schedule()
        if "c" in output.scheduled_encoder_inputs:
            assert "red" in output.free_encoder_mm_hashes
            encoded_blue = True
        complete(scheduler, output)
    assert encoded_blue
    assert not scheduler.get_num_unfinished_requests()


def test_video_timestamp_chunk_can_run_before_encoder_admission(
    scheduler_factory, sensenova_checkpoint
):
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange

    from vllm_rlt.core.encoder import LoopEncoder
    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    scheduler = scheduler_factory(
        True,
        sensenova_config=SenseNovaLoopConfig.from_dict(sensenova_checkpoint),
        max_num_batched_tokens=4,
        long_prefill_token_threshold=4,
    )
    scheduler._encoder = LoopEncoder(cache_size=4, compute_budget=4)
    req = request("video", prompt=[1] * 8, max_tokens=1)
    req.mm_features = [
        MultiModalFeatureSpec(
            data=None,
            modality="video",
            identifier="video",
            mm_position=PlaceholderRange(
                offset=0, length=8, is_embed=torch.tensor([False] * 4 + [True] * 4)
            ),
        )
    ]
    scheduler.add_request(req)

    first = scheduler.schedule()
    assert first.op is LoopOp.PRELUDE
    assert first.num_scheduled_tokens == {"video": 4}
    assert first.scheduled_encoder_inputs == {}
    complete(scheduler, first)

    for _ in range(8):
        next_span = scheduler.schedule()
        if next_span.op is LoopOp.PRELUDE:
            assert next_span.spans[0].token_start == 4
            assert next_span.scheduled_encoder_inputs == {"video": [0]}
            break
        complete(scheduler, next_span)
    else:
        pytest.fail("The chunk containing the video embeddings was not scheduled")


def test_encoder_work_and_lifecycle_follow_execution_groups():
    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.models.sensenova.model_state import SenseNovaModelState
    from vllm_rlt.worker.model_runner import LoopModelRunner

    first_span = LoopSpan("a", 0, 4, 0, prefill=True)
    second_span = LoopSpan("b", 0, 4, 0, prefill=True)
    plan = LoopSchedulerOutput.for_step(LoopOp.PRELUDE, (first_span, second_span))
    plan.scheduled_encoder_inputs = {"a": [0], "b": [1]}
    plan.free_encoder_mm_hashes = ["old-media"]
    plan.encoder_input_updates = {"a": {0: None}}
    plan.preempted_req_ids = {"old-request"}

    first = LoopModelRunner._build_group_scheduler_output(plan, (first_span,), first=True)
    second = LoopModelRunner._build_group_scheduler_output(plan, (second_span,), first=False)
    assert first.scheduled_encoder_inputs == {"a": [0]}
    assert second.scheduled_encoder_inputs == {"b": [1]}
    assert first.free_encoder_mm_hashes == ["old-media"]
    assert first.encoder_input_updates == {"a": {0: None}}
    assert first.preempted_req_ids == {"old-request"}
    assert not second.free_encoder_mm_hashes
    assert not second.encoder_input_updates
    assert second.preempted_req_ids is None

    model_state = object.__new__(SenseNovaModelState)
    context = loop_execution.set(LoopExecution(LoopOp.CORE, (first_span,), {}, {}))
    try:
        with pytest.raises(RuntimeError, match="only in prefill Prelude"):
            model_state.prepare_inputs_embeds(plan.scheduled_encoder_inputs, None, None)
    finally:
        loop_execution.reset(context)


@pytest.mark.parametrize("async_scheduling", (False, True))
def test_chunked_prefill_and_decode_keep_one_recurrent_state_per_request(
    sensenova_checkpoint, scheduler_factory, async_scheduling
):
    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    config = SenseNovaLoopConfig.from_dict(sensenova_checkpoint)
    scheduler = scheduler_factory(
        async_scheduling,
        sensenova_config=config,
        max_num_batched_tokens=8,
        long_prefill_token_threshold=4,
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


@pytest.mark.parametrize("quantized", [False, True])
def test_split_forward_reorders_request_state_and_loads_shared_weights(
    sensenova_checkpoint, monkeypatch, quantized
):
    pytest.importorskip("vllm")
    from vllm_rlt.models.sensenova import model as sensenova
    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    class Projection(nn.Linear):
        pass

    class DecoderLayer(nn.Module):
        def __init__(self, vllm_config, layer_type, prefix, physical_index):
            super().__init__()
            self.register_parameter("weight", nn.Parameter(torch.zeros(())))
            self.proj = Projection(1, 1, bias=False)
            self.cache_name = prefix
            self.visit = int(prefix.rsplit(".", 1)[1])
            self.mhc_active = False

        def forward(self, hidden, residual, positions, groups=()):
            hidden = hidden if residual is None else hidden + residual
            return hidden + self.weight + self.visit, positions[:, None].float()

    class Norm(nn.Module):
        def __init__(self, hidden_size, eps):
            super().__init__()

        def forward(self, hidden, residual):
            return hidden + residual, residual

    monkeypatch.setattr(sensenova, "_SenseNovaDecoderLayer", DecoderLayer)
    monkeypatch.setattr(sensenova, "LinearBase", Projection)
    monkeypatch.setattr(sensenova, "VocabParallelEmbedding", lambda v, h, **_: nn.Embedding(v, h))
    monkeypatch.setattr(sensenova, "ParallelLMHead", lambda v, h, **_: nn.Embedding(v, h))
    monkeypatch.setattr(sensenova, "Qwen3_5RMSNorm", Norm)
    monkeypatch.setattr(sensenova, "LogitsProcessor", lambda _: nn.Identity())
    sensenova_checkpoint["text_config"].update(hidden_size=2, vocab_size=16)
    config = SenseNovaLoopConfig.from_dict(sensenova_checkpoint)
    model = sensenova.LoopSenseNovaForConditionalGeneration(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(hf_config=config, hf_text_config=config.get_text_config()),
            quant_config=object() if quantized else None,
        )
    )
    layers = model.model.layers
    assert layers[4].weight is layers[28].weight
    assert layers[4].cache_name != layers[28].cache_name
    assert layers[4].proj.weight is layers[28].proj.weight
    assert (layers[4].proj is layers[28].proj) == quantized
    if quantized:
        # Marlin replaces the loaded weight with its runtime-packed parameter.
        layers[4].proj.weight = nn.Parameter(torch.ones(1, 1))
        assert layers[4].proj.weight is layers[28].proj.weight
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

            def mode_for(self, step, tokens=None):
                from vllm.config.compilation import CUDAGraphMode

                return CUDAGraphMode.FULL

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

        # A matching next stage consumes borrowed output directly. A batch
        # change must publish an owned view before replaying the same phase.
        prepared = PreparedBatch((), SimpleNamespace(), SimpleNamespace())
        states.clear()
        a_decode = LoopSpan("a", 0, 1, 0)
        b_decode = LoopSpan("b", 7, 1, 0)
        run(LoopOp.PRELUDE, (a_decode,), [0], graphs=graphs, prepared=prepared)
        assert prepared.packed_state.borrowed
        run(LoopOp.CORE, (a_decode,), [0], graphs=graphs, prepared=prepared)
        assert not states
        prepared.unpack_state()
        run(LoopOp.PRELUDE, (b_decode,), [1], graphs=graphs, prepared=prepared)
        run(LoopOp.CORE, (b_decode,), [1], graphs=graphs, prepared=prepared)
        prepared.unpack_state()
        for span, index in ((a_decode, 0), (b_decode, 1)):
            current = LoopSpan(span.request_id, span.token_start, 1, 1)
            run(LoopOp.CORE, (current,), [index], graphs=graphs)
            actual = run(LoopOp.CODA, (current,), [index], graphs=graphs)
            torch.testing.assert_close(actual, expected[index : index + 1])


def test_sensenova_capture_uses_mrope_positions():
    pytest.importorskip("vllm")
    from vllm_rlt.models.sensenova.graph import SenseNovaGraphCapture
    from vllm_rlt.worker.cuda_graph import LoopGraphCapture

    positions = torch.zeros(3, 4)
    runner = SimpleNamespace(
        input_buffers=SimpleNamespace(positions=torch.arange(8)),
        model_state=SimpleNamespace(prepare_dummy_inputs=lambda n, t: {"positions": positions}),
    )
    assert SenseNovaGraphCapture().capture_positions(runner, 4, 4) is positions
    torch.testing.assert_close(LoopGraphCapture().capture_positions(runner, 4, 4), torch.arange(4))


@pytest.mark.parametrize("async_scheduling", (False, True))
def test_sensenova_cdb_overlaps_chunks_and_preserves_visits(
    sensenova_checkpoint, scheduler_factory, async_scheduling
):
    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    scheduler = scheduler_factory(
        async_scheduling,
        sensenova_config=SenseNovaLoopConfig.from_dict(sensenova_checkpoint),
        max_num_batched_tokens=8,
        long_prefill_token_threshold=4,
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


def test_sensenova_async_core_can_run_before_coda_receipt(sensenova_checkpoint, scheduler_factory):
    from vllm_rlt.models.sensenova.config import SenseNovaLoopConfig

    scheduler = scheduler_factory(
        async_scheduling=True,
        async_scheduling_depth=3,
        sensenova_config=SenseNovaLoopConfig.from_dict(sensenova_checkpoint),
    )
    req = request("r", max_tokens=3)
    scheduler.add_request(req)
    for op in (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CORE, LoopOp.CODA):
        plan = scheduler.schedule()
        assert plan.op is op
        complete(scheduler, plan, token=41)
    assert list(req.output_token_ids) == [41]

    for op in (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CORE):
        plan = scheduler.schedule()
        assert plan.op is op
        complete(scheduler, plan)
    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA and coda.spans[0].token_start == 3
    prelude = scheduler.schedule()
    assert prelude.op is LoopOp.PRELUDE and prelude.spans[0].token_start == 4
    core = scheduler.schedule()
    assert core.op is LoopOp.CORE and core.spans[0].depth == 0
    assert core.spans[0].token_start == 4
    assert list(req.output_token_ids) == [41]

    complete(scheduler, coda, token=42)
    complete(scheduler, prelude)
    complete(scheduler, core)
    assert list(req.output_token_ids) == [41, 42]
    core = scheduler.schedule()
    assert core.op is LoopOp.CORE and core.spans[0].depth == 1
    complete(scheduler, core)
    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA
    complete(scheduler, coda, token=43)
    assert list(req.output_token_ids) == [41, 42, 43]
    assert not scheduler.has_request("r")


def test_sensenova_cdb_slices_rows_and_tokens_by_visit():
    from vllm_rlt.models.sensenova.model_state import core_batch_slices

    spans = (LoopSpan("r", 4, 3, 0), LoopSpan("s", 0, 5, 0), LoopSpan("r", 0, 4, 1))
    assert list(core_batch_slices(spans)) == [
        (0, slice(0, 2), slice(0, 8), spans[:2]),
        (1, slice(2, 3), slice(8, 12), spans[2:]),
    ]
    with pytest.raises(ValueError, match="ordered by depth"):
        list(core_batch_slices(spans[::-1]))


def test_mixed_core_reuses_prepared_depth_ranges_and_slot_views(monkeypatch):
    from vllm_rlt.models.sensenova import model as sensenova

    spans = (LoopSpan("r", 4, 2, 0), LoopSpan("r", 0, 4, 1))
    prelude = torch.ones(2, 3)
    previous = torch.full((4, 3), 5.0)
    states = {"r": {4: (3 * prelude, None), 0: (previous, None)}}
    step = LoopExecution(LoopOp.CORE, spans, states, {})
    step.ordered_spans = spans
    step.compact_core = True
    positions = torch.arange(18).reshape(3, 6)
    slots = {"a": torch.arange(6), "b": torch.arange(6) + 7}
    step.sensenova_grouped_core = (
        [(0, slice(0, 2)), (1, slice(2, 6))],
        {"a": slots["a"][:2], "b": slots["b"][2:]},
    )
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
    model.core_start = 0
    model.core_size = 1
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
    table = torch.tensor([[2, 0], [1, 3]], device="cuda", dtype=torch.int32)
    slots = torch.tensor([[10, 13, -1], [-1, -1, -1]], device="cuda")
    cache = SenseNovaPackedCache(
        owners,
        [[Group(group.layer_names)] for group in cache_groups],
        SimpleNamespace(kv_cache_groups=cache_groups),
        SimpleNamespace(input_block_tables=[table, table], slot_mappings=slots),
    )
    # One request may appear twice, but each row has its own position and cache pass.
    spans = (LoopSpan("r", 2, 1, 1), LoopSpan("r", 6, 2, 0))
    batch = SimpleNamespace(
        num_reqs=2,
        num_tokens=3,
        max_query_len=2,
        query_start_loc=torch.tensor([0, 1, 3], device="cuda"),
    )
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
    from vllm_rlt.worker.kv_cache_view import _PagedView

    storage = torch.zeros((2, *shape))
    planes = (storage[1], storage[0])
    assert _PagedView.from_passes(planes) is None
    view = _PagedView.from_page_major(planes)
    assert view.first_pages == (5, 0)
    assert view.cache.shape == (10, *shape[1:])
    view.cache[6].fill_(1)
    assert torch.all(storage[1, 1] == 1)
    assert not torch.any(storage[0])
    assert _PagedView.from_page_major((storage[1], storage[0].clone())) is None


@pytest.mark.parametrize(
    ("spans", "expected", "invariant"),
    [
        ((LoopSpan("a", 4099, 1, 0), LoopSpan("b", 3583, 255, 1, prefill=True)), False, False),
        ((LoopSpan("a", 4099, 1, 0), LoopSpan("b", 3584, 256, 1, prefill=True)), True, True),
        ((LoopSpan("a", 0, 1, 0, prefill=True), LoopSpan("b", 0, 4, 1, prefill=True)), False, True),
        ((LoopSpan("a", 8, 1, 0), LoopSpan("b", 9, 1, 1)), True, False),
        (
            (LoopSpan("a", 64, 64, 0, prefill=True), LoopSpan("a", 0, 64, 1, prefill=True)),
            True,
            True,
        ),
    ],
)
def test_packed_core_preserves_gdn_execution_mode(spans, expected, invariant):
    from vllm_rlt.models.sensenova.model_state import SenseNovaModelState

    state = object.__new__(SenseNovaModelState)
    state._packed_cache = object()
    state._packed_prefill = invariant
    token = loop_execution.set(LoopExecution(LoopOp.CORE, spans, {}, {}))
    try:
        assert state.can_pack_core() is expected
        state._packed_cache = None
        assert not state.can_pack_core()
    finally:
        loop_execution.reset(token)


@pytest.mark.gpu
@pytest.mark.parametrize("streams", (2, 4))
def test_sinkhorn_normalizes_strided_logits(streams):
    from vllm_rlt.models.sensenova.mhc_kernels import mhc_log_sinkhorn_triton

    generator = torch.Generator().manual_seed(42)
    values = torch.randn(33, streams + 1, streams, generator=generator)[:, 1:] * 4
    expected = values.clone()
    for _ in range(20):
        expected -= expected.logsumexp(-1, keepdim=True)
        expected -= expected.logsumexp(-2, keepdim=True)
    logits = torch.empty((33, streams + 1, streams), device="cuda")[:, 1:]
    logits.copy_(values)
    actual = mhc_log_sinkhorn_triton(logits, 20)
    torch.testing.assert_close(actual.cpu(), expected.exp(), atol=2e-6, rtol=2e-6)
