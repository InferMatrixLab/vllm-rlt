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
        LoopLayout(2, True, True, False)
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

    def run(op, spans, order):
        step = LoopExecution(op, spans, states, {})
        step.ordered_spans = spans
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
