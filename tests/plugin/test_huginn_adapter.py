"""Huginn config, registry, loop layout, attention naming and checkpoint loading on CPU."""

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.plugin._huginn_helpers import ReferenceAttention, cpu_vllm
from tests.reference.raven_literal import RavenLiteral, precompute_freqs_cis
from vllm_rlt.core.loop_types import LoopLayout

ROOT = Path(__file__).resolve().parents[2]
# Byte copy of config.json at tomg-group-umd/huginn-0125@bb6621b.
CONFIG_JSON = ROOT / "tests" / "fixtures" / "huginn_raven_config.json"
VOCAB = 64
TINY = dict(n_embd=192, intermediate_size=64, vocab_size=VOCAB)


def _config(**overrides):
    pytest.importorskip("vllm")
    from vllm_rlt.models.huginn.config import HuginnRavenConfig

    values = TINY | dict(n_heads=2, num_key_value_heads=2, mean_recurrence=4)
    return HuginnRavenConfig(**(values | overrides))


def _build(monkeypatch, config, *, max_model_len=4096, options=None):
    model_config = SimpleNamespace(
        hf_config=config, max_model_len=max_model_len, head_dtype=None, dtype=torch.float32
    )
    with cpu_vllm(monkeypatch, model_config=model_config, additional_config=options) as vllm_config:
        from vllm_rlt.models.huginn.model import HuginnForCausalLM

        return HuginnForCausalLM(vllm_config=vllm_config)


@pytest.fixture(scope="module")
def checkpoint():
    """A tiny checkpoint with Raven's tensor names and shapes."""
    torch.manual_seed(125)
    raven = RavenLiteral(
        n_heads=2,
        n_layers_in_prelude=2,
        n_layers_in_recurrent_block=4,
        n_layers_in_coda=2,
        **TINY,
    )
    with torch.no_grad():
        for parameter in raven.parameters():
            parameter.normal_(0, 0.05)
    tensors = dict(raven.state_dict())
    tensors["freqs_cis"] = precompute_freqs_cis(96, 4096, 50_000.0)
    return tensors


def _attentions(model):
    return [module for module in model.modules() if isinstance(module, ReferenceAttention)]


def test_layout_lets_a_request_lower_its_decode_depth():
    config = _config(mean_recurrence=32)

    layout = LoopLayout.from_model_config(
        SimpleNamespace(architecture="RavenForCausalLM", hf_text_config=config)
    )

    assert layout == LoopLayout(32, True, True, True)
    assert not layout.early_exit and not layout.self_speculation


@pytest.mark.parametrize("passes, count", [(1, 8), (4, 20), (32, 132)])
def test_each_block_and_pass_has_one_uniquely_named_attention(monkeypatch, passes, count):
    model = _build(monkeypatch, _config(mean_recurrence=passes))
    from vllm.model_executor.models.utils import extract_layer_index

    attentions = _attentions(model)
    names = [attention.layer_name for attention in attentions]

    assert len(attentions) == count == 4 + 4 * passes
    assert len(set(names)) == count
    assert {extract_layer_index(name) for name in names} == set(range(8))
    for attention in attentions:
        assert (attention.head_size, attention.num_heads, attention.num_kv_heads) == (96, 2, 2)
        assert attention.scale == 96**-0.5
        assert not list(attention.parameters())
    per_block = [1 + len(layer.self_attn.pass_caches) for layer in model.model.layers]
    assert per_block == [1, 1, passes, passes, passes, passes, 1, 1]
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert model.rlt_loop_ops and not model.rlt_core_samples


def test_checkpoint_loads_every_tensor_once(monkeypatch, checkpoint):
    model = _build(monkeypatch, _config())
    for layer in model.model.layers:  # stands in for a table built differently on the device
        layer.self_attn.rotary_emb.cos_sin_cache.add_(2.4e-4)

    loaded = model.load_weights(checkpoint.items())

    parameters = dict(model.named_parameters())
    # 4 global parameters (the adapter is split) and 9 per block; freqs_cis and lm_head
    # are not parameters.
    assert len(checkpoint) == 77
    assert len(parameters) == 76
    assert loaded == set(parameters)
    assert set(checkpoint) == {*model._checkpoint_names(), "lm_head.weight"}
    mapper = model._weights_mapper()
    adapter = torch.cat(
        (model.model.adapter_latent.weight, model.model.adapter_injection.weight), dim=1
    )
    assert torch.equal(adapter, checkpoint["transformer.adapter.weight"])
    separate = {"freqs_cis", "lm_head.weight", "transformer.adapter.weight"}
    for source in set(checkpoint) - separate:
        expected = checkpoint[source]
        if source.endswith("qk_bias"):
            expected = expected.squeeze(1)
        assert torch.equal(parameters[mapper.map_name(source)], expected), source
    table = checkpoint["freqs_cis"][0, :, 0]
    table = torch.cat((table[..., 0], table[..., 1]), dim=-1)
    for layer in model.model.layers:
        cache = layer.self_attn.rotary_emb.cos_sin_cache
        assert cache.dtype == torch.float32
        assert torch.equal(cache, table)
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()


def test_checkpoint_without_the_tied_head_loads_the_same_parameters(monkeypatch, checkpoint):
    model = _build(monkeypatch, _config())
    tensors = {name: value for name, value in checkpoint.items() if name != "lm_head.weight"}

    assert model.load_weights(tensors.items()) == set(dict(model.named_parameters()))
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert torch.equal(model.lm_head.weight, checkpoint["transformer.wte.weight"])


def test_loaded_rope_table_matches_a_cpu_reference(monkeypatch, checkpoint):
    model = _build(monkeypatch, _config())
    model.load_weights(checkpoint.items())

    exponent = torch.arange(0, 96, 2, dtype=torch.float32) / 96
    angles = torch.outer(torch.arange(4096, dtype=torch.float32), 1.0 / (50_000.0**exponent))
    reference = torch.cat((angles.cos(), angles.sin()), dim=-1)
    cache = model.model.layers[0].self_attn.rotary_emb.cos_sin_cache
    torch.testing.assert_close(cache, reference, rtol=0, atol=1e-6)


def _corrupt(name, change):
    def apply(items):
        return [(key, change(value) if key == name else value) for key, value in items]

    return apply


WQKV = "transformer.core_block.1.attn.Wqkv.weight"
QK_BIAS = "transformer.coda.0.attn.qk_bias"


@pytest.mark.parametrize(
    "damage, error, message",
    [
        (lambda items: [item for item in items if item[0] != WQKV], ValueError, "missing"),
        (lambda items: [item for item in items if item[0] != "freqs_cis"], ValueError, "missing"),
        (
            lambda items: [item for item in items if item[0] != "transformer.wte.weight"],
            ValueError,
            "missing",
        ),
        (
            lambda items: [*items, ("transformer.extra.weight", torch.zeros(1))],
            ValueError,
            "unexpected",
        ),
        (lambda items: [*items, items[0]], ValueError, "duplicate"),
        (_corrupt(WQKV, lambda value: value[:-1]), Exception, ""),  # vLLM's own check
        (_corrupt(QK_BIAS, lambda value: value.squeeze(1)), ValueError, "expected"),
        (_corrupt("freqs_cis", lambda value: value[:, :2048]), ValueError, "freqs_cis"),
    ],
    ids=[
        "missing",
        "missing-rope",
        "missing-embedding",
        "extra",
        "duplicate",
        "wrong-shape",
        "wrong-bias-rank",
        "short-rope",
    ],
)
def test_loader_rejects_a_damaged_checkpoint(monkeypatch, checkpoint, damage, error, message):
    model = _build(monkeypatch, _config())

    with pytest.raises(error, match=message):
        model.load_weights(damage(list(checkpoint.items())))


def test_any_even_head_size_is_supported():
    _config(head_dim=64, n_embd=128).check_supported()


def test_published_config_builds_without_remote_code(tmp_path):
    pytest.importorskip("vllm")
    from vllm_rlt.models.huginn.config import HuginnRavenConfig

    shutil.copy(CONFIG_JSON, tmp_path / "config.json")

    config = HuginnRavenConfig.from_pretrained(tmp_path)

    config.check_supported()
    assert type(config.rope_base) is int and config.rope_base == 50000
    assert (config.hidden_size, config.num_attention_heads, config.head_dim) == (5280, 55, 96)
    assert (config.num_key_value_heads, config.intermediate_size) == (55, 17920)
    assert (config.mean_recurrence, config.num_hidden_layers) == (32, 8)
    assert config.max_position_embeddings == 4096


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_embd": 200},
        {"head_dim": 63, "n_embd": 126},
        {"head_dim": 0, "n_embd": 0},
        {"mean_recurrence": 0},
        {"num_key_value_heads": 1},
        {"qk_bias": False},
        {"bias": True},
        {"tie_embeddings": False},
        {"injection_type": "gated"},
        {"state_init": "zero"},
        {"test_time_noise": 0.1},
        {"block_size": 8192},
    ],
)
def test_unsupported_config_is_rejected(overrides):
    with pytest.raises(ValueError, match="unsupported Huginn config"):
        _config(**overrides).check_supported()


# Runs in a subprocess: plugin registration patches vLLM for the whole process.
SMOKE = """
import sys

from vllm import EngineArgs
from vllm_rlt.plugin import register

register()
# Huginn refuses vLLM's default prefix caching, scheduler and worker.
supported = dict(
    enable_prefix_caching=False,
    enforce_eager=True,
    scheduler_cls="vllm_rlt.core.scheduler.LoopScheduler",
    worker_cls="vllm_rlt.worker.gpu_worker.LoopWorker",
)
engine = EngineArgs(model=sys.argv[1], **supported).create_engine_config()
model = engine.model_config
text = model.hf_text_config
assert type(text).__name__ == "HuginnRavenConfig"
assert (text.hidden_size, text.num_attention_heads, text.num_key_value_heads) == (5280, 55, 55)
assert text.head_dim == 96
assert model.max_model_len == 4096
assert model.trust_remote_code is False
assert model.runner_type == "generate"
try:
    EngineArgs(model=sys.argv[1], max_model_len=4097, **supported).create_engine_config()
except ValueError as error:
    assert "4097" in str(error), error
else:
    raise AssertionError("max_model_len=4097 was accepted")
print("SMOKE OK")
"""


def test_engine_args_resolve_the_published_config(tmp_path):
    pytest.importorskip("vllm")
    shutil.copy(CONFIG_JSON, tmp_path / "config.json")

    result = subprocess.run(
        [sys.executable, "-c", SMOKE, str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stderr[-4000:]
    assert "SMOKE OK" in result.stdout
