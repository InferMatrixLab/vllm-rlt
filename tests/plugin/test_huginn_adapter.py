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


def test_layout_is_fixed_depth_with_a_seeded_latent():
    config = _config(mean_recurrence=32)

    layout = LoopLayout.from_model_config(
        SimpleNamespace(architecture="RavenForCausalLM", hf_text_config=config)
    )

    assert layout == LoopLayout(32, True, True, False, seeded_latent=True)
    assert not layout.early_exit and not layout.self_speculation
    from vllm_rlt.models.huginn.runtime import validate_huginn_runtime

    assert layout.runtime_check is validate_huginn_runtime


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
    names = model._checkpoint_name_map()
    # 3 global parameters and 9 per block; freqs_cis and lm_head are not parameters.
    assert len(checkpoint) == 77
    assert len(parameters) == 75
    assert loaded == set(parameters) == set(names.values())
    assert set(checkpoint) == {*names, "freqs_cis", "lm_head.weight"}
    for source, target in names.items():
        expected = checkpoint[source]
        if source.endswith("qk_bias"):
            expected = expected.squeeze(1)
        assert torch.equal(parameters[target], expected), source
    table = checkpoint["freqs_cis"][0, :, 0]
    table = torch.cat((table[..., 0], table[..., 1]), dim=-1)
    for layer in model.model.layers:
        cache = layer.self_attn.rotary_emb.cos_sin_cache
        assert cache.dtype == torch.float32
        assert torch.equal(cache, table)
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()


def _corrupt(name, change):
    def apply(items):
        return [(key, change(value) if key == name else value) for key, value in items]

    return apply


def _poke(index, delta):
    def change(value):
        value = value.clone()
        value[index] += delta
        return value

    return change


WQKV = "transformer.core_block.1.attn.Wqkv.weight"
QK_BIAS = "transformer.coda.0.attn.qk_bias"


@pytest.mark.parametrize(
    "damage, message",
    [
        (lambda items: [item for item in items if item[0] != WQKV], "missing"),
        (lambda items: [item for item in items if item[0] != "freqs_cis"], "missing"),
        (lambda items: [item for item in items if item[0] != "lm_head.weight"], "missing"),
        (lambda items: [*items, ("transformer.extra.weight", torch.zeros(1))], "unexpected"),
        (lambda items: [*items, items[0]], "duplicate"),
        (_corrupt(WQKV, lambda value: value[:-1]), "expected"),
        (_corrupt(QK_BIAS, lambda value: value.squeeze(1)), "expected"),
        (_corrupt("lm_head.weight", _poke((3, 5), 0.5)), "tied"),
        (_corrupt("freqs_cis", _poke((0, 4000, 0, 3, 0), 1e-3)), "freqs_cis"),
        (_corrupt("freqs_cis", _poke((0, 1, 0, 0, 1), float("nan"))), "freqs_cis"),
        (_corrupt("freqs_cis", lambda value: value[:, :2048]), "freqs_cis"),
    ],
    ids=[
        "missing",
        "missing-rope",
        "missing-head",
        "extra",
        "duplicate",
        "wrong-shape",
        "wrong-bias-rank",
        "untied-head",
        "corrupted-rope",
        "nan-rope",
        "short-rope",
    ],
)
def test_loader_rejects_a_damaged_checkpoint(monkeypatch, checkpoint, damage, message):
    model = _build(monkeypatch, _config())

    with pytest.raises(ValueError, match=message):
        model.load_weights(damage(list(checkpoint.items())))


def test_constructor_rejects_long_context_and_non_boolean_switch(monkeypatch):
    with pytest.raises(ValueError, match="max_model_len <= 4096"):
        _build(monkeypatch, _config(), max_model_len=4097)
    with pytest.raises(ValueError, match="huginn_fused_norm must be a boolean"):
        _build(monkeypatch, _config(), options={"huginn_fused_norm": "false"})


@pytest.mark.parametrize("fused", [False, True])
def test_fused_norm_switch_reaches_every_block(monkeypatch, fused):
    model = _build(monkeypatch, _config(), options={"huginn_fused_norm": fused})

    assert [layer.fused_norm for layer in model.model.layers] == [fused] * 8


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
        {"head_dim": 64, "n_embd": 128},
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
