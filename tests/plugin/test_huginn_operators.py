"""One Huginn block on vLLM operators against the Raven equations on CPU."""

from types import SimpleNamespace

import pytest
import torch

from tests.plugin._huginn_helpers import cpu_vllm, prepare_for_forward
from tests.reference.huginn_depths import _block
from tests.reference.raven_literal import (
    SandwichBlock,
    apply_rotary_emb_complex_like,
    precompute_freqs_cis,
)

CONFIG = SimpleNamespace(
    hidden_size=192,
    num_attention_heads=2,
    head_dim=96,
    intermediate_size=256,
    norm_eps=1e-6,
    rope_base=50_000,
)
ROWS = 7
STAGES = ("norm_1", "attention", "norm_2", "mlp", "norm_4")


def _raven_block(dtype):
    torch.manual_seed(125)
    block = SandwichBlock(192, 2, 256, 1e-6).eval()
    with torch.no_grad():
        for name, parameter in block.named_parameters():
            if name.startswith("norm_"):
                parameter.uniform_(0.7, 1.3)
            elif name == "attn.qk_bias":
                parameter.normal_(0, 0.1)
            else:
                parameter.normal_(0, 0.07)
    return block.to(dtype)


def _load(block, raven):
    """Copy Raven-named tensors into the vLLM block."""
    weights = raven.state_dict()
    names = {
        **{f"norm_{i}.weight": f"norm_{i}.weight" for i in range(1, 5)},
        "attn.Wqkv.weight": "self_attn.qkv.weight",
        "attn.qk_bias": "self_attn.qk_bias",
        "attn.proj.weight": "self_attn.proj.weight",
        "mlp.fc.weight": "mlp.fc.weight",
        "mlp.proj.weight": "mlp.proj.weight",
    }
    parameters = dict(block.named_parameters())
    assert set(parameters) == set(names.values())
    with torch.no_grad():
        for source, target in names.items():
            value = weights[source]
            if source == "attn.qk_bias":
                value = value.squeeze(1)
            assert value.shape == parameters[target].shape
            parameters[target].copy_(value)


def _capture(modules, run):
    """Return the output of each named submodule during ``run``."""
    outputs = {}

    def hook(name):
        def record(module, args, output):
            outputs[name] = (output[0] if isinstance(output, tuple) else output).detach().clone()

        return record

    handles = [module.register_forward_hook(hook(name)) for name, module in modules.items()]
    try:
        result = run()
    finally:
        for handle in handles:
            handle.remove()
    return outputs, result


def compare_block(monkeypatch, dtype, fused_norm):
    """Run both blocks on identical tensors and return stage and final outputs."""
    from vllm_rlt.models.huginn.layers import HuginnBlock

    positions = torch.arange(ROWS) + 4000  # high positions expose RoPE frequency errors
    hidden = torch.randn(ROWS, 192, generator=torch.Generator().manual_seed(3)).to(dtype)
    raven = _raven_block(dtype)
    # A BF16 Raven model loaded with from_pretrained keeps its RoPE table in FP32.
    table = precompute_freqs_cis(96, 4096, 50_000.0)[:, positions]
    reference, expected = _capture(
        dict(zip(STAGES, (raven.norm_1, raven.attn, raven.norm_2, raven.mlp, raven.norm_4))),
        lambda: raven(hidden[None], table)[0],
    )
    with cpu_vllm(monkeypatch, dtype=dtype):
        block = HuginnBlock(CONFIG, None, 1, "model.layers.0", fused_norm)
        _load(block, raven)
        prepare_for_forward(block)
        modules = (block.norm_1, block.self_attn, block.norm_2, block.mlp, block.norm_4)
        with torch.inference_mode():
            actual, output = _capture(
                dict(zip(STAGES, modules)), lambda: block(positions, hidden.clone())
            )
    reference = {name: value.reshape(ROWS, 192) for name, value in reference.items()}
    weights = {f"block.{name}": value for name, value in raven.state_dict().items()}
    with torch.inference_mode():
        oracle = _block(
            hidden,
            positions,
            weights,
            "block",
            n_heads=2,
            head_dim=96,
            norm_eps=1e-6,
            rope_base=50_000.0,
        )
    return actual, reference, output, expected, oracle


@pytest.mark.parametrize("fused_norm", [False, True])
def test_block_matches_raven_and_the_dense_oracle_in_fp32(monkeypatch, fused_norm):
    actual, reference, output, expected, oracle = compare_block(
        monkeypatch, torch.float32, fused_norm
    )

    assert set(actual) == set(reference) == set(STAGES)
    for name in STAGES:
        torch.testing.assert_close(actual[name], reference[name], rtol=0, atol=1e-5)
    torch.testing.assert_close(output, expected, rtol=0, atol=1e-5)
    torch.testing.assert_close(output, oracle, rtol=0, atol=1e-5)


@pytest.mark.parametrize("default_dtype", [torch.float32, torch.bfloat16])
def test_rope_table_is_fp32_and_matches_raven(monkeypatch, default_dtype):
    with cpu_vllm(monkeypatch, dtype=default_dtype):
        from vllm_rlt.models.huginn.layers import HuginnAttention

        rope = HuginnAttention(CONFIG, None, 1, "model.layers.0.self_attn").rotary_emb
        assert rope.cos_sin_cache.dtype == torch.float32
        positions = torch.tensor([0, 1, 127, 4095])
        generator = torch.Generator().manual_seed(5)
        query = torch.randn(4, 192, generator=generator, dtype=torch.float32)
        key = torch.randn(4, 192, generator=generator, dtype=torch.float32)
        actual = rope.forward_native(positions, query.clone(), key.clone())

    table = precompute_freqs_cis(96, 4096, 50_000.0)[:, positions]
    expected = apply_rotary_emb_complex_like(query.view(1, 4, 2, 96), key.view(1, 4, 2, 96), table)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want.reshape(4, 192), rtol=0, atol=1e-6)


def test_each_pass_has_its_own_weight_free_attention(monkeypatch):
    with cpu_vllm(monkeypatch):
        from vllm_rlt.models.huginn.layers import HuginnBlock

        block = HuginnBlock(CONFIG, None, 4, "model.layers.2", False)

    attention = block.self_attn
    names = [attention.attn.layer_name, *(cache.layer_name for cache in attention.pass_caches)]
    assert names == [
        "model.layers.2.self_attn.attn",
        "model.layers.2.self_attn.attn.pass1",
        "model.layers.2.self_attn.attn.pass2",
        "model.layers.2.self_attn.attn.pass3",
    ]
    assert not list(attention.pass_caches.parameters())
