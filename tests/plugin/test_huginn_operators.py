"""Huginn's block on vLLM operators, on CPU."""

from types import SimpleNamespace

import pytest
import torch

from tests.plugin._huginn_helpers import cpu_vllm

CONFIG = SimpleNamespace(
    hidden_size=192,
    num_attention_heads=2,
    head_dim=96,
    intermediate_size=256,
    norm_eps=1e-6,
    rope_base=50_000,
)


@pytest.mark.parametrize("default_dtype", [torch.float32, torch.bfloat16])
def test_rope_table_is_fp32_for_any_model_dtype(monkeypatch, default_dtype):
    with cpu_vllm(monkeypatch, dtype=default_dtype):
        from vllm_rlt.models.huginn.layers import HuginnAttention

        rope = HuginnAttention(CONFIG, None, 1, "model.layers.0.self_attn").rotary_emb

    assert rope.cos_sin_cache.dtype == torch.float32


def test_each_pass_has_its_own_weight_free_attention(monkeypatch):
    with cpu_vllm(monkeypatch):
        from vllm_rlt.models.huginn.layers import HuginnBlock

        block = HuginnBlock(CONFIG, None, 4, "model.layers.2")

    attention = block.self_attn
    names = [attention.attn.layer_name, *(cache.layer_name for cache in attention.pass_caches)]
    assert names == [
        "model.layers.2.self_attn.attn",
        "model.layers.2.self_attn.attn.pass1",
        "model.layers.2.self_attn.attn.pass2",
        "model.layers.2.self_attn.attn.pass3",
    ]
    assert not list(attention.pass_caches.parameters())
