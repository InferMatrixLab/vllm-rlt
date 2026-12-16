# SPDX-License-Identifier: Apache-2.0
"""CPU numerical contracts for the Huginn/Raven dense reference."""

import pytest
import torch

from tests.reference.huginn_depths import adjacent_rope, dense_huginn_depths
from tests.reference.raven_literal import (
    RavenLiteral,
    apply_rotary_emb_complex_like,
    precompute_freqs_cis,
)

POSITIONS = [0, 1, 7, 127, 1024, 2048, 4095]


def _raven_rope(query, key, positions, rope_base=50_000.0):
    """Rotate ``[N, H, D]`` query and key with the vendored Raven functions."""
    table = precompute_freqs_cis(query.shape[-1], 4096, rope_base)[:, positions]
    query, key = apply_rotary_emb_complex_like(query[None], key[None], table)
    return query[0], key[0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_adjacent_rope_matches_raven_fp32_equation(dtype):
    head_dim = 96
    positions = torch.tensor(POSITIONS, dtype=torch.int64)
    value_fp32 = torch.linspace(-1.0, 1.0, len(POSITIONS) * 2 * head_dim).reshape(
        len(POSITIONS), 2, head_dim
    )
    value = value_fp32.to(dtype)
    expected, _ = _raven_rope(value, value.clone(), positions)

    actual = adjacent_rope(value, positions, rope_base=50_000.0)

    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_native_vllm_interleaved_rope_matches_raven_fp32_cpu():
    """Compare the pinned vLLM native implementation; no CUDA/BF16 claim."""
    pytest.importorskip("vllm")
    from vllm.config import CompilationConfig, DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers import rotary_embedding

    head_dim = 96
    positions = torch.tensor(POSITIONS, dtype=torch.int64)
    query = torch.linspace(-1.0, 1.0, len(POSITIONS) * head_dim).reshape(len(POSITIONS), head_dim)
    key = query.flip(0).clone()
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        compilation_config=CompilationConfig(mode=0, custom_ops=["none"]),
    )
    # get_rope caches modules for the whole process, and a BF16 forward rewrites the table.
    rotary_embedding._ROPE_DICT.clear()
    with set_current_vllm_config(config):
        rope = rotary_embedding.get_rope(
            head_size=head_dim,
            max_position=4096,
            rope_parameters={"rope_type": "default", "rope_theta": 50_000.0},
            is_neox_style=False,
            dtype=torch.float32,
        )
        assert rope.cos_sin_cache.dtype == torch.float32
        actual_query, actual_key = rope.forward_native(positions, query.clone(), key.clone())
    rotary_embedding._ROPE_DICT.clear()
    expected_query, expected_key = _raven_rope(query[:, None], key[:, None], positions)
    torch.testing.assert_close(actual_query, expected_query[:, 0], rtol=0, atol=1e-6)
    torch.testing.assert_close(actual_key, expected_key[:, 0], rtol=0, atol=1e-6)


def _tiny_raven_weights():
    """Small deterministic Raven-shaped tensors for exercising all depth paths."""
    generator = torch.Generator().manual_seed(125)
    n_embd, n_heads, intermediate, vocab = 12, 3, 20, 32
    weights = {
        "transformer.wte.weight": torch.randn(vocab, n_embd, generator=generator) * 0.1,
        "transformer.adapter.weight": torch.randn(n_embd, 2 * n_embd, generator=generator) * 0.1,
        "transformer.ln_f.weight": torch.linspace(0.8, 1.2, n_embd),
    }
    # Raven's checkpoint ties the output projection to token embeddings.
    weights["lm_head.weight"] = weights["transformer.wte.weight"]
    for name in ("transformer.prelude.0", "transformer.core_block.0", "transformer.coda.0"):
        for norm_index in range(1, 5):
            weights[f"{name}.norm_{norm_index}.weight"] = torch.linspace(
                0.7 + 0.05 * norm_index, 1.3 + 0.05 * norm_index, n_embd
            )
        weights[f"{name}.attn.Wqkv.weight"] = (
            torch.randn(3 * n_embd, n_embd, generator=generator) * 0.08
        )
        weights[f"{name}.attn.qk_bias"] = (
            torch.randn(2, 1, n_heads, n_embd // n_heads, generator=generator) * 0.03
        )
        weights[f"{name}.attn.proj.weight"] = (
            torch.randn(n_embd, n_embd, generator=generator) * 0.08
        )
        weights[f"{name}.mlp.fc.weight"] = (
            torch.randn(2 * intermediate, n_embd, generator=generator) * 0.08
        )
        weights[f"{name}.mlp.proj.weight"] = (
            torch.randn(n_embd, intermediate, generator=generator) * 0.08
        )
    return weights


def test_dense_reference_returns_core_and_coda_outputs_at_requested_depths():
    tokens = torch.tensor([4, 7, 9])
    initial_state = torch.linspace(-0.2, 0.2, tokens.numel() * 12).reshape(-1, 12)
    weights = _tiny_raven_weights()
    assert torch.count_nonzero(weights["transformer.core_block.0.attn.qk_bias"]) > 0
    assert weights["lm_head.weight"].data_ptr() == weights["transformer.wte.weight"].data_ptr()

    outputs = dense_huginn_depths(
        tokens,
        initial_state,
        weights,
        n_embd=12,
        n_heads=3,
        n_layers_in_prelude=1,
        n_layers_in_recurrent_block=1,
        n_layers_in_coda=1,
        intermediate_size=20,
        mean_recurrence=32,
        depths=(1, 4, 32),
    )

    assert tuple(outputs) == (1, 4, 32)
    for state, logits in outputs.values():
        assert state.shape == (tokens.numel(), 12)
        assert logits.shape == (tokens.numel(), 32)
        assert torch.isfinite(state).all()
        assert torch.isfinite(logits).all()


TINY = dict(
    n_embd=192,
    n_heads=2,
    intermediate_size=64,
    n_layers_in_prelude=2,
    n_layers_in_recurrent_block=4,
    n_layers_in_coda=2,
)
VOCAB = 64


def _randomized_literal():
    """A tiny Raven model with head size 96, random norms and non-zero Q/K bias."""
    torch.manual_seed(125)
    model = RavenLiteral(vocab_size=VOCAB, block_size=64, **TINY).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".norm_" in name or "ln_f" in name:
                parameter.uniform_(0.8, 1.2)
            else:
                parameter.normal_(0, 0.05)
    return model


def _latents(tokens):
    generator = torch.Generator().manual_seed(7)
    return torch.randn(tokens, TINY["n_embd"], generator=generator) * 0.3


def test_dense_oracle_matches_literal_raven_at_passes_1_4_32():
    model = _randomized_literal()
    tokens = torch.tensor([3, 14, 15, 9, 2])
    latents = _latents(tokens.numel())

    expected = model(tokens, latents, (1, 4, 32))
    actual = dense_huginn_depths(tokens, latents, model.state_dict(), **TINY, depths=(1, 4, 32))

    assert tuple(actual) == tuple(expected) == (1, 4, 32)
    for depth in (1, 4, 32):
        for got, want in zip(actual[depth], expected[depth], strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=1e-5)
    # The comparison must be able to tell pass counts apart.
    assert (expected[1][1] - expected[32][1]).abs().max() > 1e-2


def test_dense_oracle_prefix_matches_full_sequence_with_the_same_latents():
    weights = _randomized_literal().state_dict()
    tokens = torch.tensor([3, 14, 15, 9, 2])
    latents = _latents(tokens.numel())

    full = dense_huginn_depths(tokens, latents, weights, **TINY, depths=(1, 4, 32))
    prefix = dense_huginn_depths(tokens[:3], latents[:3], weights, **TINY, depths=(1, 4, 32))

    # FP32 matrix kernels round differently for 3 and 5 rows (up to 2.8e-6 measured on
    # CPU for values near 4), so use the FP32 reference tolerance.
    for depth in (1, 4, 32):
        for short, long in zip(prefix[depth], full[depth], strict=True):
            torch.testing.assert_close(short, long[:3], rtol=0, atol=1e-5)


@pytest.mark.parametrize(
    "tokens, state_shape, overrides",
    [
        (2, (2, 192), {"n_heads": 64}),  # head size 3 is odd
        (2, (3, 192), {}),
        (2, (2, 191), {}),
        (2, (2, 192), {"depths": (0,)}),
        (2, (2, 192), {"depths": (33,)}),
        (2, (2, 192), {"depths": ()}),
    ],
)
def test_dense_oracle_rejects_bad_inputs(tokens, state_shape, overrides):
    weights = _randomized_literal().state_dict()
    with pytest.raises(ValueError):
        dense_huginn_depths(
            torch.arange(tokens), torch.zeros(state_shape), weights, **(TINY | overrides)
        )


def test_adjacent_rope_rejects_an_odd_head_size():
    with pytest.raises(ValueError):
        adjacent_rope(torch.zeros(2, 1, 3), torch.arange(2), rope_base=50_000.0)
