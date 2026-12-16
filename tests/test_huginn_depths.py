# SPDX-License-Identifier: Apache-2.0
"""CPU numerical contracts for the Huginn/Raven dense reference."""

import pytest
import torch

from tests.reference.huginn_depths import adjacent_rope, dense_huginn_depths


POSITIONS = [0, 1, 7, 127, 1024, 2048, 4095]


def _raven_adjacent_rope(value, positions, head_dim, rope_base):
    """Literal FP32 adjacent-pair equation used by Raven's complex-like RoPE."""
    pair_index = torch.arange(0, head_dim, 2, dtype=torch.float32)
    inverse_frequency = rope_base ** (-pair_index / head_dim)
    angles = positions.float()[:, None] * inverse_frequency[None, :]
    pairs = value.float().reshape(value.shape[0], value.shape[1], head_dim // 2, 2)
    cosine, sine = angles.cos()[:, None, :], angles.sin()[:, None, :]
    real = pairs[..., 0] * cosine - pairs[..., 1] * sine
    imag = pairs[..., 1] * cosine + pairs[..., 0] * sine
    return torch.stack((real, imag), dim=-1).flatten(-2).to(value.dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_adjacent_rope_matches_raven_fp32_equation(dtype):
    head_dim = 96
    positions = torch.tensor(POSITIONS, dtype=torch.int64)
    value_fp32 = torch.linspace(-1.0, 1.0, len(POSITIONS) * 2 * head_dim).reshape(
        len(POSITIONS), 2, head_dim
    )
    value = value_fp32.to(dtype)
    expected = _raven_adjacent_rope(value, positions, head_dim, 50_000.0)

    actual = adjacent_rope(value, positions, rope_base=50_000.0)

    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_native_vllm_interleaved_rope_matches_raven_fp32_cpu():
    """Compare the pinned vLLM native implementation; no CUDA/BF16 claim."""
    pytest.importorskip("vllm")
    from vllm.model_executor.layers.rotary_embedding import get_rope

    head_dim = 96
    positions = torch.tensor(POSITIONS, dtype=torch.int64)
    value = torch.linspace(-1.0, 1.0, len(POSITIONS) * head_dim).reshape(len(POSITIONS), head_dim)
    rope = get_rope(
        head_size=head_dim,
        max_position=4096,
        rope_parameters={"rope_type": "default", "rope_theta": 50_000.0},
        is_neox_style=False,
    )
    assert rope.cos_sin_cache.dtype == torch.float32
    actual, _ = rope.forward_native(positions, value.clone(), None)
    expected = _raven_adjacent_rope(value[:, None, :], positions, head_dim, 50_000.0)[:, 0]
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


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
        weights[f"{name}.attn.Wqkv.weight"] = torch.randn(
            3 * n_embd, n_embd, generator=generator
        ) * 0.08
        weights[f"{name}.attn.qk_bias"] = torch.randn(
            2, 1, n_heads, n_embd // n_heads, generator=generator
        ) * 0.03
        weights[f"{name}.attn.proj.weight"] = torch.randn(
            n_embd, n_embd, generator=generator
        ) * 0.08
        weights[f"{name}.mlp.fc.weight"] = torch.randn(
            2 * intermediate, n_embd, generator=generator
        ) * 0.08
        weights[f"{name}.mlp.proj.weight"] = torch.randn(
            n_embd, intermediate, generator=generator
        ) * 0.08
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
