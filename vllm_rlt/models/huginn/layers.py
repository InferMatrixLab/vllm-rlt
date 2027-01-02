"""Huginn's sandwich block on vLLM operators.

The equations follow ``raven_modeling_minimal.py`` of tomg-group-umd/huginn-0125:
``x = norm_2(attn(norm_1(x)) + x)`` then ``x = norm_4(mlp(norm_3(x)) + x)``.
"""

import torch
from torch import nn
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.utils import maybe_prefix

from vllm_rlt.models.huginn.config import MAX_POSITIONS


class HuginnAttention(nn.Module):
    """One physical attention block with one KV history per recurrent pass."""

    def __init__(self, config, cache_config, num_passes: int, prefix: str) -> None:
        super().__init__()
        hidden = config.hidden_size
        heads, head_dim = config.num_attention_heads, config.head_dim
        self.width = heads * head_dim
        self.qkv = ReplicatedLinear(
            hidden,
            3 * self.width,
            bias=False,
            return_bias=False,
            prefix=maybe_prefix(prefix, "qkv"),
        )
        self.qk_bias = nn.Parameter(torch.empty(2, heads, head_dim), requires_grad=False)
        self.proj = ReplicatedLinear(
            self.width,
            hidden,
            bias=False,
            return_bias=False,
            prefix=maybe_prefix(prefix, "proj"),
        )
        # Raven rotates adjacent pairs with an FP32 table, also for a BF16 model.
        self.rotary_emb = get_rope(
            head_size=head_dim,
            max_position=MAX_POSITIONS,
            is_neox_style=False,
            rope_parameters={"rope_type": "default", "rope_theta": float(config.rope_base)},
            dtype=torch.float32,
        )
        name = maybe_prefix(prefix, "attn")

        def attention(layer_name: str) -> Attention:
            return Attention(
                heads,
                head_dim,
                head_dim**-0.5,
                num_kv_heads=heads,
                cache_config=cache_config,
                prefix=layer_name,
            )

        self.attn = attention(name)
        # Weight-free: each entry is only a separate KV history (Ouro's pattern).
        self.pass_caches = nn.ModuleList(
            attention(f"{name}.pass{depth}") for depth in range(1, num_passes)
        )

    def forward(self, positions, hidden_states, depth: int = 0):
        """Attend ``[N, hidden]`` rows against the KV history of pass ``depth``."""
        qk, value = self.qkv(hidden_states).split((2 * self.width, self.width), dim=-1)
        qk.add_(self.qk_bias.reshape(-1).to(qk.dtype))  # Q and K are adjacent columns
        query, key = qk.chunk(2, dim=-1)
        query, key = self.rotary_emb(positions, query, key)
        attention = self.pass_caches[depth - 1] if depth else self.attn
        return self.proj(attention(query, key, value))


class HuginnMLP(nn.Module):
    def __init__(self, config, prefix: str) -> None:
        super().__init__()
        self.fc = ReplicatedLinear(
            config.hidden_size,
            2 * config.intermediate_size,
            bias=False,
            return_bias=False,
            prefix=maybe_prefix(prefix, "fc"),
        )
        self.act = SiluAndMul()  # silu(first half) * second half
        self.proj = ReplicatedLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            return_bias=False,
            prefix=maybe_prefix(prefix, "proj"),
        )

    def forward(self, hidden_states):
        return self.proj(self.act(self.fc(hidden_states)))


class HuginnBlock(nn.Module):
    """Sandwich block: the normalized sum is the next residual."""

    def __init__(self, config, cache_config, num_passes: int, prefix: str) -> None:
        super().__init__()
        self.norm_1 = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.norm_2 = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.norm_3 = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.norm_4 = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.self_attn = HuginnAttention(
            config, cache_config, num_passes, maybe_prefix(prefix, "self_attn")
        )
        self.mlp = HuginnMLP(config, maybe_prefix(prefix, "mlp"))

    def forward(self, positions, hidden_states, depth: int = 0):
        """The fused add and norm may overwrite ``hidden_states``."""
        attended = self.self_attn(positions, self.norm_1(hidden_states), depth)
        hidden_states, _ = self.norm_2(attended, hidden_states)
        update = self.mlp(self.norm_3(hidden_states))
        hidden_states, _ = self.norm_4(update, hidden_states)
        return hidden_states
