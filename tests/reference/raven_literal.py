# SPDX-License-Identifier: Apache-2.0
"""Literal copy of the Raven equations, used to check the dense Huginn oracle.

Vendored from the Hugging Face repository ``tomg-group-umd/huginn-0125``,
revision ``bb6621b65e90b6a4b9b29ef88dc83866d450470c``, file
``raven_modeling_minimal.py`` (sha256
``a1d447da93c605a6dc11fbc17cbc7185663f4a41ae12335b34b5847edf0f84aa``).
The model card at that revision declares ``license: apache-2.0``.

``RMSNorm``, ``GatedMLP``, ``SandwichBlock``, ``precompute_freqs_cis`` and
``apply_rotary_emb_complex_like`` keep the upstream equations. Modified for this
repository: autocast guards, KV caches, attention masks, training paths and the
Hugging Face wrappers are removed, and ``RavenLiteral`` returns the state and
logits at several pass counts.

This module must not import the oracle it checks.
"""

import math

import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return self._norm(x.float()).type_as(x) * self.weight


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0) -> Tensor:
    inv_freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    t = torch.arange(end, dtype=torch.float32, device=inv_freqs.device)
    freqs = torch.outer(t, inv_freqs).float()
    return torch.stack(
        [torch.cos(freqs)[None, :, None, :], torch.sin(freqs)[None, :, None, :]], dim=4
    )


def apply_rotary_emb_complex_like(q: Tensor, k: Tensor, freqs_cis: Tensor) -> tuple[Tensor, Tensor]:
    qk_r2 = torch.cat([q, k], dim=2).unflatten(dim=-1, sizes=(-1, 2)).float()
    rotated_qk_r2 = torch.stack(
        [
            qk_r2[..., 0] * freqs_cis[..., 0] - qk_r2[..., 1] * freqs_cis[..., 1],
            qk_r2[..., 1] * freqs_cis[..., 0] + qk_r2[..., 0] * freqs_cis[..., 1],
        ],
        -1,
    ).flatten(3)
    return torch.split(rotated_qk_r2.type_as(q), q.shape[2], dim=2)


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.chunks = [n_embd, n_embd, n_embd]
        self.Wqkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.qk_bias = nn.Parameter(torch.zeros(2, 1, n_head, self.head_dim))
        self.proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x: Tensor, freqs_cis: Tensor) -> Tensor:
        B, S, E = x.shape
        q, k, v = self.Wqkv(x).split(self.chunks, dim=2)
        q = q.view(B, S, self.n_head, self.head_dim)
        k = k.view(B, S, self.n_head, self.head_dim)
        v = v.view(B, S, self.n_head, self.head_dim)
        q_bias, k_bias = self.qk_bias.split(1, dim=0)
        q, k = (q + q_bias).to(q.dtype), (k + k_bias).to(q.dtype)
        q, k = apply_rotary_emb_complex_like(q, k, freqs_cis=freqs_cis)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        y = y.transpose(1, 2).reshape(B, S, E).contiguous()
        return self.proj(y)


class GatedMLP(nn.Module):
    def __init__(self, n_embd: int, intermediate_size: int) -> None:
        super().__init__()
        self.fc = nn.Linear(n_embd, intermediate_size * 2, bias=False)
        self.proj = nn.Linear(intermediate_size, n_embd, bias=False)
        self.nonlin = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        x_fc_1, x_fc_2 = self.fc(x).chunk(2, dim=-1)
        x = self.nonlin(x_fc_1) * x_fc_2
        return self.proj(x)


class SandwichBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int, intermediate_size: int, norm_eps: float):
        super().__init__()
        self.norm_1 = RMSNorm(n_embd, eps=norm_eps)
        self.attn = CausalSelfAttention(n_embd, n_head)
        self.norm_2 = RMSNorm(n_embd, eps=norm_eps)
        self.mlp = GatedMLP(n_embd, intermediate_size)
        self.norm_3 = RMSNorm(n_embd, eps=norm_eps)
        self.norm_4 = RMSNorm(n_embd, eps=norm_eps)

    def forward(self, x: Tensor, freqs_cis: Tensor) -> Tensor:
        attn_out = self.attn(self.norm_1(x), freqs_cis)
        x = self.norm_2(attn_out + x)
        x = self.norm_4(self.mlp(self.norm_3(x)) + x)
        return x


class RavenLiteral(nn.Module):
    """``RavenForCausalLM.forward`` on a full sequence, with Raven's parameter names."""

    def __init__(
        self,
        *,
        n_embd: int,
        n_heads: int,
        intermediate_size: int,
        vocab_size: int,
        n_layers_in_prelude: int,
        n_layers_in_recurrent_block: int,
        n_layers_in_coda: int,
        norm_eps: float = 1e-6,
        rope_base: float = 50_000.0,
        block_size: int = 4096,
    ) -> None:
        super().__init__()

        def blocks(count):
            return nn.ModuleList(
                SandwichBlock(n_embd, n_heads, intermediate_size, norm_eps) for _ in range(count)
            )

        self.emb_scale = math.sqrt(n_embd)
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(vocab_size, n_embd),
                prelude=blocks(n_layers_in_prelude),
                adapter=nn.Linear(2 * n_embd, n_embd, bias=False),
                core_block=blocks(n_layers_in_recurrent_block),
                coda=blocks(n_layers_in_coda),
                ln_f=RMSNorm(n_embd, eps=norm_eps),  # used twice
            )
        )
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.transformer["wte"].weight
        self.register_buffer(
            "freqs_cis", precompute_freqs_cis(n_embd // n_heads, block_size, rope_base), False
        )

    @torch.inference_mode()
    def forward(self, tokens: Tensor, initial_state: Tensor, depths) -> dict:
        """Return ``pass -> (core state before ln_f, logits)`` for ``tokens`` of shape [S]."""
        input_ids = tokens[None]
        freqs_cis = self.freqs_cis[:, : input_ids.shape[1]]
        input_embeds = self.transformer["wte"](input_ids) * self.emb_scale
        for block in self.transformer["prelude"]:
            input_embeds = block(input_embeds, freqs_cis)

        x = initial_state[None].clone()
        outputs = {}
        for step in range(1, max(depths) + 1):
            x = self.transformer["adapter"](torch.cat([x, input_embeds], dim=-1))
            for block in self.transformer["core_block"]:
                x = block(x, freqs_cis)
            if step in depths:
                y = self.transformer["ln_f"](x)
                for block in self.transformer["coda"]:
                    y = block(y, freqs_cis)
                y = self.transformer["ln_f"](y)
                outputs[step] = (x[0].clone(), self.lm_head(y).float()[0])
        return outputs
