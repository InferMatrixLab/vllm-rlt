"""Huginn-0125 (``RavenForCausalLM``): 2 Prelude, 4 recurrent Core and 2 Coda blocks.

This module builds the model and loads its checkpoint. The loop forward is not
implemented yet.
"""

import math
from typing import cast

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import maybe_prefix
from vllm.platforms import current_platform

from vllm_rlt.models.huginn_layers import HuginnBlock
from vllm_rlt.models.huginn_limits import MAX_POSITIONS


class _HuginnBackbone(nn.Module):
    def __init__(self, config, cache_config, prefix: str, fused_norm: bool) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=maybe_prefix(prefix, "embed_tokens")
        )
        first_core = config.n_layers_in_prelude
        first_coda = first_core + config.n_layers_in_recurrent_block
        # One index per physical block, so each attention name holds a unique layer index.
        self.layers = nn.ModuleList(
            HuginnBlock(
                config,
                cache_config,
                config.mean_recurrence if first_core <= index < first_coda else 1,
                maybe_prefix(prefix, f"layers.{index}"),
                fused_norm,
            )
            for index in range(config.num_hidden_layers)
        )
        self.adapter = ReplicatedLinear(
            2 * config.hidden_size,
            config.hidden_size,
            bias=False,
            return_bias=False,
            prefix=maybe_prefix(prefix, "adapter"),
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.norm_eps)  # Raven ln_f, used twice


class HuginnForCausalLM(nn.Module):
    rlt_loop_ops = True
    rlt_core_samples = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        config.check_supported()
        if vllm_config.model_config.max_model_len > MAX_POSITIONS:
            raise ValueError(f"Huginn supports max_model_len <= {MAX_POSITIONS}")
        options = vllm_config.additional_config
        fused_norm = options.get("huginn_fused_norm", False) if isinstance(options, dict) else False
        if type(fused_norm) is not bool:
            raise ValueError("huginn_fused_norm must be a boolean")
        self.config = config
        self.model = _HuginnBackbone(
            config, vllm_config.cache_config, maybe_prefix(prefix, "model"), fused_norm
        )
        lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            bias=False,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.lm_head = lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = LogitsProcessor(config.vocab_size)
        if current_platform.is_cuda():
            # Head size 96 was only confirmed for FlashAttention.
            backend = self._blocks()[0].self_attn.attn.get_attn_backend().get_name()
            if backend != "FLASH_ATTN":
                raise ValueError(f"Huginn requires --attention-backend FLASH_ATTN, got {backend}")

    def _blocks(self) -> list[HuginnBlock]:
        return cast(list[HuginnBlock], list(self.model.layers))

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        # vLLM inspects this signature while it resolves the model's runner type.
        raise NotImplementedError("the Huginn loop forward is not implemented yet")

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids) * math.sqrt(self.config.hidden_size)

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)

    def _checkpoint_name_map(self) -> dict[str, str]:
        """Map checkpoint tensors to parameters, without the two checked separately."""
        config = self.config
        names = {
            "transformer.wte.weight": "model.embed_tokens.weight",
            "transformer.adapter.weight": "model.adapter.weight",
            "transformer.ln_f.weight": "model.norm.weight",
        }
        block_names = {
            **{f"norm_{i}.weight": f"norm_{i}.weight" for i in range(1, 5)},
            "attn.Wqkv.weight": "self_attn.qkv.weight",
            "attn.qk_bias": "self_attn.qk_bias",
            "attn.proj.weight": "self_attn.proj.weight",
            "mlp.fc.weight": "mlp.fc.weight",
            "mlp.proj.weight": "mlp.proj.weight",
        }
        index = 0
        for group, count in (
            ("prelude", config.n_layers_in_prelude),
            ("core_block", config.n_layers_in_recurrent_block),
            ("coda", config.n_layers_in_coda),
        ):
            for local in range(count):
                for source, target in block_names.items():
                    names[f"transformer.{group}.{local}.{source}"] = (
                        f"model.layers.{index}.{target}"
                    )
                index += 1
        return names

    def load_weights(self, weights):
        """Load a Raven checkpoint; every tensor must appear exactly once."""
        names = self._checkpoint_name_map()
        expected = {*names, "freqs_cis", "lm_head.weight"}
        parameters = dict(self.named_parameters())
        seen: set[str] = set()
        loaded: set[str] = set()
        head = None
        for name, tensor in weights:
            if name not in expected or name in seen:
                raise ValueError(f"unexpected or duplicate Huginn weight {name}")
            seen.add(name)
            if name == "freqs_cis":
                self._load_rope_table(tensor)
                continue
            if name == "lm_head.weight":
                head = tensor.to(self.model.embed_tokens.weight.dtype, copy=True)
                continue
            target = names[name]
            parameter = parameters[target]
            shape = tuple(parameter.shape)
            if target.endswith("qk_bias"):
                shape = (shape[0], 1, *shape[1:])  # stored as [2, 1, heads, head_dim]
            if tuple(tensor.shape) != shape:
                raise ValueError(f"{name}: expected {shape}, got {tuple(tensor.shape)}")
            tensor = tensor.reshape(parameter.shape)
            getattr(parameter, "weight_loader", default_weight_loader)(parameter, tensor)
            loaded.add(target)
        if missing := expected - seen:
            raise ValueError(f"missing Huginn weights: {sorted(missing)}")
        embedding = cast(torch.Tensor, self.model.embed_tokens.weight)
        if head is None or not torch.equal(head.to(embedding.device), embedding):
            raise ValueError("lm_head.weight differs from the tied embedding")
        return loaded

    def _load_rope_table(self, table: torch.Tensor) -> None:
        """Check the checkpoint's ``freqs_cis`` and use it as the RoPE table.

        vLLM builds its table on the load device, which need not match Raven's CPU
        values bit for bit, so the check compares with a CPU reference instead.
        """
        head_dim = self.config.head_dim
        if tuple(table.shape) != (1, MAX_POSITIONS, 1, head_dim // 2, 2):
            raise ValueError(f"unexpected freqs_cis shape {tuple(table.shape)}")
        exponent = torch.arange(0, head_dim, 2, dtype=torch.float32, device="cpu") / head_dim
        inverse = 1.0 / (float(self.config.rope_base) ** exponent)
        positions = torch.arange(MAX_POSITIONS, dtype=torch.float32, device="cpu")
        angles = torch.outer(positions, inverse)
        reference = torch.cat((angles.cos(), angles.sin()), dim=-1)  # vLLM layout [4096, 96]
        stored = table.to("cpu", torch.float32)[0, :, 0]  # [4096, 48, (cos, sin)]
        stored = torch.cat((stored[..., 0], stored[..., 1]), dim=-1)
        error = (stored - reference).abs().max().item()
        if not error <= 1e-6:  # also rejects NaN
            raise ValueError(f"checkpoint freqs_cis differs from the CPU reference by {error}")
        for block in self._blocks():
            cache = block.self_attn.rotary_emb.cos_sin_cache
            if cache.dtype != torch.float32:
                raise ValueError(f"the RoPE table must be FP32, got {cache.dtype}")
            cache.copy_(stored)
