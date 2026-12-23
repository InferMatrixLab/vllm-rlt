"""Lightweight Hugging Face configuration for ARLoop (0.6B & 1.2B/1.3B).

Kept separate from ``vllm_rlt.models.arloop.model`` so ``vllm_rlt.plugin.register``
can register ``model_type="arloop"`` without importing ``torch`` or vLLM model
layers during plugin discovery.
"""

from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig

_VE_GATE_CHANNELS = 32


class ARLoopConfig(PretrainedConfig):
    """Hugging Face configuration for ARLoop (0.6B & 1.2B/1.3B)."""

    model_type = "arloop"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 49152,
        hidden_size: int = 2048,
        intermediate_size: int = 5632,
        physical_layers: int = 24,
        loop_count: int = 3,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 4,
        max_position_embeddings: int = 4096,
        rope_theta: float = 50000.0,
        rope_condense_ratio: int = 1,
        rms_norm_eps: float = 1e-5,
        attnres_block_size: int = 24,
        sw_blocks: int = 3,
        qk_norm: bool = True,
        embedding_scale: float = 1.0,
        logit_softcap: float | None = None,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("num_hidden_layers", None)
        kwargs["tie_word_embeddings"] = True
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.physical_layers = physical_layers
        self.loop_count = loop_count
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rope_condense_ratio = rope_condense_ratio
        self.rms_norm_eps = rms_norm_eps
        self.attnres_block_size = attnres_block_size
        self.sw_blocks = sw_blocks
        self.qk_norm = qk_norm
        self.embedding_scale = embedding_scale
        self.logit_softcap = logit_softcap
        self.use_cache = use_cache
        self.num_hidden_layers = physical_layers * loop_count
        self.head_dim = hidden_size // num_attention_heads

        if physical_layers < 1 or loop_count < 1:
            raise ValueError("physical_layers and loop_count must be positive")
        if hidden_size % num_attention_heads or num_attention_heads % num_key_value_heads:
            raise ValueError("Invalid grouped-query attention dimensions")
        if self.head_dim % 2 or hidden_size < _VE_GATE_CHANNELS:
            raise ValueError("RoPE needs even head_dim; value gating needs hidden_size >= 32")
        if attnres_block_size < 2 or attnres_block_size % 2 or sw_blocks < 1:
            raise ValueError("Invalid residual block/window size")


def supports_grouped_core(config: Any, options: Any = None) -> bool:
    """Gate both the scheduler and adapter on the same three-pass decode contract."""
    if getattr(config.model_config, "hf_text_config", None) is None:
        return False
    if not getattr(getattr(config, "scheduler_config", None), "async_scheduling", False):
        return False
    from vllm.platforms import current_platform

    if options is None:
        from vllm_rlt.config import LoopRuntimeConfig

        options = LoopRuntimeConfig.from_additional_config(config.additional_config)
    model = config.model_config
    parallel = config.parallel_config
    return (
        current_platform.device_type == "npu"
        and options.cross_depth_decode
        and options.scheduler_enable_cross_depth
        and not options.self_speculation
        and not options.decode_pipeline
        and model.hf_text_config.loop_count == 3
        and not getattr(model, "enable_sleep_mode", False)
        and getattr(model, "quantization", None) is None
        and getattr(getattr(config, "cache_config", None), "cache_dtype", "auto")
        in ("auto", "bfloat16", "float16")
        and getattr(parallel, "world_size", 1) == 1
        and parallel.tensor_parallel_size == 1
        and getattr(parallel, "pipeline_parallel_size", 1) == 1
        and getattr(parallel, "data_parallel_size", 1) == 1
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and not parallel.use_ubatching
        and config.kv_transfer_config is None
        and config.lora_config is None
        and config.speculative_config is None
        and not getattr(model, "enable_return_routed_experts", False)
    )
