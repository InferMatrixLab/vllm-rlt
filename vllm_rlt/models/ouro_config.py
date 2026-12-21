"""Lightweight Hugging Face configuration for Ouro.

Kept separate from ``vllm_rlt.models.ouro`` so ``vllm_rlt.plugin.register``
can register ``model_type="ouro"`` without importing ``torch`` or vLLM model
layers during plugin discovery.
"""

from __future__ import annotations

from typing import Any

from transformers.configuration_utils import PretrainedConfig


class OuroConfig(PretrainedConfig):
    """Hugging Face configuration for Ouro checkpoints."""

    model_type = "ouro"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 4096,
        intermediate_size: int = 22016,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: int | None = 32,
        hidden_act: str = "silu",
        max_position_embeddings: int = 32768,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        tie_word_embeddings: bool = False,
        rope_theta: float | None = None,
        rope_scaling: dict[str, Any] | None = None,
        use_sliding_window: bool = False,
        sliding_window: int | None = 4096,
        max_window_layers: int = 28,
        layer_types: list[str] | None = None,
        attention_dropout: float = 0.0,
        total_ut_steps: int = 4,
        early_exit_threshold: float = 1.0,
        **kwargs: Any,
    ) -> None:
        if total_ut_steps < 1:
            raise ValueError(f"total_ut_steps must be positive, got {total_ut_steps}")
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = (
            num_attention_heads if num_key_value_heads is None else num_key_value_heads
        )
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        if rope_theta is None:
            rope_params = getattr(self, "rope_parameters", None)
            rope_theta = rope_params.get("rope_theta", 10000.0) if rope_params else 10000.0
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window if use_sliding_window else None
        self.max_window_layers = max_window_layers
        self.attention_dropout = attention_dropout
        self.total_ut_steps = total_ut_steps
        self.early_exit_threshold = early_exit_threshold
        self.layer_types = (
            layer_types
            if layer_types is not None
            else [
                "sliding_attention"
                if self.sliding_window is not None and i >= max_window_layers
                else "full_attention"
                for i in range(num_hidden_layers)
            ]
        )

        self.standardize_rope_params()
        self.validate_rope()
        self.validate_layer_type()
