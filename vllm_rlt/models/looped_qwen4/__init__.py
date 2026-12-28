"""Looped Qwen4 adapter package and vLLM registration helper."""

from __future__ import annotations

LOOPED_QWEN4_MODELS: dict[str, str] = {
    "LoopedQwen4ExpForCausalLM": "vllm_rlt.models.looped_qwen4.model:LoopedQwen4ExpForCausalLM",
    "LoopedQwen4ExpForConditionalGeneration": (
        "vllm_rlt.models.looped_qwen4.model:LoopedQwen4ExpForConditionalGeneration"
    ),
    "LoopedQwen4MoeForCausalLM": "vllm_rlt.models.looped_qwen4.model:LoopedQwen4ExpForCausalLM",
    "LoopedQwen4MoeForConditionalGeneration": (
        "vllm_rlt.models.looped_qwen4.model:LoopedQwen4ExpForConditionalGeneration"
    ),
}


def register_looped_qwen4() -> None:
    """Register the Qwen4 config hooks and PLE n-gram fields."""
    from vllm.config.engram import _NGRAM_LAYER_FIELDS
    from vllm.model_executor.models.config import (
        Qwen4ExpForConditionalGenerationConfig,
        register_model_config,
    )

    ple_field = _NGRAM_LAYER_FIELDS["Qwen4ExpForCausalLM"]
    for arch in LOOPED_QWEN4_MODELS:
        register_model_config(arch, Qwen4ExpForConditionalGenerationConfig)
        _NGRAM_LAYER_FIELDS[arch] = ple_field
