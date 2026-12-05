"""Looped Qwen3.8-27B adapter package for vLLM-RLT."""

from vllm_rlt.models.looped_qwen35.config import (
    LOOPED_QWEN_ARCH,
    LoopedQwen3_5Config,
    is_looped_qwen_model_config,
    resolve_looped_qwen_config,
    resolve_looped_qwen_num_passes,
)
from vllm_rlt.models.looped_qwen35.model import LoopQwen3_5ForCausalLM, LoopQwen3_5Model

__all__ = [
    "LOOPED_QWEN_ARCH",
    "LoopedQwen3_5Config",
    "LoopQwen3_5ForCausalLM",
    "LoopQwen3_5Model",
    "is_looped_qwen_model_config",
    "resolve_looped_qwen_config",
    "resolve_looped_qwen_num_passes",
]
