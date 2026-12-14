"""Looped Qwen3.8-27B adapter package for vLLM-RLT."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm_rlt.models.looped_qwen35.config import (
    LOOPED_QWEN_ARCH,
    LoopedQwen3_5Config,
    is_looped_qwen_model_config,
    resolve_looped_qwen_config,
    resolve_looped_qwen_num_passes,
)

if TYPE_CHECKING:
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


def __getattr__(name: str) -> Any:
    if name in ("LoopQwen3_5ForCausalLM", "LoopQwen3_5Model"):
        from vllm_rlt.models.looped_qwen35 import model as _model

        return getattr(_model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
