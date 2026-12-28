"""Loop layout for Looped Qwen3.8-27B checkpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_rlt.core.loop_types import LoopLayout
from vllm_rlt.models.looped_qwen35.config import resolve_looped_qwen_num_passes

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def looped_qwen35_layout(model_config: ModelConfig) -> LoopLayout:
    passes = resolve_looped_qwen_num_passes(model_config)
    return LoopLayout(
        num_loops=passes,
        has_prelude=True,
        has_coda=True,
        variable_depth=passes > 1,
    )
