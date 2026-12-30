"""Loop layout for Huginn-0125 checkpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_rlt.core.loop_types import LoopLayout

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def huginn_layout(model_config: ModelConfig) -> LoopLayout:
    return LoopLayout(
        num_loops=model_config.hf_text_config.mean_recurrence,
        has_prelude=True,
        has_coda=True,
        variable_depth=False,
    )
