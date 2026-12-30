"""Loop layout for Nanbeige4.2-3B checkpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_rlt.core.loop_types import LoopLayout

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def nanbeige_layout(model_config: ModelConfig) -> LoopLayout:
    text = model_config.hf_text_config
    return LoopLayout(
        num_loops=max(getattr(text, "num_loops", 1), 1),
        has_prelude=False,
        has_coda=False,
        variable_depth=False,
    )
