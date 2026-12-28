"""Loop layout for ARLoop checkpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_rlt.core.loop_types import LoopLayout

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def arloop_layout(model_config: ModelConfig) -> LoopLayout:
    loops = model_config.hf_text_config.loop_count
    return LoopLayout(
        num_loops=loops,
        has_prelude=False,
        has_coda=False,
        variable_depth=False,
        async_core_lookahead=loops > 1,
    )
