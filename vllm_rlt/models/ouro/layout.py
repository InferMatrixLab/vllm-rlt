"""Loop layout for Ouro checkpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_rlt.core.loop_types import LoopLayout

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def ouro_layout(model_config: ModelConfig) -> LoopLayout:
    return LoopLayout(
        num_loops=model_config.hf_text_config.total_ut_steps,
        has_prelude=False,
        has_coda=False,
        variable_depth=True,
        early_exit=True,
        self_speculation=True,
        prefer_running_core=True,
        full_input_admission=True,
        async_core_lookahead=True,
    )
