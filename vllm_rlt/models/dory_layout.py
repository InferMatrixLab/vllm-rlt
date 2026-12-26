"""Loop layout for Dory checkpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_rlt.core.loop_types import LoopLayout

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def dory_layout(model_config: ModelConfig) -> LoopLayout:
    text = model_config.hf_text_config
    return LoopLayout(
        num_loops=text.n_recurrent_loops,
        has_prelude=text.n_input_layers > 0,
        has_coda=text.n_output_layers > 0,
        variable_depth=False,
    )
