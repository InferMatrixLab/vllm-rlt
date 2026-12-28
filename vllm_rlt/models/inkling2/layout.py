"""Loop layout for Inkling2 checkpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_rlt.core.loop_types import LoopLayout

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def inkling2_layout(model_config: ModelConfig) -> LoopLayout:
    text = model_config.hf_text_config
    return LoopLayout(
        num_loops=text.num_loop_passes,
        has_prelude=True,
        has_coda=True,
        variable_depth=text.loop_config["is_varloop"],
        self_speculation=True,
        supports_prefill_wavefront=True,
    )
