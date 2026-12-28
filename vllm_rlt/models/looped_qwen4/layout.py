"""Loop layout for Looped Qwen4 checkpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_rlt.core.loop_types import LoopLayout
from vllm_rlt.models.looped_qwen4.config import resolve_looped_qwen4_num_passes

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def looped_qwen4_layout(model_config: ModelConfig) -> LoopLayout:
    return LoopLayout(
        num_loops=resolve_looped_qwen4_num_passes(model_config),
        has_prelude=True,
        has_coda=True,
        variable_depth=False,
    )
