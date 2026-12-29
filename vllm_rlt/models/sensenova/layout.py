"""Capabilities derived from the SenseNova checkpoint layout."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_rlt.core.loop_types import LoopLayout
from vllm_rlt.models.sensenova import VL_ARCHITECTURE

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def sensenova_layout(model_config: ModelConfig) -> LoopLayout:
    return LoopLayout(
        num_loops=model_config.hf_config.loop_settings["eval_count"],
        has_prelude=True,
        has_coda=True,
        variable_depth=False,
        prefer_running_core=True,
        supports_multimodal=model_config.architecture == VL_ARCHITECTURE,
        supports_prefill_wavefront=supports_sensenova_cross_depth(model_config),
    )


def supports_sensenova_cross_depth(model_config: ModelConfig) -> bool:
    if not getattr(model_config.hf_text_config, "sensenova_layer_visits", None):
        return False
    loop = model_config.hf_config.loop_settings
    mhc = getattr(model_config.hf_config, "mhc", None)
    return mhc is not None and all(mhc[key] == loop[key] for key in ("start", "end"))
