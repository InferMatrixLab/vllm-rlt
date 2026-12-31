"""vLLM general plugin entry point."""

from __future__ import annotations

from collections.abc import Iterable

from vllm_rlt.core.loop_types import LoopLayoutBuilder, register_loop_layout
from vllm_rlt.models.arloop.layout import arloop_layout
from vllm_rlt.models.dory.layout import dory_layout
from vllm_rlt.models.glm_loop.layout import glm_loop_layout
from vllm_rlt.models.inkling2.layout import inkling2_layout
from vllm_rlt.models.looped_qwen4 import LOOPED_QWEN4_MODELS
from vllm_rlt.models.looped_qwen4.layout import looped_qwen4_layout
from vllm_rlt.models.looped_qwen35.config import LOOPED_QWEN_ARCH
from vllm_rlt.models.looped_qwen35.layout import looped_qwen35_layout
from vllm_rlt.models.nanbeige.layout import nanbeige_layout
from vllm_rlt.models.ouro.layout import ouro_layout
from vllm_rlt.models.sensenova import SENSENOVA_ARCH, VL_ARCHITECTURE
from vllm_rlt.models.sensenova.layout import sensenova_layout

_GLM_CLASSES = {
    "GlmLoopForCausalLM": "LoopGlmForCausalLM",
    "GlmLoopForConditionalGeneration": "LoopGlmForConditionalGeneration",
}

LOOP_MODELS: dict[str, tuple[str, LoopLayoutBuilder]] = {
    "Inkling2LoopForConditionalGeneration": (
        "vllm_rlt.models.inkling2.model:LoopInklingForConditionalGeneration",
        inkling2_layout,
    ),
    "OuroForCausalLM": ("vllm_rlt.models.ouro.model:LoopOuroForCausalLM", ouro_layout),
    "DoryForCausalLM": ("vllm_rlt.models.dory.model:LoopDoryForCausalLM", dory_layout),
    LOOPED_QWEN_ARCH: (
        "vllm_rlt.models.looped_qwen35.model:LoopQwen3_5ForCausalLM",
        looped_qwen35_layout,
    ),
    **{arch: (path, looped_qwen4_layout) for arch, path in LOOPED_QWEN4_MODELS.items()},
    "ARLoopForCausalLM": ("vllm_rlt.models.arloop.model:LoopARLoopForCausalLM", arloop_layout),
    "NanbeigeForCausalLM": (
        "vllm_rlt.models.nanbeige.model:LoopNanbeigeForCausalLM",
        nanbeige_layout,
    ),
    **{
        arch: (f"vllm_rlt.models.glm_loop.model:{name}", glm_loop_layout)
        for arch, name in _GLM_CLASSES.items()
    },
    SENSENOVA_ARCH: (
        "vllm_rlt.models.sensenova.model:LoopSenseNovaForConditionalGeneration",
        sensenova_layout,
    ),
    VL_ARCHITECTURE: (
        "vllm_rlt.models.sensenova.multimodal:SenseNovaLoopVLForConditionalGeneration",
        sensenova_layout,
    ),
}


def register_loop_layouts() -> None:
    """Register layout builders without loading vLLM or model layers."""
    for architecture, (_, layout_builder) in LOOP_MODELS.items():
        register_loop_layout(architecture, layout_builder)


def _register_models(architectures: Iterable[str]) -> None:
    """Resolve lazy model paths at registration time, after platform discovery."""
    from vllm.model_executor.models import ModelRegistry
    from vllm.platforms import current_platform

    is_npu = getattr(current_platform, "device_type", None) == "npu"
    for architecture in architectures:
        path, _ = LOOP_MODELS[architecture]
        if is_npu and architecture in _GLM_CLASSES:
            path = f"vllm_rlt.models.glm_loop.npu_model:{_GLM_CLASSES[architecture]}"
        ModelRegistry.register_model(architecture, path)


def register_glm_models() -> None:
    """Restore only the GLM targets if the native Ascend plugin registered last."""
    _register_models(_GLM_CLASSES)


def register() -> None:
    from transformers import AutoConfig

    from vllm_rlt.compat.ascend_patch import patch_ascend_additional_config
    from vllm_rlt.compat.dp_patch import patch_dp_engine_core
    from vllm_rlt.compat.output_patch import patch_output_processor
    from vllm_rlt.compat.request_patch import replace_request_class
    from vllm_rlt.models.arloop.config import ARLoopConfig
    from vllm_rlt.models.looped_qwen4 import register_looped_qwen4
    from vllm_rlt.models.ouro.config import OuroConfig
    from vllm_rlt.models.sensenova import register_sensenova

    register_loop_layouts()
    patch_ascend_additional_config()
    patch_dp_engine_core()
    replace_request_class()
    patch_output_processor()
    AutoConfig.register("arloop", ARLoopConfig, exist_ok=True)
    AutoConfig.register("ouro", OuroConfig, exist_ok=True)
    _register_models(LOOP_MODELS)
    register_looped_qwen4()
    register_sensenova()
