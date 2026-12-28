"""vLLM general plugin entry point."""

from __future__ import annotations

LOOP_MODELS = {
    "Inkling2LoopForConditionalGeneration": (
        "vllm_rlt.models.inkling2.model:LoopInklingForConditionalGeneration"
    ),
    "OuroForCausalLM": "vllm_rlt.models.ouro:LoopOuroForCausalLM",
    "DoryForCausalLM": "vllm_rlt.models.dory:LoopDoryForCausalLM",
    "LoopedQwen3_5ForCausalLM": "vllm_rlt.models.looped_qwen35.model:LoopQwen3_5ForCausalLM",
    "ARLoopForCausalLM": "vllm_rlt.models.arloop.model:LoopARLoopForCausalLM",
}


def register() -> None:
    from transformers import AutoConfig
    from vllm.model_executor.models import ModelRegistry

    from vllm_rlt.compat.ascend_patch import patch_ascend_additional_config
    from vllm_rlt.compat.request_patch import replace_request_class
    from vllm_rlt.models.arloop.config import ARLoopConfig
    from vllm_rlt.models.looped_qwen4 import register_looped_qwen4
    from vllm_rlt.models.ouro_config import OuroConfig

    patch_ascend_additional_config()
    replace_request_class()
    AutoConfig.register("arloop", ARLoopConfig, exist_ok=True)
    AutoConfig.register("ouro", OuroConfig, exist_ok=True)
    for architecture, target in LOOP_MODELS.items():
        ModelRegistry.register_model(architecture, target)
    register_looped_qwen4()
