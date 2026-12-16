"""vLLM general plugin entry point."""


def register() -> None:
    from transformers import AutoConfig
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    from vllm_rlt.compat.ascend_patch import patch_ascend_additional_config
    from vllm_rlt.compat.request_patch import replace_request_class
    from vllm_rlt.models.arloop.config import ARLoopConfig
    from vllm_rlt.models.ouro_config import OuroConfig
    from vllm_rlt.models.sensenova.config import (
        ARCHITECTURE,
        MODEL_TYPE,
        SenseNovaLoopConfig,
        SenseNovaLoopRuntimeConfig,
    )

    patch_ascend_additional_config()
    replace_request_class()
    AutoConfig.register("arloop", ARLoopConfig, exist_ok=True)
    AutoConfig.register("ouro", OuroConfig, exist_ok=True)
    ModelRegistry.register_model(
        "Inkling2LoopForConditionalGeneration",
        "vllm_rlt.models.inkling2.model:LoopInklingForConditionalGeneration",
    )
    ModelRegistry.register_model("OuroForCausalLM", "vllm_rlt.models.ouro:LoopOuroForCausalLM")
    ModelRegistry.register_model("DoryForCausalLM", "vllm_rlt.models.dory:LoopDoryForCausalLM")
    _CONFIG_REGISTRY[MODEL_TYPE] = SenseNovaLoopConfig
    MODELS_CONFIG_MAP[ARCHITECTURE] = SenseNovaLoopRuntimeConfig
    ModelRegistry.register_model(
        ARCHITECTURE, "vllm_rlt.models.sensenova.model:LoopSenseNovaForConditionalGeneration"
    )
    ModelRegistry.register_model(
        "LoopedQwen3_5ForCausalLM",
        "vllm_rlt.models.looped_qwen35.model:LoopQwen3_5ForCausalLM",
    )
    ModelRegistry.register_model(
        "ARLoopForCausalLM",
        "vllm_rlt.models.arloop.model:LoopARLoopForCausalLM",
    )
