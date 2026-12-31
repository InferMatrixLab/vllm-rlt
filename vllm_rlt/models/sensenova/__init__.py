"""SenseNova Loop text adapter."""

SENSENOVA_ARCH = "SenseNovaLoopForConditionalGeneration"
SENSENOVA_TEXT_ARCHITECTURES = (SENSENOVA_ARCH, "Qwen3_5LoopForConditionalGeneration")
VL_ARCHITECTURE = "SenseNovaLoopVLForConditionalGeneration"


def register_sensenova() -> None:
    from transformers import AutoConfig
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_rlt.models.sensenova.config import (
        MODEL_TYPE,
        SenseNovaLoopConfig,
        SenseNovaLoopRuntimeConfig,
    )

    AutoConfig.register(MODEL_TYPE, SenseNovaLoopConfig, exist_ok=True)
    for architecture in (*SENSENOVA_TEXT_ARCHITECTURES, VL_ARCHITECTURE):
        MODELS_CONFIG_MAP[architecture] = SenseNovaLoopRuntimeConfig
