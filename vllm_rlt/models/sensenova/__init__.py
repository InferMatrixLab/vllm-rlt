"""SenseNova Loop text adapter."""

SENSENOVA_ARCH = "SenseNovaLoopForConditionalGeneration"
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
    MODELS_CONFIG_MAP[SENSENOVA_ARCH] = SenseNovaLoopRuntimeConfig
    MODELS_CONFIG_MAP[VL_ARCHITECTURE] = SenseNovaLoopRuntimeConfig
