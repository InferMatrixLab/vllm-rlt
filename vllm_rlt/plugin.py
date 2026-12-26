"""vLLM general plugin entry point."""


def register_loop_layouts() -> None:
    """Register layout builders without loading vLLM or model layers."""
    from vllm_rlt.core.loop_types import register_loop_layout
    from vllm_rlt.models.arloop.layout import arloop_layout
    from vllm_rlt.models.dory_layout import dory_layout
    from vllm_rlt.models.inkling2.layout import inkling2_layout
    from vllm_rlt.models.looped_qwen35.config import LOOPED_QWEN_ARCH, looped_qwen35_layout
    from vllm_rlt.models.ouro_layout import ouro_layout

    register_loop_layout("Inkling2LoopForConditionalGeneration", inkling2_layout)
    register_loop_layout("OuroForCausalLM", ouro_layout)
    register_loop_layout("DoryForCausalLM", dory_layout)
    register_loop_layout(LOOPED_QWEN_ARCH, looped_qwen35_layout)
    register_loop_layout("ARLoopForCausalLM", arloop_layout)


def register() -> None:
    from transformers import AutoConfig
    from vllm.model_executor.models import ModelRegistry

    from vllm_rlt.compat.ascend_patch import patch_ascend_additional_config
    from vllm_rlt.compat.request_patch import replace_request_class
    from vllm_rlt.models.arloop.config import ARLoopConfig
    from vllm_rlt.models.ouro_config import OuroConfig

    register_loop_layouts()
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
    ModelRegistry.register_model(
        "LoopedQwen3_5ForCausalLM",
        "vllm_rlt.models.looped_qwen35.model:LoopQwen3_5ForCausalLM",
    )
    ModelRegistry.register_model(
        "ARLoopForCausalLM",
        "vllm_rlt.models.arloop.model:LoopARLoopForCausalLM",
    )
