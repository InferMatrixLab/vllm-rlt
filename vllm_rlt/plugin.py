"""vLLM general plugin entry point."""


def register() -> None:
    from vllm.model_executor.models import ModelRegistry

    from vllm_rlt.compat.ascend_patch import patch_ascend_additional_config
    from vllm_rlt.compat.request_patch import replace_request_class

    patch_ascend_additional_config()
    replace_request_class()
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
