"""vLLM general plugin entry point."""


def register() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import register_model_config
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    from vllm_rlt.compat.request_patch import replace_request_class
    from vllm_rlt.models.huginn.config import HuginnRavenConfig
    from vllm_rlt.models.huginn.runtime import HuginnConfigHook

    replace_request_class()
    # huginn_raven is unknown to transformers; this avoids running the Hub's Python files.
    _CONFIG_REGISTRY["huginn_raven"] = HuginnRavenConfig
    ModelRegistry.register_model(
        "RavenForCausalLM", "vllm_rlt.models.huginn.model:HuginnForCausalLM"
    )
    register_model_config("RavenForCausalLM", HuginnConfigHook)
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
