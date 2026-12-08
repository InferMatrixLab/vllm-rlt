"""vLLM general plugin entry point."""


def register() -> None:
    from vllm.model_executor.models import ModelRegistry

    from vllm_rlt.compat.request_patch import replace_request_class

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
    # vLLM loads connector classes lazily. Registration is best-effort so the
    # plugin remains importable with the CPU test stub and with older vLLM builds
    # that only support ``kv_connector_module_path``.
    try:
        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

        try:
            KVConnectorFactory.register_connector(
                "HcclConnector", "vllm_rlt.kv_transfer.hccl_connector", "HcclConnector"
            )
        except ValueError:
            pass
    except (ImportError, AttributeError):
        pass
