"""Refuse engine configurations Huginn has not been qualified for.

One check, in the architecture's config hook, while vLLM builds the engine config and
before any weight is loaded. The hook also runs under another scheduler or worker, so
it requires RLT's. What RLT itself refuses is not repeated here.
"""

from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_rlt.models.huginn.limits import MAX_POSITIONS

_DEPTH = 32
_SCHEDULERS = (
    "vllm_rlt.core.scheduler.LoopScheduler",
    "vllm_rlt.core.async_scheduler.LoopAsyncScheduler",
)
_WORKER = "vllm_rlt.worker.gpu_worker.LoopWorker"
_PARALLEL_SIZES = {
    "tensor_parallel_size": "--tensor-parallel-size",
    "pipeline_parallel_size": "--pipeline-parallel-size",
    "data_parallel_size": "--data-parallel-size",
    "prefill_context_parallel_size": "--prefill-context-parallel-size",
    "decode_context_parallel_size": "--decode-context-parallel-size",
}


def _class_path(value):
    """``scheduler_cls`` may be the class itself instead of its dotted name."""
    return f"{value.__module__}.{value.__qualname__}" if isinstance(value, type) else value


def validate_huginn_runtime(vllm_config) -> None:
    """Raise ``ValueError`` naming every unsupported option in ``vllm_config``."""
    model, parallel = vllm_config.model_config, vllm_config.parallel_config
    cache, scheduler = vllm_config.cache_config, vllm_config.scheduler_config
    problems = []

    # --runner pooling, and --convert embed or classify, which resolve to it.
    if model.runner_type != "generate":
        problems.append(f"--runner must be generate, got {model.runner_type}")
    depth = model.hf_text_config.mean_recurrence
    if depth != _DEPTH:
        problems.append(f"mean_recurrence must be {_DEPTH}, got {depth}")

    if model.max_model_len > MAX_POSITIONS:
        problems.append(f"set --max-model-len to at most {MAX_POSITIONS}")
    if str(model.dtype) not in ("torch.bfloat16", "torch.float32"):
        problems.append("use --dtype bfloat16")
    if getattr(model, "quantization", None) is not None:
        problems.append("quantization is unsupported")
    if str(cache.cache_dtype) not in ("auto", "bfloat16"):
        problems.append("--kv-cache-dtype must be auto or bfloat16")
    if cache.enable_prefix_caching:
        problems.append("pass --no-enable-prefix-caching")
    if scheduler.async_scheduling:
        problems.append("pass --no-async-scheduling")
    # The hook runs before enforce_eager turns the graph mode off, and an unset mode
    # later means graphs.
    graphs = getattr(vllm_config.compilation_config, "cudagraph_mode", None)
    if not getattr(model, "enforce_eager", False) and graphs is not CUDAGraphMode.NONE:
        problems.append("CUDA graphs are unsupported; pass --enforce-eager")
    if _class_path(scheduler.scheduler_cls) not in _SCHEDULERS:
        problems.append(f"pass --scheduler-cls {_SCHEDULERS[0]}, or use vllm-rlt serve")
    if _class_path(parallel.worker_cls) != _WORKER:
        problems.append(f"pass --worker-cls {_WORKER}, or use vllm-rlt serve")

    for name, flag in _PARALLEL_SIZES.items():
        if getattr(parallel, name, 1) != 1:
            problems.append(f"{flag} must be 1")
    if getattr(parallel, "use_ubatching", False):
        problems.append("ubatching is unsupported")
    for name in ("lora_config", "speculative_config", "kv_transfer_config"):
        if getattr(vllm_config, name, None) is not None:
            problems.append(f"{name} is unsupported")
    if problems:
        raise ValueError("Huginn: " + "; ".join(problems))


class HuginnConfigHook(VerifyAndUpdateConfig):
    """Run the check when vLLM builds a config for ``RavenForCausalLM``."""

    @staticmethod
    def verify_and_update_config(vllm_config) -> None:
        validate_huginn_runtime(vllm_config)
