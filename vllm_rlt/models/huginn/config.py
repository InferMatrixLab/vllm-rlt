"""Local config for ``huginn_raven``, and what vLLM's engine config must look like for it.

The Hub repository's Python files are never executed.
"""

from huggingface_hub.dataclasses import strict
from transformers.configuration_utils import PreTrainedConfig
from vllm.config import CompilationMode
from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_rlt.config import ASYNC_LOOP_SCHEDULER, GPU_LOOP_WORKER

MAX_POSITIONS = 4096  # length of the checkpoint's RoPE table
_SCHEDULERS = ("vllm_rlt.core.scheduler.LoopScheduler", ASYNC_LOOP_SCHEDULER)
_PARALLEL_SIZES = {
    "tensor_parallel_size": "--tensor-parallel-size",
    "prefill_context_parallel_size": "--prefill-context-parallel-size",
    "decode_context_parallel_size": "--decode-context-parallel-size",
}


@strict
class HuginnRavenConfig(PreTrainedConfig):
    model_type = "huginn_raven"

    n_embd: int = 5280
    n_heads: int = 55
    num_key_value_heads: int = 55
    head_dim: int = 96
    intermediate_size: int = 17920
    vocab_size: int = 65536
    block_size: int = MAX_POSITIONS
    mean_recurrence: int = 32
    n_layers_in_prelude: int = 2
    n_layers_in_recurrent_block: int = 4
    n_layers_in_coda: int = 2
    rope_base: int | float = 50000.0  # the published config.json holds a JSON integer
    norm_eps: float = 1e-6
    qk_bias: bool = True
    bias: bool = False
    tie_embeddings: bool = True
    injection_type: str = "linear"
    state_init: str = "like-init"
    test_time_noise: float = 0.0
    tie_word_embeddings: bool = True

    def __post_init__(self, **kwargs):
        self.hidden_size = self.n_embd
        self.num_attention_heads = self.n_heads
        self.num_hidden_layers = (
            self.n_layers_in_prelude + self.n_layers_in_recurrent_block + self.n_layers_in_coda
        )
        # config.json has none of the maximum-length keys vLLM reads.
        self.max_position_embeddings = self.block_size
        super().__post_init__(**kwargs)

    def check_supported(self) -> None:
        """Reject a configuration the adapter does not implement."""
        checks = {
            "n_embd == n_heads * head_dim": self.n_embd == self.n_heads * self.head_dim,
            "head_dim is positive and even": self.head_dim > 0 and self.head_dim % 2 == 0,
            "mean_recurrence is positive": self.mean_recurrence > 0,
            "num_key_value_heads == n_heads": self.num_key_value_heads == self.n_heads,
            "qk_bias": self.qk_bias,
            "bias == false": not self.bias,
            "tie_embeddings": self.tie_embeddings,
            "injection_type == linear": self.injection_type == "linear",
            "state_init == like-init": self.state_init == "like-init",
            "test_time_noise == 0": self.test_time_noise == 0,
            f"block_size <= {MAX_POSITIONS}": self.block_size <= MAX_POSITIONS,
        }
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            raise ValueError(f"unsupported Huginn config: {', '.join(failed)}")


def _class_path(value):
    """``scheduler_cls`` may be the class itself instead of its dotted name."""
    return f"{value.__module__}.{value.__qualname__}" if isinstance(value, type) else value


class HuginnConfigHook(VerifyAndUpdateConfig):
    """Refuse engine options Huginn has not been qualified for, before weights load.

    vLLM calls this for ``RavenForCausalLM`` under any scheduler or worker, so it
    requires RLT's. What RLT itself refuses is not repeated here. It also turns
    torch.compile off unless the user chose a compilation mode.
    """

    @staticmethod
    def verify_and_update_config(vllm_config) -> None:
        model, parallel = vllm_config.model_config, vllm_config.parallel_config
        cache, scheduler = vllm_config.cache_config, vllm_config.scheduler_config
        problems = []

        # --runner pooling, and --convert embed or classify, which resolve to it.
        if model.runner_type != "generate":
            problems.append(f"--runner must be generate, got {model.runner_type}")
        if model.max_model_len > MAX_POSITIONS:
            problems.append(f"set --max-model-len to at most {MAX_POSITIONS}")
        if str(model.dtype) not in ("torch.bfloat16", "torch.float32"):
            problems.append("use --dtype bfloat16")
        if getattr(model, "quantization", None) is not None:
            problems.append("quantization is unsupported")
        if str(cache.cache_dtype) not in ("auto", "bfloat16"):
            problems.append("--kv-cache-dtype must be auto or bfloat16")
        # The starting latent depends on the request's seed, so its KV does too.
        if cache.enable_prefix_caching:
            problems.append("pass --no-enable-prefix-caching")
        if _class_path(scheduler.scheduler_cls) not in _SCHEDULERS:
            problems.append(
                f"pass --scheduler-cls {_SCHEDULERS[0]} with --no-async-scheduling, "
                f"or {ASYNC_LOOP_SCHEDULER} with async scheduling, or use vllm-rlt serve"
            )
        if _class_path(parallel.worker_cls) != GPU_LOOP_WORKER:
            problems.append(f"pass --worker-cls {GPU_LOOP_WORKER}, or use vllm-rlt serve")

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

        # The layers are not compiled, so nothing would fuse the "native" norm
        # kernels vLLM picks for compiled modes. Mode NONE selects vllm_c.
        if vllm_config.compilation_config.mode is None:
            vllm_config.compilation_config.mode = CompilationMode.NONE
