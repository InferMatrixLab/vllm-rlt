"""Resolve public RLT settings and internal execution defaults."""

from collections.abc import Mapping
from dataclasses import dataclass, field

INKLING_MINI_HIDDEN_SIZE = 2304
INKLING_MINI_CORE = range(6, 18)

POLICY_ORDERS = ("policy_a", "policy_b", "policy_c", "policy_d")


@dataclass(frozen=True, slots=True)
class LoopRuntimeConfig:
    """RLT runtime settings shared by the scheduler and worker."""

    trace_steps: bool = False
    self_speculation: bool = False
    speculative_tokens: int = 1

    inkling_batch_invariant_bmm: bool = field(default=False, kw_only=True)

    # Internal execution choices. The public parser accepts only the settings above.
    prefill_window: int | None = None
    decode_pipeline: bool = False
    async_prefill_lookahead: bool = True
    unified_coda: bool = True
    cross_depth_decode: bool = True
    split_prefill_coda: bool = False
    scheduler_policy_order: str = "policy_a"
    scheduler_enable_merge: bool = True
    scheduler_enable_coda_for_prelude_merge: bool = True
    scheduler_enable_full_core: bool = True
    scheduler_enable_cross_depth: bool = True
    scheduler_enable_decode_reservation: bool = True
    scheduler_aging_steps: int = 16

    @classmethod
    def from_additional_config(cls, config: Mapping[str, object] | None) -> "LoopRuntimeConfig":
        trace_steps = self_speculation = inkling_batch_invariant_bmm = False
        speculative_tokens = 1
        for key, value in (config or {}).items():
            if not key.startswith("rlt_"):
                continue
            if key == "rlt_speculative_tokens":
                if type(value) is not int or value < 1:
                    raise ValueError(f"{key} must be a positive integer")
                speculative_tokens = value
            elif key in (
                "rlt_trace_steps",
                "rlt_self_speculation",
                "rlt_inkling_batch_invariant_bmm",
            ):
                if type(value) is not bool:
                    raise ValueError(f"{key} must be a boolean")
                if key == "rlt_trace_steps":
                    trace_steps = value
                elif key == "rlt_self_speculation":
                    self_speculation = value
                else:
                    inkling_batch_invariant_bmm = value
            else:
                raise ValueError(f"Unknown RLT runtime option {key!r}")
        if speculative_tokens > 1 and not self_speculation:
            raise ValueError("rlt_speculative_tokens > 1 requires self-speculation in block mode")
        return cls(
            inkling_batch_invariant_bmm=inkling_batch_invariant_bmm,
            trace_steps=trace_steps,
            self_speculation=self_speculation,
            speculative_tokens=speculative_tokens,
            async_prefill_lookahead=not self_speculation,
            scheduler_aging_steps=4 if self_speculation else 16,
        )


def supports_prefill_pipeline(config, options):
    model = config.model_config
    text = model.hf_text_config
    parallel = config.parallel_config
    return (
        hasattr(text, "num_loop_passes")
        and not getattr(text, "loop_share_cache", False)
        and not options.decode_pipeline
        and (not options.self_speculation or options.speculative_tokens > 1)
        and config.kv_transfer_config is None
        and config.lora_config is None
        and config.speculative_config is None
        and parallel.tensor_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and not parallel.use_ubatching
        and not getattr(model, "enable_return_routed_experts", False)
    )


def validate_controller_config(config, options, device):
    import torch
    from vllm import envs

    from vllm_rlt.core.loop_types import LoopLayout

    text = config.model_config.hf_text_config
    parallel = config.parallel_config
    if (
        config.model_config.hf_config.model_type != "inkling2_loop"
        or text.num_hidden_layers != 24
        or text.hidden_size != INKLING_MINI_HIDDEN_SIZE
        or text.loop_core_layers != INKLING_MINI_CORE
        or text.loop_share_cache
        or config.model_config.dtype != torch.bfloat16
    ):
        raise ValueError("Controller BI BMM requires BF16 Inkling2 Mini VarLoop with per-pass KV")
    layout = LoopLayout.from_model_config(config.model_config)
    if not layout.variable_depth or layout.num_loops != 3 or options.self_speculation:
        raise ValueError("Controller BI BMM requires three-pass Direct execution")
    if (
        parallel.tensor_parallel_size not in (2, 4)
        or parallel.world_size != parallel.tensor_parallel_size
        or parallel.data_parallel_size != 1
        or parallel.nnodes != 1
        or parallel.enable_expert_parallel
        or parallel.use_ubatching
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
    ):
        raise ValueError("Controller BI BMM requires single-node TP2 or TP4 Direct execution")
    if (
        config.speculative_config is not None
        or config.lora_config is not None
        or config.kv_transfer_config is not None
        or config.cache_config.enable_prefix_caching
        or envs.VLLM_BATCH_INVARIANT
    ):
        raise ValueError(
            "Controller BI BMM excludes speculation, LoRA, PD, prefix cache and global BI"
        )
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in ((8, 6), (9, 0)):
        raise ValueError("Controller BI BMM requires SM86 or SM90")
