"""Validate RLT settings carried in vLLM's additional_config."""

from collections.abc import Mapping
from dataclasses import dataclass, fields


@dataclass(frozen=True, slots=True)
class LoopRuntimeConfig:
    trace_steps: bool = False
    prefill_chunk_size: int | None = None
    prefill_window: int | None = None
    self_speculation: bool = False
    speculative_tokens: int = 1
    mixed_core: bool = False
    compact_mixed_core: bool = False
    packed_prefill: bool = False
    decode_pipeline: bool = False
    async_prefill_lookahead: bool = False
    merge_decode_core: bool = False
    merge_prefill_core: bool = False
    decode_state_slots: bool = False
    unified_coda: bool = True
    cross_depth_decode: bool = True
    split_prefill_coda: bool = False
    silu_and_mul: bool = False

    @classmethod
    def from_additional_config(cls, config: Mapping[str, object] | None) -> "LoopRuntimeConfig":
        values = {}
        names = {f"rlt_{field.name}": field.name for field in fields(cls)}
        for key, value in (config or {}).items():
            if not key.startswith("rlt_"):
                continue
            name = names.get(key)
            if name is None:
                raise ValueError(f"Unknown RLT runtime option {key!r}")
            if name in ("prefill_chunk_size", "prefill_window", "speculative_tokens"):
                if type(value) is not int or value < 1:
                    raise ValueError(f"{key} must be a positive integer")
            elif type(value) is not bool:
                raise ValueError(f"{key} must be a boolean")
            values[name] = value
        options = cls(**values)
        if options.speculative_tokens > 1 and (
            not options.self_speculation or options.decode_pipeline
        ):
            raise ValueError("rlt_speculative_tokens > 1 requires self-speculation in block mode")
        return options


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


def supports_cross_depth_decode(config, options):
    return (
        options.cross_depth_decode
        and options.mixed_core
        and supports_prefill_pipeline(config, options)
    )


def loop_capture_sizes(config, mode):
    """Use the same graph bucket grid for capture and scheduling estimates."""
    from vllm.config.compilation import (
        CUDAGraphMode,
        decode_cudagraph_capture_max_tokens,
        decode_cudagraph_capture_shapes,
    )

    if mode is None:
        return (), ()
    compilation = config.compilation_config
    scheduler = config.scheduler_config
    prefill_limit = min(
        scheduler.max_num_batched_tokens,
        scheduler.max_num_seqs * config.model_config.max_model_len,
    )
    configured_prefill_sizes = sorted(set(compilation.prefill_cudagraph_capture_token_sizes or ()))
    prefill_sizes = tuple(
        size
        for size in configured_prefill_sizes
        if mode.mixed_mode() is CUDAGraphMode.PIECEWISE and 0 < size <= prefill_limit
    )
    decode_limit = min(scheduler.max_num_seqs, scheduler.max_num_batched_tokens)
    if mode.decode_mode() is CUDAGraphMode.FULL:
        decode_sizes = tuple(
            requests
            for requests, _ in decode_cudagraph_capture_shapes(
                compilation.decode_cudagraph_capture_request_sizes or (),
                {1: decode_limit},
                decode_cudagraph_capture_max_tokens(compilation),
            )
        )
    elif mode.decode_mode() is CUDAGraphMode.PIECEWISE:
        decode_sizes = tuple(size for size in configured_prefill_sizes if 0 < size <= decode_limit)
    else:
        decode_sizes = ()
    return prefill_sizes, decode_sizes
