"""Resolve public RLT settings and internal execution defaults."""

from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import entry_points

from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheSpecKind

POLICY_ORDERS = ("policy_a", "policy_b", "policy_c", "policy_d")


@dataclass(frozen=True, slots=True)
class PrefillCapacity:
    """Physical tokens and request slots shared by capture and replay."""

    tokens: int
    slots: int

    def fits(self, tokens: int, requests: int) -> bool:
        return tokens <= self.tokens and requests <= self.slots


def _parse_prefill_capacities(value: object) -> tuple[PrefillCapacity, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("rlt_prefill_capacities requires a nonempty list of [tokens, slots]")
    by_tokens: dict[int, PrefillCapacity] = {}
    for pair in value:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(n) is not int or n <= 0 for n in pair)
        ):
            raise ValueError(f"Invalid prefill capacity {pair!r}: expected two positive integers")
        tokens, slots = pair
        if tokens in by_tokens or slots > tokens:
            raise ValueError(
                f"Duplicate width or more slots than tokens in prefill capacity {pair}"
            )
        by_tokens[tokens] = PrefillCapacity(tokens, slots)
    return tuple(by_tokens[n] for n in sorted(by_tokens))


@dataclass(frozen=True, slots=True)
class LoopRuntimeConfig:
    """RLT runtime settings shared by the scheduler and worker."""

    trace_steps: bool = False
    self_speculation: bool = False
    speculative_tokens: int = 1
    piggyback_draft_coda: bool = False
    prefill_capacities: tuple[PrefillCapacity, ...] = ()

    # Internal execution choices. The public parser accepts only the settings above.
    # Above 8 active sequences H20e decode bandwidth saturates; cap piggyback overhead.
    piggyback_max_active_seqs: int = 8
    # Kept below self-speculation scheduler_aging_steps=4 so solo verify coalesces safely.
    piggyback_verify_coalesce_steps: int = 3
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

    @property
    def block_speculation(self) -> bool:
        return self.self_speculation and (self.speculative_tokens > 1 or self.piggyback_draft_coda)

    @classmethod
    def from_additional_config(cls, config: Mapping[str, object] | None) -> "LoopRuntimeConfig":
        trace_steps = self_speculation = piggyback_draft_coda = False
        speculative_tokens = 1
        capacities: tuple[PrefillCapacity, ...] = ()
        backend: str | None = None
        for key, value in (config or {}).items():
            if not key.startswith("rlt_"):
                continue
            if key == "rlt_prefill_capacities":
                capacities = _parse_prefill_capacities(value)
            elif key == "rlt_prefill_backend":
                # Accept older launch files without exposing a second runtime switch.
                if not isinstance(value, str) or value not in ("piecewise", "auto"):
                    raise ValueError("rlt_prefill_backend must be piecewise or auto")
                backend = value
            elif key == "rlt_speculative_tokens":
                if type(value) is not int or value < 1:
                    raise ValueError(f"{key} must be a positive integer")
                speculative_tokens = value
            elif key in ("rlt_trace_steps", "rlt_self_speculation", "rlt_piggyback_draft_coda"):
                if type(value) is not bool:
                    raise ValueError(f"{key} must be a boolean")
                if key == "rlt_trace_steps":
                    trace_steps = value
                elif key == "rlt_self_speculation":
                    self_speculation = value
                else:
                    piggyback_draft_coda = value
            else:
                raise ValueError(f"Unknown RLT runtime option {key!r}")
        if speculative_tokens > 1 and not self_speculation:
            raise ValueError("rlt_speculative_tokens > 1 requires self-speculation in block mode")
        if piggyback_draft_coda and not self_speculation:
            raise ValueError("rlt_piggyback_draft_coda requires rlt_self_speculation=True")
        if piggyback_draft_coda and speculative_tokens != 1:
            raise ValueError("rlt_piggyback_draft_coda currently requires rlt_speculative_tokens=1")
        if backend is not None and (backend == "auto") != bool(capacities):
            raise ValueError("rlt_prefill_backend conflicts with rlt_prefill_capacities")
        return cls(
            prefill_capacities=capacities,
            trace_steps=trace_steps,
            self_speculation=self_speculation,
            speculative_tokens=speculative_tokens,
            piggyback_draft_coda=piggyback_draft_coda,
            async_prefill_lookahead=not self_speculation or speculative_tokens > 1,
            scheduler_aging_steps=4 if self_speculation else 16,
        )


def block_speculation_plugins() -> tuple[str, ...]:
    return tuple(plugin.name for plugin in entry_points(group="vllm.logits_processors"))


def supports_block_speculation(config, options: LoopRuntimeConfig) -> bool:
    if not options.self_speculation or options.decode_pipeline:
        return False
    model = config.model_config
    parallel = config.parallel_config
    return (
        parallel.tensor_parallel_size == 1
        and getattr(parallel, "pipeline_parallel_size", 1) == 1
        and getattr(parallel, "data_parallel_size", 1) == 1
        and getattr(parallel, "prefill_context_parallel_size", 1) == 1
        and getattr(parallel, "decode_context_parallel_size", 1) == 1
        and config.kv_transfer_config is None
        and config.lora_config is None
        and config.speculative_config is None
        and not getattr(model, "logits_processors", None)
        and not getattr(model.hf_text_config, "loop_share_cache", False)
        and not block_speculation_plugins()
    )


def supports_prefill_pipeline(config, options):
    model = config.model_config
    text = model.hf_text_config
    parallel = config.parallel_config
    return (
        hasattr(text, "num_loop_passes")
        and not getattr(text, "loop_share_cache", False)
        and not options.decode_pipeline
        and (not options.self_speculation or options.block_speculation)
        and config.kv_transfer_config is None
        and config.lora_config is None
        and config.speculative_config is None
        and parallel.tensor_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and not parallel.use_ubatching
        and not getattr(model, "enable_return_routed_experts", False)
    )


def kv_layout_supports_packed_view(cache_config) -> bool:
    """Return whether per-pass KV blocks can share a single whole-page view."""
    get_layout = getattr(cache_config, "get_resolved_kv_cache_layout", None)
    if get_layout is None or getattr(cache_config, "kv_cache_layout", None) is None:
        return True
    layout = get_layout()
    return not layout.is_block_outermost and not (
        getattr(cache_config, "enable_extensible_kv_cache", False) and layout.is_block_compact
    )


def kv_cache_dtype_supports_packed_ouro(cache_dtype: str) -> bool:
    """Return whether KV cache dtype avoids query_quant and split FP4 storage."""
    return not cache_dtype.startswith("nvfp4") and not (
        cache_dtype.startswith("fp8") and not cache_dtype.endswith("per_token_head")
    )


def _ouro_attention_kinds(config, group=None) -> set[str]:
    promoted = getattr(
        getattr(config, "scheduler_config", None), "disable_hybrid_kv_cache_manager", False
    )
    if group is not None and not promoted and getattr(group, "manager_config", None) is not None:
        from vllm.v1.core.single_type_kv_cache_manager import get_kv_cache_kind

        return {get_kv_cache_kind(group.manager_config, group.distinct_specs).value}
    text = config.model_config.hf_text_config
    if not getattr(text, "sliding_window", None):
        return {KVCacheSpecKind.FULL_ATTENTION.value}
    layer_types = getattr(text, "layer_types", None) or ()
    if not layer_types:
        return {KVCacheSpecKind.SLIDING_WINDOW.value}
    return {
        KVCacheSpecKind.SLIDING_WINDOW.value
        if lt in ("sliding_attention", KVCacheSpecKind.SLIDING_WINDOW.value)
        else KVCacheSpecKind.FULL_ATTENTION.value
        for lt in layer_types
    }


def coalesce_adaptive_batches(config, kv_cache_config=None) -> bool:
    """Return whether async scheduling should hold ready adaptive work for batching."""
    text = config.model_config.hf_text_config
    if getattr(text, "model_type", None) != "ouro" or getattr(text, "total_ut_steps", 1) <= 1:
        return False
    parallel = config.parallel_config
    attention = getattr(config, "attention_config", None)
    backend = getattr(attention, "backend", None)
    overrides = getattr(attention, "backend_per_kind", None) or {}
    cache_config = getattr(config, "cache_config", None)
    cache_dtype = str(getattr(cache_config, "cache_dtype", "auto"))
    groups = getattr(kv_cache_config, "kv_cache_groups", None)
    if groups is not None and (
        len(groups) != 1 or len(getattr(groups[0], "distinct_specs", ())) > 1
    ):
        return False
    kinds = _ouro_attention_kinds(config, groups[0] if groups else None)
    return (
        all(overrides.get(kind, backend) is AttentionBackendEnum.TRITON_ATTN for kind in kinds)
        and kv_cache_dtype_supports_packed_ouro(cache_dtype)
        and kv_layout_supports_packed_view(cache_config)
        and parallel.world_size == 1
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and not parallel.use_ubatching
        and config.kv_transfer_config is None
        and config.lora_config is None
        and config.speculative_config is None
    )


def supports_packed_cross_depth_decode(config, kv_cache_config=None) -> bool:
    """Return whether the model and KV cache support packed cross-depth decode."""
    return coalesce_adaptive_batches(config, kv_cache_config)
