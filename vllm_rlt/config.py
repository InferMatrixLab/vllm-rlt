"""Resolve public RLT settings and internal execution defaults."""

from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import entry_points

from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheSpecKind

POLICY_ORDERS = ("policy_a", "policy_b", "policy_c", "policy_d")


@dataclass(frozen=True, slots=True)
class LoopRuntimeConfig:
    """RLT runtime settings shared by the scheduler and worker."""

    trace_steps: bool = False
    self_speculation: bool = False
    speculative_tokens: int = 1
    piggyback_draft_coda: bool = False
    full_forward: bool = False
    sensenova_cdb: bool = False
    sensenova_packed_core: bool = False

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
        full_forward = sensenova_cdb = packed = False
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
                "rlt_piggyback_draft_coda",
                "rlt_sensenova_full_forward",
                "rlt_sensenova_cdb",
                "rlt_sensenova_packed_core",
            ):
                if type(value) is not bool:
                    raise ValueError(f"{key} must be a boolean")
                if key == "rlt_sensenova_full_forward":
                    full_forward = value
                elif key == "rlt_sensenova_cdb":
                    sensenova_cdb = value
                elif key == "rlt_sensenova_packed_core":
                    packed = value
                elif key == "rlt_trace_steps":
                    trace_steps = value
                elif key == "rlt_self_speculation":
                    self_speculation = value
                else:
                    piggyback_draft_coda = value
            else:
                raise ValueError(f"Unknown RLT runtime option {key!r}")
        if packed and not sensenova_cdb:
            raise ValueError("SenseNova packed Core requires SenseNova CDB")
        if full_forward and sensenova_cdb:
            raise ValueError("SenseNova full forward and CDB are mutually exclusive")
        if speculative_tokens > 1 and not self_speculation:
            raise ValueError("rlt_speculative_tokens > 1 requires self-speculation in block mode")
        if piggyback_draft_coda and not self_speculation:
            raise ValueError("rlt_piggyback_draft_coda requires rlt_self_speculation=True")
        if piggyback_draft_coda and speculative_tokens != 1:
            raise ValueError("rlt_piggyback_draft_coda currently requires rlt_speculative_tokens=1")
        return cls(
            trace_steps=trace_steps,
            full_forward=full_forward,
            sensenova_cdb=sensenova_cdb,
            sensenova_packed_core=packed,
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
    if options.sensenova_cdb and not getattr(text, "sensenova_layer_visits", None):
        raise ValueError("CDB requires SenseNova Loop")
    return (
        (hasattr(text, "num_loop_passes") or options.sensenova_cdb)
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
    text = getattr(config.model_config, "hf_text_config", None)
    if text is None:
        return False
    if getattr(text, "model_type", None) == "arloop":
        from vllm_rlt.models.arloop.config import supports_packed_decode

        groups = getattr(kv_cache_config, "kv_cache_groups", None)
        return (groups is None or len(groups) == 1) and supports_packed_decode(config)
    return coalesce_adaptive_batches(config, kv_cache_config)
