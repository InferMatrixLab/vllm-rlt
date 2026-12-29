"""Resolve public RLT settings and internal execution defaults."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from importlib.metadata import entry_points

from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheSpecKind

from vllm_rlt.core.loop_types import LoopLayout

ASYNC_LOOP_SCHEDULER = "vllm_rlt.core.async_scheduler.LoopAsyncScheduler"
GPU_LOOP_WORKER = "vllm_rlt.worker.gpu_worker.LoopWorker"

POLICY_ORDERS = ("policy_a", "policy_b", "policy_c", "policy_d")


@dataclass(frozen=True, slots=True, order=True)
class AscendPrefillBucket:
    """One TND layout, including its TP-agreed replay policy."""

    tokens: int
    requests: int = 1
    decodes: int = 0
    query_limit: int | None = None
    pad_rows: bool = False

    def accepts_prompt_rows(self, rows: int, tokens: int, longest: int) -> bool:
        """Can unused capacity form independent, multi-token prompt rows?"""
        missing = self.requests - rows
        extra = self.tokens - tokens
        return (
            self.pad_rows
            and not self.decodes
            and rows > 1
            and 0 < missing <= rows
            and longest <= self.max_query_len
            and 2 * missing <= extra <= min(tokens, missing * self.max_query_len)
        )

    @property
    def max_query_len(self) -> int:
        if self.query_limit is not None:
            return self.query_limit
        # One token per decode and at least two per fresh prompt.
        return self.tokens - self.decodes - 2 * (self.requests - self.decodes - 1)

    @property
    def fixed_offsets(self) -> bool:
        # If the prompts can only fill the bucket at their upper bound,
        # every physical query length is known at capture (including pads).
        return self.tokens == self.decodes + (self.requests - self.decodes) * self.max_query_len

    @classmethod
    def parse_layouts(cls, value: object) -> tuple["AscendPrefillBucket", ...]:
        error = (
            "rlt_ascend_prefill_layouts requires [tokens, requests, decodes] with an "
            "optional fourth query limit, at least two requests and a multi-token prompt"
        )
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError(error)
        layouts: dict[tuple[int, int, int], AscendPrefillBucket] = {}
        for row in value:
            if (
                not isinstance(row, (list, tuple))
                or len(row) not in (3, 4)
                or any(type(n) is not int for n in row)
            ):
                raise ValueError(error)
            base = cls(*row[:3])
            shape = cls(*row)
            if (
                shape.requests < 2
                or not 0 <= shape.decodes < shape.requests
                or not 2 <= shape.max_query_len <= base.max_query_len
                or (shape.requests - shape.decodes) * shape.max_query_len
                < shape.tokens - shape.decodes
            ):
                raise ValueError(error)
            key = (shape.tokens, shape.requests, shape.decodes)
            if layouts.setdefault(key, shape) != shape:
                raise ValueError(f"Conflicting Ascend query limits for {key}")
        return tuple(sorted(layouts.values()))


@dataclass(frozen=True, slots=True)
class LoopRuntimeConfig:
    """RLT runtime settings shared by the scheduler and worker."""

    trace_steps: bool = False
    self_speculation: bool = False
    speculative_tokens: int = 1
    piggyback_draft_coda: bool = False
    ascend_prefill_tokens: int | None = None
    ascend_prefill_buckets: tuple[int, ...] = ()
    ascend_prefill_layouts: tuple[AscendPrefillBucket, ...] = ()
    ascend_piecewise_sizes: tuple[int, ...] = ()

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
        ascend_prefill_tokens = None
        ascend_prefill_buckets: tuple[int, ...] = ()
        ascend_prefill_layouts: tuple[AscendPrefillBucket, ...] = ()
        ascend_piecewise_sizes: tuple[int, ...] = ()
        pad_prompt_rows = False
        for key, value in (config or {}).items():
            if not key.startswith("rlt_"):
                continue
            if key == "rlt_ascend_prefill_tokens":
                if type(value) is not int or value <= 1:
                    raise ValueError(f"{key} must be an integer greater than one")
                ascend_prefill_tokens = value
            elif key in ("rlt_ascend_prefill_buckets", "rlt_ascend_piecewise_sizes"):
                if (
                    not isinstance(value, (list, tuple))
                    or not value
                    or any(type(n) is not int or n <= 1 for n in value)
                ):
                    raise ValueError(f"{key} requires a nonempty list of integers greater than one")
                sizes = tuple(sorted(set(value)))
                if key == "rlt_ascend_piecewise_sizes":
                    ascend_piecewise_sizes = sizes
                else:
                    ascend_prefill_buckets = sizes
            elif key == "rlt_ascend_prefill_layouts":
                ascend_prefill_layouts = AscendPrefillBucket.parse_layouts(value)
            elif key == "rlt_ascend_prefill_row_padding":
                if type(value) is not bool:
                    raise ValueError(f"{key} must be a boolean")
                pad_prompt_rows = value
            elif key == "rlt_speculative_tokens":
                if type(value) is not int or value < 1:
                    raise ValueError(f"{key} must be a positive integer")
                speculative_tokens = value
            elif key in (
                "rlt_trace_steps",
                "rlt_self_speculation",
                "rlt_piggyback_draft_coda",
            ):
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
        if ascend_prefill_tokens is not None and (ascend_prefill_buckets or ascend_prefill_layouts):
            raise ValueError("Choose either rlt_ascend_prefill_tokens or a bucket/layout plan")
        if pad_prompt_rows:
            # Keep the policy in the capture key so all TP ranks agree before replay.
            ascend_prefill_layouts = tuple(
                replace(b, pad_rows=True) if not b.decodes else b for b in ascend_prefill_layouts
            )
        if speculative_tokens > 1 and not self_speculation:
            raise ValueError("rlt_speculative_tokens > 1 requires self-speculation in block mode")
        if piggyback_draft_coda and not self_speculation:
            raise ValueError("rlt_piggyback_draft_coda requires rlt_self_speculation=True")
        if piggyback_draft_coda and speculative_tokens != 1:
            raise ValueError("rlt_piggyback_draft_coda currently requires rlt_speculative_tokens=1")
        return cls(
            trace_steps=trace_steps,
            self_speculation=self_speculation,
            speculative_tokens=speculative_tokens,
            piggyback_draft_coda=piggyback_draft_coda,
            ascend_prefill_tokens=ascend_prefill_tokens,
            ascend_prefill_buckets=ascend_prefill_buckets,
            ascend_prefill_layouts=ascend_prefill_layouts,
            ascend_piecewise_sizes=ascend_piecewise_sizes,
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


def supports_prefill_wavefront(config, options: LoopRuntimeConfig, layout: LoopLayout) -> bool:
    model = config.model_config
    text = model.hf_text_config
    parallel = config.parallel_config
    return (
        layout.supports_prefill_wavefront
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
