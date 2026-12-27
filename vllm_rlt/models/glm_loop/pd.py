"""GLM-5.4 NIXL prefill/decode disaggregation scheduler and KV page validation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import init_logger
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import allocate_kv_cache

from vllm_rlt.core.pd_nixl import LoopNixlScheduler
from vllm_rlt.models.glm_loop.config import (
    is_glm_loop_text_config,
    resolve_rlt_glm_loop_layout,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_rlt.core.loop_types import LoopLayout

logger = init_logger("vllm.rlt.glm_loop.pd")


def _multimodal_enabled(model: ModelConfig) -> bool:
    supports_mm = getattr(model, "supports_multimodal_inputs", None)
    if isinstance(supports_mm, bool):
        return supports_mm
    mm_cfg = getattr(model, "multimodal_config", None)
    if mm_cfg is None:
        return False
    limits = getattr(mm_cfg, "limit_per_prompt", None)
    if isinstance(limits, Mapping) and limits:
        return any(int(v) > 0 for v in limits.values())
    return True


def _unwrap_glm_loop_model(model: Any) -> Any:
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return model.language_model.model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    return model


def _layer_sharding_enabled(text: Any, vllm_config: VllmConfig | None) -> bool:
    if getattr(text, "loop_kv_cache_layer_sharding", False):
        return True
    additional = getattr(vllm_config, "additional_config", None)
    if isinstance(additional, Mapping):
        value = additional.get("loop_kv_cache_layer_sharding", False)
        if not isinstance(value, bool):
            raise ValueError("additional_config.loop_kv_cache_layer_sharding must be a boolean")
        return value
    return False


def validate_glm_loop_pd_model(
    model: ModelConfig,
    layout: LoopLayout,
    vllm_config: VllmConfig | None = None,
) -> None:
    """Reject GLM-5.4 model configs that cannot safely transfer all committed KV."""
    text = model.hf_text_config
    if not is_glm_loop_text_config(text):
        raise ValueError("GLM-5.4 PD requires a glm_loop_text model config")
    glm_layout = resolve_rlt_glm_loop_layout(text)
    if (
        not layout.has_prelude
        or not layout.has_coda
        or layout.num_loops < 1
        or glm_layout.cycles != layout.num_loops
    ):
        raise ValueError("GLM-5.4 PD requires full-depth Prelude/Core/Coda execution")
    if _layer_sharding_enabled(text, vllm_config):
        raise ValueError("GLM-5.4 PD does not support loop_kv_cache_layer_sharding")
    if _multimodal_enabled(model):
        raise ValueError(
            'GLM-5.4 PD requires text-only mode (--limit-mm-per-prompt \'{"image":0,"video":0}\')'
        )
    if model.dtype != torch.bfloat16:
        raise ValueError(f"GLM-5.4 PD requires bfloat16 model dtype, got {model.dtype!r}")
    if vllm_config is not None:
        cache_dtype = getattr(getattr(vllm_config, "cache_config", None), "cache_dtype", "auto")
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"GLM-5.4 PD currently requires BF16 main MLA KV cache, got {cache_dtype!r}"
            )


def _cache_owners(model: Any, glm_layout: Any) -> tuple[set[str], set[str]]:
    layers = getattr(model, "layers", None)
    if layers is None or len(layers) != glm_layout.effective_layers:
        raise ValueError(
            f"invalid GLM-5.4 layer slots: expected {glm_layout.effective_layers}, "
            f"got {0 if layers is None else len(layers)}"
        )
    pattern = getattr(getattr(model, "config", None), "index_topk_pattern", None)
    if not isinstance(pattern, str) or len(pattern) != glm_layout.effective_layers:
        raise ValueError("GLM-5.4 PD requires index_topk_pattern matching effective_layers")

    later_cycle_slots = {slot for slot, _ in glm_layout.alias_pairs}
    attn_owners: set[str] = set()
    indexer_owners: set[str] = set()
    for slot, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        attn_name = getattr(attn, "layer_name", None)
        if (
            not isinstance(attn_name, str)
            or not attn_name
            or attn_name in attn_owners
            or attn_name in indexer_owners
        ):
            raise ValueError(f"invalid or duplicate GLM-5.4 attention cache owner {attn_name!r}")
        attn_owners.add(attn_name)

        indexer = getattr(attn, "indexer", None)
        if slot not in later_cycle_slots and pattern[slot] == "F" and indexer is None:
            raise ValueError(f"missing GLM-5.4 DSA indexer cache at anchor slot {slot}")
        if indexer is not None:
            k_cache = getattr(indexer, "k_cache", None)
            k_name = getattr(k_cache, "prefix", None)
            if (
                not isinstance(k_name, str)
                or not k_name
                or k_name in attn_owners
                or k_name in indexer_owners
            ):
                raise ValueError(f"invalid or duplicate GLM-5.4 indexer cache owner {k_name!r}")
            indexer_owners.add(k_name)
    return attn_owners, indexer_owners


def validate_glm_loop_pages(
    model: Any,
    layout: LoopLayout,
    config: KVCacheConfig,
    caches: Mapping[str, torch.Tensor],
    device: torch.device,
    kernel_block_sizes: list[int],
) -> None:
    """Check all MLA and DSA indexer KV device views against the native allocator plan."""
    glm_model = _unwrap_glm_loop_model(model)
    glm_layout = resolve_rlt_glm_loop_layout(glm_model.config)
    if glm_layout.cycles != layout.num_loops:
        raise ValueError(
            "GLM-5.4 layout cycles mismatch: "
            f"model={glm_layout.cycles} vs layout={layout.num_loops}"
        )

    attn_owners, indexer_owners = _cache_owners(glm_model, glm_layout)
    expected = attn_owners | indexer_owners
    planned = [name for group in config.transfer_groups for name in group.layer_names]
    if set(planned) != expected or len(planned) != len(expected) or expected != caches.keys():
        raise ValueError("incomplete GLM-5.4 MLA or DSA indexer cache registration")

    order = config.kv_cache_layout
    if order is None or order not in KVCacheLayout.__members__:
        raise ValueError(f"unknown GLM-5.4 page layout {order!r}")
    page_layout = KVCacheLayout[order]
    if not page_layout.is_block_compact:
        raise ValueError(f"unsupported GLM-5.4 page layout {page_layout.name}")

    tensors = config.kv_cache_tensors
    placed = [name for tensor in tensors for name in tensor.layers]
    if len(placed) != len(expected) or set(placed) != expected:
        raise ValueError("incomplete GLM-5.4 physical cache plan")

    first = caches[placed[0]].untyped_storage()
    group_ids = config.transfer_group_index_by_layer
    for tensor in tensors:
        if not tensor.layers:
            raise ValueError("empty GLM-5.4 backing plan")
        if getattr(tensor, "tp_owner_rank", None) is not None:
            raise ValueError("GLM-5.4 PD does not support TP-sharded KV cache tensors")
        group_id = group_ids[tensor.layers[0]]
        group = config.transfer_groups[group_id]
        spec = group.kv_cache_specs[tensor.layers[0]]
        if (
            tensor.host_resident
            or spec.block_size != group.block_size
            or spec.tokens_per_state != 1
            or tensor.size != first.nbytes()
            or any(
                group_ids[name] != group_id or group.kv_cache_specs[name] != spec
                for name in tensor.layers
            )
        ):
            raise ValueError(f"invalid GLM-5.4 backing plan for group {group_id}: {tensor.layers}")

    reference = allocate_kv_cache(
        config,
        device,
        page_layout,
        kernel_block_sizes,
        allocate=lambda size: torch.empty(size, device="meta", dtype=torch.int8),
    )
    num_blocks_of = getattr(config, "num_blocks_of", None)
    for tensor in tensors:
        num_blocks = int(num_blocks_of(tensor)) if callable(num_blocks_of) else config.num_blocks
        for name in tensor.layers:
            group_id = group_ids[name]
            spec = config.transfer_groups[group_id].kv_cache_specs[name]
            expected_dtype = torch.uint8 if name in indexer_owners else torch.bfloat16
            ref = reference[name]
            view = caches[name]
            element = ref.element_size()
            offset = ref.storage_offset() * element
            last_end = offset + (num_blocks - 1) * tensor.block_stride + spec.page_size_bytes
            if (
                view.device != device
                or view.dtype != expected_dtype
                or view.dtype != ref.dtype
                or view.layout != torch.strided
                or view.shape != ref.shape
                or view.stride() != ref.stride()
                or view.storage_offset() != ref.storage_offset()
                or view.untyped_storage().data_ptr() != first.data_ptr()
                or view.untyped_storage().nbytes() != first.nbytes()
                or last_end > tensor.size
            ):
                raise ValueError(
                    f"unsupported GLM-5.4 device page geometry for {name} in group {group_id}: "
                    f"expected dtype={expected_dtype} ref={ref.dtype} offset={offset} "
                    f"shape={tuple(ref.shape)} stride={ref.stride()} "
                    f"page_bytes={spec.page_size_bytes} end={last_end} capacity={tensor.size}; "
                    f"got dtype={view.dtype} "
                    f"offset={view.storage_offset() * view.element_size()} "
                    f"shape={tuple(view.shape)} stride={view.stride()}"
                )
    logger.info(
        "Validated %d GLM-5.4 cache views (%d MLA + %d indexer) in %d transfer groups (%s)",
        len(placed),
        len(attn_owners),
        len(indexer_owners),
        len(config.transfer_groups),
        page_layout.name,
    )


class GlmLoopNixlScheduler(LoopNixlScheduler):
    """Synchronous GLM-5.4 loop scheduler with native NIXL pull."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self._pd_vllm_config = vllm_config
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)

    def validate_pd_model(self, model: ModelConfig) -> None:
        validate_glm_loop_pd_model(model, self.layout, self._pd_vllm_config)
