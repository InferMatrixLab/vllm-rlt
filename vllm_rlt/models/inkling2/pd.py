"""Check Inkling's logical cache owners against the native allocator plan."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

import torch
from vllm.logger import init_logger
from vllm.models.inkling2.configs import Inkling2ModelConfig
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import allocate_kv_cache

from vllm_rlt.models.inkling2.kv_cache_view import get_pass_cache_owners

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.models.inkling2.nvidia.loop import Inkling2LoopModel
    from vllm.models.inkling2.nvidia.model import Inkling2DecoderLayer
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_rlt.core.loop_types import LoopLayout

logger = init_logger(__name__)


def validate_inkling_model(model: ModelConfig, layout: LoopLayout) -> None:
    text = model.hf_text_config
    # VarLoop checkpoints can retain their serialized tag on the config instance.
    loop_text = isinstance(text, Inkling2ModelConfig) and text.model_type == "inkling2_loop_text"
    if (
        (text.model_type != Inkling2ModelConfig.model_type and not loop_text)
        or not getattr(text, "loop_core_layers", None)
        or not layout.has_prelude
        or not layout.has_coda
        or layout.num_loops < 1
        or getattr(text, "loop_share_cache", True)
        or model.dtype != torch.bfloat16
    ):
        raise ValueError("Inkling PD requires full-depth BF16 and independent per-pass KV")


def _cache_owners(model: Inkling2LoopModel, layout: LoopLayout) -> set[str]:
    core = model.loop_core
    if (
        not core
        or len(model.layers) != model.config.num_hidden_layers
        or not 0 <= min(core) <= max(core) < len(model.layers)
    ):
        raise ValueError("invalid Inkling loop core layers")
    owners: set[str] = set()
    for index, module in enumerate(model.layers):
        layer = cast("Inkling2DecoderLayer", module)
        passes = layout.num_loops if index in core else 1
        if len(layer.conv_states) != passes or len(layer.attn.pass_caches) + 1 != passes:
            raise ValueError(f"incomplete Inkling pass caches for layer {index}")
        for depth in range(passes):
            attention, _, conv = get_pass_cache_owners(layer, depth)
            for name in (attention, conv.prefix):
                if not name or name in owners:
                    raise ValueError(f"invalid or duplicate Inkling cache owner {name!r}")
                owners.add(name)
    return owners


def validate_inkling_pages(
    model: Inkling2LoopModel,
    layout: LoopLayout,
    config: KVCacheConfig,
    caches: Mapping[str, torch.Tensor],
    device: torch.device,
    kernel_block_sizes: list[int],
) -> None:
    """Check all per-pass device views before a worker accepts transfer work."""
    expected = _cache_owners(model, layout)
    planned = [name for group in config.transfer_groups for name in group.layer_names]
    if set(planned) != expected or len(planned) != len(expected) or expected != caches.keys():
        raise ValueError("incomplete Inkling per-pass attention or Short Conv registration")
    order = config.kv_cache_layout
    if order is None or order not in KVCacheLayout.__members__:
        raise ValueError(f"unknown Inkling page layout {order!r}")
    page_layout = KVCacheLayout[order]
    if not page_layout.is_block_compact:
        raise ValueError(f"unsupported Inkling page layout {page_layout.name}")
    # MRv2 allocates one device buffer. Rebuild only its view metadata on the
    # meta device using the same pinned allocator recipe; no payload is read.
    tensors = config.kv_cache_tensors
    placed = [name for tensor in tensors for name in tensor.layers]
    if len(placed) != len(expected) or set(placed) != expected:
        raise ValueError("incomplete Inkling physical cache plan")
    first = caches[placed[0]].untyped_storage()
    group_ids = config.transfer_group_index_by_layer
    for tensor in tensors:
        if not tensor.layers:
            raise ValueError("empty Inkling backing plan")
        group_id = group_ids[tensor.layers[0]]
        group = config.transfer_groups[group_id]
        spec = group.kv_cache_specs[tensor.layers[0]]
        if (
            tensor.host_resident
            or spec.block_size != group.block_size
            or spec.tokens_per_state != 1
            or tensor.size != first.nbytes()
            or any(
                group_ids[n] != group_id or group.kv_cache_specs[n] != spec for n in tensor.layers
            )
        ):
            raise ValueError(f"invalid Inkling backing plan for group {group_id}: {tensor.layers}")
    reference = allocate_kv_cache(
        config,
        device,
        page_layout,
        kernel_block_sizes,
        allocate=lambda size: torch.empty(size, device="meta", dtype=torch.int8),
    )
    for tensor in tensors:
        for name in tensor.layers:
            group_id = group_ids[name]
            spec = config.transfer_groups[group_id].kv_cache_specs[name]
            ref = reference[name]
            view = caches[name]
            element = ref.element_size()
            offset = ref.storage_offset() * element
            last_end = offset + (config.num_blocks - 1) * tensor.block_stride + spec.page_size_bytes
            if (
                view.device != device
                or view.dtype != torch.bfloat16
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
                    f"unsupported Inkling device page geometry for {name} in group {group_id}: "
                    f"expected offset={offset} shape={tuple(ref.shape)} stride={ref.stride()} "
                    f"page_bytes={spec.page_size_bytes} end={last_end} capacity={tensor.size}; "
                    f"got offset={view.storage_offset() * view.element_size()} "
                    f"shape={tuple(view.shape)} stride={view.stride()}"
                )
    logger.info(
        "Validated %d Inkling cache views in %d transfer groups (%s)",
        len(placed),
        len(config.transfer_groups),
        page_layout.name,
    )
