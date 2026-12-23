"""Check Inkling's logical cache owners against the native allocator plan."""

import torch
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import create_kv_cache_views
from vllm.v1.kv_cache_layout import KVCacheLayout

logger = init_logger(__name__)


def validate_inkling_pages(text, layout, config, caches, device):
    """Check the complete per-pass device views before publishing their handshake."""
    if (
        not text.loop_core_layers
        or not 0
        <= min(text.loop_core_layers)
        <= max(text.loop_core_layers)
        < text.num_hidden_layers
    ):
        raise ValueError("invalid Inkling loop core layers")
    expected = {
        f"model.layers.{layer}.{kind}" + (f".pass{depth}" if depth else "")
        for layer in range(text.num_hidden_layers)
        for kind in ("attn", "conv_state")
        for depth in range(layout.num_loops if layer in text.loop_core_layers else 1)
    }
    planned = [name for group in config.transfer_groups for name in group.layer_names]
    if set(planned) != expected or len(planned) != len(expected) or expected != caches.keys():
        raise ValueError("incomplete Inkling per-pass attention or Short Conv registration")
    page_layout = KVCacheLayout[config.kv_cache_layout]
    if not page_layout.is_block_compact:
        raise ValueError(f"unsupported Inkling page layout {page_layout.name}")
    # MRv2 allocates one device buffer. Rebuild only its view metadata on the
    # meta device using the same pinned allocator recipe; no payload is read.
    tensors = config.kv_cache_tensors
    placed = [name for tensor in tensors for name in tensor.layers]
    if len(placed) != len(expected) or set(placed) != expected:
        raise ValueError("incomplete Inkling physical cache plan")
    first = caches[placed[0]].untyped_storage()
    raw = torch.empty(first.nbytes(), device="meta", dtype=torch.int8)
    group_ids = config.transfer_group_index_by_layer
    for tensor in tensors:
        group_id = group_ids[tensor.layers[0]]
        group = config.transfer_groups[group_id]
        spec = group.kv_cache_specs[tensor.layers[0]]
        if (
            tensor.host_resident
            or tensor.size != first.nbytes()
            or any(
                group_ids[n] != group_id or group.kv_cache_specs[n] != spec for n in tensor.layers
            )
        ):
            raise ValueError(f"invalid Inkling backing plan for group {group_id}: {tensor.layers}")
        reference = create_kv_cache_views(
            raw, spec, config.num_blocks, page_layout, tensor, kernel_block_size=group.block_size
        )
        for name, ref in zip(tensor.layers, reference, strict=True):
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
                or view.ndim != 4
                or view.shape[2] != group.block_size
                or view.shape[0] != config.num_blocks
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
