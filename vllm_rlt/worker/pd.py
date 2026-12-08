"""Rank-local, blocking shared-host staging for the Inkling Direct cache layout."""

import json
import os
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import load_file, save_file
from vllm.distributed import get_tensor_model_parallel_rank, get_tp_group
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import create_kv_cache_views
from vllm.v1.kv_cache_layout import KVCacheLayout

logger = init_logger(__name__)


def exchange(runner, handoff):
    rank = get_tensor_model_parallel_rank()
    path = Path(os.environ["RLT_PD_ROOT"]) / handoff.ticket
    target = path / f"{handoff.history}.{rank}.safetensors"
    start = monotonic()
    data = {} if handoff.store else load_file(str(target))
    size = 0
    for index, (group, blocks) in enumerate(
        zip(runner.kv_cache_config.kv_cache_groups, handoff.blocks, strict=True)
    ):
        width = group.block_size
        # Sliding-window groups can drop early pages independently on P and D.
        reach = group.sliding_window_reach
        first = max(0, handoff.length - reach) if reach else 0
        positions = torch.arange(first, handoff.length)
        if not positions.numel():
            continue
        pages = torch.tensor(blocks, dtype=torch.long)[positions // width]
        if (pages <= 0).any():
            raise ValueError(f"missing live page for Inkling cache group {index}")
        dev = runner.device
        pages, col = pages.to(dev), (positions % width).to(dev)
        for name in group.layer_names:
            cache = runner.kv_caches_by_layer[name]
            if cache.ndim != 4 or cache.shape[2] != width:
                raise ValueError(f"unsupported Inkling cache layout for {name}")
            rows = cache.transpose(1, 2)
            if handoff.store:
                data[name] = rows[pages, col].cpu().contiguous()
            else:
                tensor = data.pop(name)
                expected = (len(positions), *rows.shape[2:])
                if tensor.shape != expected or tensor.dtype != rows.dtype:
                    raise ValueError(f"incompatible Inkling cache for {name}")
                rows[pages, col] = tensor.to(dev)
            size += len(positions) * rows.size(2) * rows.size(3) * rows.element_size()
    if handoff.store:
        partial = target.with_suffix(".partial")
        save_file(data, str(partial))
        partial.replace(target)
    elif data:
        raise ValueError("unexpected layers in Inkling cache handoff")
    if runner.device.type == "cuda":
        torch.cuda.synchronize(runner.device)
    duration = monotonic() - start
    phase = "export" if handoff.store else "import"
    (path / f"{phase}.{rank}.json").write_text(json.dumps({"bytes": size, "seconds": duration}))
    logger.info(
        "Inkling PD ticket=%s rank=%d store=%s bytes=%d seconds=%.6f",
        handoff.ticket,
        rank,
        handoff.store,
        size,
        duration,
    )


def exchange_batch(runner, handoffs):
    failed = torch.zeros(1, dtype=torch.int32, device="cpu")
    try:
        for handoff in handoffs:
            exchange(runner, handoff)
    except Exception:
        logger.exception("Inkling PD cache handoff failed")
        failed.fill_(1)
    torch.distributed.all_reduce(failed, group=get_tp_group().cpu_group)
    return not failed.item()


def validate_inkling_pages(text, config, caches, device):
    """Check the complete per-pass device views before publishing their handshake."""
    expected = {
        f"model.layers.{layer}.{kind}{suffix}"
        for layer in range(text.num_hidden_layers)
        for kind in ("attn", "conv_state")
        for suffix in (("", ".pass1", ".pass2") if layer in text.loop_core_layers else ("",))
    }
    planned = [name for group in config.transfer_groups for name in group.layer_names]
    if set(planned) != expected or len(planned) != len(expected) or expected != caches.keys():
        raise ValueError("incomplete Inkling per-pass attention or Short Conv registration")
    layout = KVCacheLayout[config.kv_cache_layout]
    if not layout.is_block_compact:
        raise ValueError(f"unsupported Inkling page layout {layout.name}")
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
            raw, spec, config.num_blocks, layout, tensor, kernel_block_size=group.block_size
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
        layout.name,
    )
