"""Rank-local, blocking shared-host staging for the Inkling Direct cache layout."""

import json
import os
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import load_file, save_file
from vllm.distributed import get_tensor_model_parallel_rank, get_tp_group
from vllm.logger import init_logger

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
