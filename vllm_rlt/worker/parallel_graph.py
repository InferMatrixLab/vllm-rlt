"""Coordinate loop graph dispatch for workers sharing TP collectives."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.logger import init_logger

from vllm_rlt.config import LoopRuntimeConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
    from vllm_rlt.worker.loop_execution import LoopExecution
    from vllm_rlt.worker.model_runner import LoopModelRunner

logger = init_logger("vllm.rlt.parallel_graph")


def _supports_tp_graphs(runner: LoopModelRunner) -> bool:
    from vllm.v1.executor.abstract import Executor
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor
    from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR

    config = runner.vllm_config
    parallel = config.parallel_config
    supports = getattr(runner.model_state, "supports_tp_graph_padding", None)
    # One row per request, one TP group, no connector in a model forward.
    # A worker exit must be observed even when only rank zero returns the RPC.
    return (
        supports is not None
        and parallel.world_size == parallel.tensor_parallel_size
        and parallel.data_parallel_size == 1
        and not parallel.enable_expert_parallel
        and (
            config.kv_transfer_config is None
            or (
                getattr(runner, "_transfer", NO_OP_KV_CONNECTOR) is not NO_OP_KV_CONNECTOR
                and runner.kv_connector is NO_OP_KV_CONNECTOR
                and runner._loop_cudagraph_manager is not None
                and runner._loop_cudagraph_manager.isolated_transfer
            )
        )
        and config.lora_config is None
        and config.speculative_config is None
        and not LoopRuntimeConfig.from_additional_config(
            cast(Mapping[str, object], config.additional_config)
        ).self_speculation
        and runner.fast_prefill is None
        and runner._supports_input_layout(())
        and issubclass(Executor.get_class(config), MultiprocExecutor)
        and supports(runner)
    )


def coordinate_tp_graphs(
    runner: LoopModelRunner, graphs: LoopCudaGraphManager, layout: LoopLayout
) -> bool:
    """Exchange completed captures once. A local veto still participates."""
    tp = runner.parallel_config.tensor_parallel_size
    if tp == 1:
        return False
    # Equal inventories alone do not imply equal dispatch. For example,
    # PIECEWISE and FULL_AND_PIECEWISE route uniform decode differently.
    local = (graphs.mode, graphs.capture_inventory(layout)) if _supports_tp_graphs(runner) else None
    inventories: list[tuple[CUDAGraphMode, dict] | None] = [None] * tp
    torch.distributed.all_gather_object(inventories, local, group=get_tp_group().cpu_group)
    if all(inventory is None for inventory in inventories):
        return False

    # Retain only buckets with the same complete operation and layout signatures.
    # An empty intersection must also suppress rank-local exact graph hits.
    common = {
        key
        for key, entries in (local[1] if local is not None else {}).items()
        if all(
            other is not None and other[0] == graphs.mode and other[1].get(key) == entries
            for other in inventories
        )
    }
    graphs.full_decode_sizes = tuple(
        n for n in graphs.full_decode_sizes if (CUDAGraphMode.FULL, n) in common
    )
    graphs.piecewise_sizes = tuple(
        n for n in graphs.piecewise_sizes if (CUDAGraphMode.PIECEWISE, n) in common
    )
    logger.info(
        "RLT shared TP graphs: FULL=%s PIECEWISE=%s",
        graphs.full_decode_sizes,
        graphs.piecewise_sizes,
    )
    return True


def check_graph_fallback(config: VllmConfig, step: LoopExecution, reason: str) -> None:
    """After dispatch peers can already be inside a captured collective."""
    if step.cudagraph_mode_override not in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE):
        return
    if config.parallel_config.tensor_parallel_size > 1:
        # WorkerProc catches Exception but a non-output rank has no error
        # response. SystemExit reaches the executor's worker monitor instead.
        width = step.num_tokens_after_padding or sum(s.token_count for s in step.spans)
        raise SystemExit(f"TP graph replay failed for {step.op.value} at width {width}: {reason}")
    if step.cudagraph_manager is not None and step.cudagraph_manager.isolated_transfer:
        raise RuntimeError(f"Required transfer graph replay failed: {reason}")
