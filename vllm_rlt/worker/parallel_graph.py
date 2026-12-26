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


def log_tp_graph_fallback_once(seen: set[str], cause: str, message: str, *args: object) -> None:
    """Log a pre-dispatch TP eager fallback once per distinct cause."""
    if cause in seen:
        return
    seen.add(cause)
    logger.info(message, *args)


def _tp_graph_ineligibility_reason(runner: LoopModelRunner) -> str | None:
    from vllm.v1.executor.abstract import Executor
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    from vllm_rlt.worker.kv_transfer import TransferOnlyKVConnector

    config = runner.vllm_config
    parallel = config.parallel_config
    supports = getattr(runner.model_state, "supports_graph_padding", None)
    # One row per request, one TP group, no connector in a model forward.
    # A worker exit must be observed even when only rank zero returns the RPC.
    if supports is None:
        return "model state does not implement supports_graph_padding"
    if parallel.world_size != parallel.tensor_parallel_size or parallel.data_parallel_size != 1:
        return "unsupported parallel topology (requires world_size == tp and dp == 1)"
    if config.kv_transfer_config is not None and not isinstance(
        getattr(runner, "kv_connector", None), TransferOnlyKVConnector
    ):
        return "unsupported kv_transfer_config"
    if config.lora_config is not None:
        return "LoRA is enabled"
    if config.speculative_config is not None:
        return "speculative decoding is enabled"
    if LoopRuntimeConfig.from_additional_config(
        cast(Mapping[str, object], config.additional_config)
    ).self_speculation:
        return "self-speculation is enabled"
    if runner.fast_prefill is not None:
        return "fast_prefill is enabled"
    if not runner._supports_input_layout(()):
        return "unsupported input layout"
    if not issubclass(Executor.get_class(config), MultiprocExecutor):
        return "executor is not MultiprocExecutor"
    if not supports(runner):
        return "model state rejected graph padding"
    return None


def _supports_tp_graphs(runner: LoopModelRunner) -> bool:
    return _tp_graph_ineligibility_reason(runner) is None


def coordinate_tp_graphs(
    runner: LoopModelRunner, graphs: LoopCudaGraphManager, layout: LoopLayout
) -> bool:
    """Exchange completed captures once. A local veto still participates."""
    tp = runner.parallel_config.tensor_parallel_size
    if tp == 1:
        return False
    builder = getattr(runner, "_loop_input_builder", None)
    seen: set[str] = getattr(builder, "_tp_graph_fallback_causes", set())
    reason = _tp_graph_ineligibility_reason(runner)
    # Equal inventories alone do not imply equal dispatch. For example,
    # PIECEWISE and FULL_AND_PIECEWISE route uniform decode differently.
    local = (graphs.mode, graphs.capture_inventory(layout)) if reason is None else None
    inventories: list[tuple[CUDAGraphMode, dict] | None] = [None] * tp
    torch.distributed.all_gather_object(inventories, local, group=get_tp_group().cpu_group)
    if all(inventory is None for inventory in inventories):
        graphs.full_decode_sizes = ()
        graphs.piecewise_sizes = ()
        graphs.sizes = frozenset()
        log_tp_graph_fallback_once(
            seen,
            f"startup:{reason}",
            "RLT shared TP graphs disabled (%s); falling back to eager before dispatch.",
            reason,
        )
        seen.add("startup_disabled")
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
    graphs.sizes = frozenset((*graphs.full_decode_sizes, *graphs.piecewise_sizes))
    if not graphs.full_decode_sizes and not graphs.piecewise_sizes:
        if reason is not None:
            cause, detail = f"startup:local_veto:{reason}", f"local rank ineligible: {reason}"
        elif any(other is None for other in inventories):
            cause, detail = "startup:peer_veto", "peer rank ineligible"
        elif any(other[0] != graphs.mode for other in inventories if other is not None):
            cause, detail = "startup:mode_mismatch", "TP ranks disagree on CUDA graph mode"
        else:
            cause, detail = (
                "startup:empty_intersection",
                "no complete capture buckets shared across TP ranks",
            )
        log_tp_graph_fallback_once(
            seen,
            cause,
            "RLT shared TP graphs disabled (%s); falling back to eager before dispatch.",
            detail,
        )
        seen.add("startup_disabled")
    else:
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
    if config.kv_transfer_config is not None:
        raise RuntimeError(f"Required transfer graph replay failed: {reason}")
