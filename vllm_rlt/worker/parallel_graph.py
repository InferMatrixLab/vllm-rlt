"""Coordinate loop graph dispatch for workers sharing TP collectives."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.logger import init_logger

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.worker.prefill import PrefillPolicy

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_rlt.config import PrefillCapacity
    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager, LoopGraphCapture
    from vllm_rlt.worker.loop_execution import LoopExecution
    from vllm_rlt.worker.model_runner import LoopModelRunner
    from vllm_rlt.worker.prefill import CapacityPrefill

logger = init_logger("vllm.rlt.parallel_graph")


def _tp_graph_error(runner: LoopModelRunner) -> str | None:
    from vllm.v1.executor.abstract import Executor
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    config = runner.vllm_config
    parallel = config.parallel_config
    supports = getattr(runner.model_state, "supports_tp_graph_padding", None)
    # One scheduled row per request, one TP group and no external state owner.
    # A worker exit must be observed even when only rank zero returns the RPC.
    if supports is None:
        return "model does not support TP graph padding"
    if parallel.world_size != parallel.tensor_parallel_size or parallel.data_parallel_size != 1:
        return "a single TP group is required"
    if parallel.enable_expert_parallel:
        return "expert parallelism is unsupported"
    if config.kv_transfer_config is not None or config.lora_config is not None:
        return "KV transfer and LoRA are unsupported"
    if (
        config.speculative_config is not None
        or LoopRuntimeConfig.from_additional_config(
            cast(Mapping[str, object], config.additional_config)
        ).self_speculation
    ):
        return "speculation is unsupported"
    if runner.fast_prefill is not None or not runner._supports_input_layout(()):
        return "incompatible input layout or fast prefill"
    if not issubclass(Executor.get_class(config), MultiprocExecutor):
        return "the multiprocessing executor is required"
    if not supports(runner):
        return "model or KV layout does not support TP graph padding"
    return None


def _supports_tp_graphs(runner: LoopModelRunner) -> bool:
    return _tp_graph_error(runner) is None


@dataclass(frozen=True)
class _PrefillVote:
    capacities: tuple[PrefillCapacity, ...]
    piecewise_sizes: tuple[int, ...]
    policy: PrefillPolicy | None
    device: tuple[int, int]
    issues: tuple[str, ...]


def validate_capacity_prefill(
    runner: LoopModelRunner,
    capture: LoopGraphCapture,
    capacities: tuple[PrefillCapacity, ...],
    piecewise_sizes: tuple[int, ...],
) -> CapacityPrefill:
    """Every opted-in rank votes before entering a captured TP collective."""
    tp = runner.parallel_config.tensor_parallel_size
    if tp < 2:
        raise ValueError("Capacity prefill currently requires tensor_parallel_size >= 2")
    issues: list[str] = []
    device = (0, 0)
    provider = None
    policy = None
    try:
        if not capture.supports_piecewise:
            issues.append("model does not support the required PIECEWISE fallback")
        provider = capture.capacity_prefill()
        if error := _tp_graph_error(runner):
            issues.append(error)
        if provider is None:
            issues.append("model does not implement capacity prefill")
        else:
            issues.extend(provider.validate(runner, capacities))
            # A rank-local policy could route the same batch to a different
            # collective. Exchange only the immutable dispatch settings.
            candidate = provider.policy
            if type(candidate) is PrefillPolicy:
                policy = candidate
            else:
                issues.append("model must supply a PrefillPolicy")
        device = torch.cuda.get_device_capability(runner.device)
    except Exception as exc:
        # A local probe failure must not strand peers waiting for this vote.
        issues.append(f"{type(exc).__name__}: {exc}")
    local = _PrefillVote(capacities, piecewise_sizes, policy, device, tuple(issues))
    votes: list[_PrefillVote | None] = [None] * tp
    torch.distributed.all_gather_object(votes, local, group=get_tp_group().cpu_group)
    errors = []
    for rank, vote in enumerate(votes):
        if vote is None:
            errors.append(f"rank {rank}: missing prefill vote")
        elif vote.issues:
            errors.extend(f"rank {rank}: {issue}" for issue in vote.issues)
        elif vote != votes[0]:
            errors.append(f"rank {rank} differs from rank 0: {vote} vs {votes[0]}")
    if errors:
        raise ValueError("Incompatible TP capacity prefill: " + "; ".join(errors))
    assert provider is not None
    return provider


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
        graphs.retain_prefill_capacities(())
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
    graphs.retain_prefill_capacities(
        tuple(
            capacity
            for capacity in graphs.captured_prefill_capacities
            if (CUDAGraphMode.FULL, capacity) in common
        )
    )
    logger.info(
        "RLT shared TP graphs: FULL decode=%s FULL prefill=%s PIECEWISE=%s",
        graphs.full_decode_sizes,
        graphs.captured_prefill_capacities,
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
