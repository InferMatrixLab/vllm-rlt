"""Bind RLT DP stage lockstep onto vLLM's `DPEngineCoreProc` lifecycle."""

from __future__ import annotations

from functools import wraps
from typing import Any

import torch
import torch.distributed as dist

from vllm_rlt.core.scheduler import LoopScheduler


def _bind_dp_group(engine_core: Any) -> None:
    scheduler = getattr(engine_core, "scheduler", None)
    if not isinstance(scheduler, LoopScheduler):
        return
    coordinator = getattr(scheduler, "_dp_coordinator", None)
    if coordinator is None:
        return

    def _all_reduce(tensor: torch.Tensor) -> None:
        dp_group = getattr(engine_core, "dp_group", None)
        if dp_group is None:
            raise RuntimeError("DPEngineCoreProc has no initialized dp_group for RLT lockstep")
        dist.all_reduce(tensor, group=dp_group)

    coordinator.set_all_reduce(_all_reduce)


def patch_dp_engine_core() -> None:
    """Install idempotent hooks on `DPEngineCoreProc` for DP loop stage lockstep.

    `EngineCore.__init__` calls `load_general_plugins()` after
    `DPEngineCoreProc._init_data_parallel()` creates `self.dp_group` and before
    `run_busy_loop()` starts stepping. Patching `run_busy_loop` and
    `execute_dummy_batch` binds `LoopScheduler._dp_coordinator` directly to
    `DPEngineCoreProc.dp_group` and dispatches stage-aligned dummy batches across
    both `MultiprocExecutor` and `UniProcExecutor` without touching non-RLT or
    `DP=1` runs.
    """
    from vllm import envs
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.engine import core as engine_core_mod

    dp_cls = getattr(engine_core_mod, "DPEngineCoreProc", None)
    if dp_cls is None or getattr(dp_cls, "_rlt_dp_patched", False):
        return

    orig_run_busy_loop = dp_cls.run_busy_loop
    orig_execute_dummy_batch = dp_cls.execute_dummy_batch

    @wraps(orig_run_busy_loop)
    def wrapped_run_busy_loop(self: Any, *args: Any, **kwargs: Any) -> Any:
        _bind_dp_group(self)
        return orig_run_busy_loop(self, *args, **kwargs)

    @wraps(orig_execute_dummy_batch)
    def wrapped_execute_dummy_batch(self: Any) -> None:
        scheduler = getattr(self, "scheduler", None)
        if not isinstance(scheduler, LoopScheduler):
            return orig_execute_dummy_batch(self)
        coordinator = getattr(scheduler, "_dp_coordinator", None)
        if coordinator is None:
            return orig_execute_dummy_batch(self)

        chosen_op = coordinator.take_or_negotiate_dummy_op()
        if chosen_op is None:
            return None

        executor = self.model_executor
        rpc_kwargs: dict[str, Any] = {
            "args": (chosen_op.value,),
            "timeout": envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
        }
        if hasattr(executor, "output_rank"):
            rpc_kwargs["unique_reply_rank"] = executor.output_rank
        else:
            rpc_kwargs["single_value"] = True
        records = executor.collective_rpc("execute_dp_dummy_batch", **rpc_kwargs)
        if records and (stats := scheduler.make_stats()) is not None:
            stats.iteration_records = records if isinstance(records, list) else [records]
            self.output_queue.put_nowait((0, EngineCoreOutputs(scheduler_stats=stats)))
        return None

    dp_cls.run_busy_loop = wrapped_run_busy_loop
    dp_cls.execute_dummy_batch = wrapped_execute_dummy_batch
    dp_cls._rlt_dp_patched = True
