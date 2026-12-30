"""Bind RLT DP stage lockstep onto vLLM's `DPEngineCoreProc` lifecycle."""

from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING, Any

import torch

from vllm_rlt.core.scheduler import LoopScheduler

if TYPE_CHECKING:
    from vllm_rlt.parallel import DPStageCoordinator


def _dp_loop_scheduler(engine_core: Any) -> tuple[LoopScheduler, DPStageCoordinator] | None:
    scheduler = getattr(engine_core, "scheduler", None)
    if not isinstance(scheduler, LoopScheduler):
        return None
    coordinator = scheduler.dp_coordinator
    if coordinator is None:
        return None
    return scheduler, coordinator


def _bind_dp_group(engine_core: Any) -> None:
    pair = _dp_loop_scheduler(engine_core)
    if pair is None:
        return
    from vllm.distributed.utils import cpu_all_reduce_

    dp_group = getattr(engine_core, "dp_group", None)
    if dp_group is None:
        raise RuntimeError("DPEngineCoreProc has no initialized dp_group for RLT lockstep")
    timeout = engine_core.vllm_config.parallel_config.cpu_distributed_timeout
    _, coordinator = pair

    def _all_reduce(tensor: torch.Tensor) -> None:
        cpu_all_reduce_(tensor, dp_group, timeout=timeout)

    coordinator.set_all_reduce(_all_reduce)


def _will_enter_dummy_batch(engine_core: Any, scheduler: LoopScheduler) -> bool:
    """Match `DPEngineCoreProc.run_busy_loop()`'s condition for calling `execute_dummy_batch()`."""
    return bool(
        (scheduler.has_unfinished_requests() or engine_core.engines_running)
        and not engine_core.model_executor.is_sleeping
    )


def patch_dp_engine_core() -> None:
    """Install idempotent hooks on `DPEngineCoreProc` for DP loop stage lockstep.

    `EngineCore.__init__` calls `load_general_plugins()` after
    `DPEngineCoreProc._init_data_parallel()` creates `self.dp_group` and before
    `run_busy_loop()` starts stepping. Patching `run_busy_loop` and
    `execute_dummy_batch` binds `LoopScheduler.dp_coordinator` directly to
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
    orig_process_engine_step = getattr(dp_cls, "_process_engine_step", None)

    @wraps(orig_run_busy_loop)
    def wrapped_run_busy_loop(self: Any, *args: Any, **kwargs: Any) -> Any:
        _bind_dp_group(self)
        return orig_run_busy_loop(self, *args, **kwargs)

    @wraps(orig_execute_dummy_batch)
    def wrapped_execute_dummy_batch(self: Any) -> None:
        pair = _dp_loop_scheduler(self)
        if pair is None:
            return orig_execute_dummy_batch(self)
        scheduler, coordinator = pair

        chosen_op = coordinator.take_or_negotiate_dummy_op()
        if chosen_op is None:
            if scheduler.has_requests():
                engine_core_mod.time.sleep(0.001)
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

    if orig_process_engine_step is not None:

        @wraps(orig_process_engine_step)
        def wrapped_process_engine_step(self: Any) -> bool:
            pair = _dp_loop_scheduler(self)
            if pair is None:
                return orig_process_engine_step(self)
            scheduler, _ = pair
            engine_core_mod.get_watch_dog().feed()
            outputs, model_executed = self.step_fn()
            for output in outputs.items() if outputs else ():
                self.output_queue.put_nowait(output)
            self.post_step(model_executed)
            # Defer upstream's 1 ms idle yield until after execute_dummy_batch()
            # finishes the DP stage vote so peers never stall on a sleeping rank.
            if (
                not model_executed
                and scheduler.has_requests()
                and not _will_enter_dummy_batch(self, scheduler)
            ):
                engine_core_mod.time.sleep(0.001)
            return model_executed

        dp_cls._process_engine_step = wrapped_process_engine_step

    dp_cls.run_busy_loop = wrapped_run_busy_loop
    dp_cls.execute_dummy_batch = wrapped_execute_dummy_batch
    dp_cls._rlt_dp_patched = True
