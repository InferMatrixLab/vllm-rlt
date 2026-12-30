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
            scheduler, coordinator = pair
            # Upstream `_process_engine_step` sleeps 1 ms when `not model_executed`
            # and `scheduler.has_requests()` to yield the GIL for KV transfers. When
            # this rank intentionally emitted an empty step to join an aligned DP
            # dummy collective (`pending_dummy_op is not None`), sleeping stalls
            # all peer DP ranks waiting in GPU/EP collectives. Only suppress
            # `has_requests()` AFTER `self.step_fn()` returns so async
            # `step_with_batch_queue` still sees true `should_schedule()` before
            # exiting early without blocking on `batch_queue.pop()`.
            has_instance_step_fn = "step_fn" in self.__dict__
            has_instance_has_requests = "has_requests" in scheduler.__dict__
            orig_step_fn = self.step_fn
            orig_has_requests = scheduler.has_requests
            step_done = False

            def _step_fn_tracked() -> Any:
                nonlocal step_done
                try:
                    return orig_step_fn()
                finally:
                    step_done = True

            def _has_requests_unless_pending_dummy() -> bool:
                if step_done and coordinator.pending_dummy_op is not None:
                    return False
                return orig_has_requests()

            self.step_fn = _step_fn_tracked
            scheduler.has_requests = _has_requests_unless_pending_dummy  # type: ignore[method-assign]
            try:
                return orig_process_engine_step(self)
            finally:
                if has_instance_step_fn:
                    self.step_fn = orig_step_fn
                else:
                    self.__dict__.pop("step_fn", None)
                if has_instance_has_requests:
                    scheduler.has_requests = orig_has_requests  # type: ignore[method-assign]
                else:
                    scheduler.__dict__.pop("has_requests", None)

        dp_cls._process_engine_step = wrapped_process_engine_step

    dp_cls.run_busy_loop = wrapped_run_busy_loop
    dp_cls.execute_dummy_batch = wrapped_execute_dummy_batch
    dp_cls._rlt_dp_patched = True
