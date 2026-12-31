"""Coordinate loop graph dispatch for workers sharing TP or DP collectives."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_dp_group, get_tp_group
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.worker.loop_execution import loop_execution

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager, LoopGraphCapture
    from vllm_rlt.worker.loop_execution import LoopExecution
    from vllm_rlt.worker.model_runner import LoopModelRunner

logger = init_logger("vllm.rlt.parallel_graph")


def log_tp_graph_fallback_once(seen: set[str], cause: str, message: str, *args: object) -> None:
    """Log a pre-dispatch TP eager fallback once per distinct cause."""
    if cause in seen:
        return
    seen.add(cause)
    logger.info(message, *args)


def _graph_ineligibility_reason(runner: LoopModelRunner) -> str | None:
    """Return a shared reason why parallel loop graphs are unavailable, or None."""
    config = runner.vllm_config
    supports = getattr(runner.model_state, "supports_graph_padding", None)
    if supports is None:
        return "model state does not implement supports_graph_padding"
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
    if not supports(runner):
        return "model state rejected graph padding"
    return None


def _tp_graph_ineligibility_reason(runner: LoopModelRunner) -> str | None:
    from vllm.v1.executor.abstract import Executor
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    from vllm_rlt.worker.kv_transfer import TransferOnlyKVConnector

    config = runner.vllm_config
    parallel = config.parallel_config
    # One row per request, one TP group, no connector in a model forward.
    # A worker exit must be observed even when only rank zero returns the RPC.
    if parallel.world_size != parallel.tensor_parallel_size or parallel.data_parallel_size != 1:
        return "unsupported parallel topology (requires world_size == tp and dp == 1)"
    if config.kv_transfer_config is not None and not isinstance(
        getattr(runner, "kv_connector", None), TransferOnlyKVConnector
    ):
        return "unsupported kv_transfer_config"
    if not issubclass(Executor.get_class(config), MultiprocExecutor):
        return "executor is not MultiprocExecutor"
    return _graph_ineligibility_reason(runner)


def plan_full_prefill(
    runner: LoopModelRunner, capture: LoopGraphCapture, sizes: tuple[int, ...]
) -> tuple[BatchExecutionDescriptor, ...]:
    """Agree on the same collective sequence before the first capture."""
    tp = runner.parallel_config.tensor_parallel_size
    shapes: tuple[BatchExecutionDescriptor, ...] = ()
    device = None
    error = None
    try:
        reason = (
            _tp_graph_ineligibility_reason(runner)
            if tp > 1
            else _graph_ineligibility_reason(runner)
        )
        config = runner.vllm_config
        if (
            reason is None
            and capture.supports_piecewise
            and sizes
            and config.kv_transfer_config is None
            and runner.dp_size == 1
        ):
            bounded = tuple(n for n in sizes if n <= runner.model_config.max_model_len)
            shapes = capture.prefill_shapes(bounded, config.scheduler_config.max_num_seqs)
            if shapes:
                device = torch.cuda.get_device_capability(runner.device)
    except Exception as exc:
        if tp == 1:
            raise
        # Every rank must reach the vote, even when a local probe failed.
        error = f"{type(exc).__name__}: {exc}"
    if tp == 1:
        return shapes
    local = (sizes if capture.supports_piecewise else (), shapes, device, error)
    votes: list[Any] = [None] * tp
    torch.distributed.all_gather_object(votes, local, group=get_tp_group().cpu_group)
    if any(vote is None or vote[3] is not None for vote in votes):
        raise RuntimeError(f"FULL prefill validation failed: {votes}")
    if any(vote[0] != local[0] for vote in votes):
        raise RuntimeError("TP ranks disagree on the PIECEWISE capture grid")
    if any(vote != local for vote in votes):
        logger.warning("Skipping FULL prefill because ranks disagree on shapes or device")
        return ()
    return shapes


def _supports_tp_graphs(runner: LoopModelRunner) -> bool:
    return _tp_graph_ineligibility_reason(runner) is None


def _supports_dp_graphs(runner: LoopModelRunner, layout: LoopLayout) -> bool:
    config = runner.vllm_config
    parallel = config.parallel_config
    return (
        layout.supports_dp_stage_lockstep
        and parallel.data_parallel_size > 1
        and parallel.tensor_parallel_size == 1
        and parallel.pipeline_parallel_size == 1
        and config.kv_transfer_config is None
        and _graph_ineligibility_reason(runner) is None
    )


def _intersect_inventories(
    graphs: LoopCudaGraphManager,
    local: tuple[CUDAGraphMode, dict] | None,
    inventories: list[tuple[CUDAGraphMode, dict] | None],
) -> None:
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
    if graphs.full_prefill_shapes:
        graphs.retain_prefill_shapes(
            tuple(d for d in graphs.full_prefill_shapes if (CUDAGraphMode.FULL, d) in common)
        )


def _coordinate_graphs(
    graphs: LoopCudaGraphManager,
    layout: LoopLayout,
    group: Any,
    eligible: bool,
    *,
    world_size: int | None = None,
) -> list[tuple[CUDAGraphMode, dict] | None]:
    """Gather graph inventories on `group.cpu_group` and intersect all size sets."""
    size = group.world_size if world_size is None else world_size
    # Equal inventories alone do not imply equal dispatch. For example,
    # PIECEWISE and FULL_AND_PIECEWISE route uniform decode differently.
    local = (graphs.mode, graphs.capture_inventory(layout)) if eligible else None
    inventories: list[tuple[CUDAGraphMode, dict] | None] = [None] * size
    torch.distributed.all_gather_object(inventories, local, group=group.cpu_group)
    # Retain only buckets with the same complete operation and layout signatures.
    # An empty intersection must also suppress rank-local exact graph hits.
    _intersect_inventories(graphs, local, inventories)
    graphs.sizes = frozenset(
        (
            *graphs.full_decode_sizes,
            *graphs.piecewise_sizes,
            *(d.num_tokens for d in graphs.full_prefill_shapes),
        )
    )
    return inventories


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
    inventories = _coordinate_graphs(graphs, layout, get_tp_group(), reason is None, world_size=tp)
    if not graphs.sizes:
        if all(inventory is None for inventory in inventories):
            cause, detail = f"startup:{reason}", str(reason)
        elif reason is not None:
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
    return bool(graphs.sizes)


def coordinate_dp_graphs(
    runner: LoopModelRunner, graphs: LoopCudaGraphManager, layout: LoopLayout
) -> bool:
    """Exchange completed stage graph captures across DP ranks and intersect buckets."""
    dp = runner.parallel_config.data_parallel_size
    if dp <= 1:
        return False
    inventories = _coordinate_graphs(
        graphs, layout, get_dp_group(), _supports_dp_graphs(runner, layout), world_size=dp
    )
    if all(inventory is None for inventory in inventories):
        return False

    # Retain only buckets with identical operation/layout signatures across every DP rank.
    # An empty intersection or partial veto still installs the DP proxy so all ranks stay eager.
    logger.info(
        "RLT shared DP graphs: FULL=%s PIECEWISE=%s",
        graphs.full_decode_sizes,
        graphs.piecewise_sizes,
    )
    return True


class LoopDPCudaGraphProxy:
    """Bridge upstream `dispatch_cg_and_sync_dp` onto `LoopCudaGraphManager`.

    Installed as `runner.cudagraph_manager` after `DP > 1` loop graph capture
    and inventory intersection so upstream `GPUModelRunner.execute_model()`
    synchronizes graph mode, padded width, and `num_tokens_across_dp` across all
    DP ranks (including idle dummy ranks) while delegating actual stage graph
    replay to `LoopCudaGraphManager`.
    """

    def __init__(self, runner: LoopModelRunner, graphs: LoopCudaGraphManager) -> None:
        self._runner = runner
        self._graphs = graphs

    def needs_capture(self) -> bool:
        return False

    @property
    def capture_stream(self) -> Any:
        return self._graphs.capture_stream

    def capture(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("LoopDPCudaGraphProxy cannot capture graphs after DP coordination")

    def captured_token_counts(self) -> list[int]:
        return sorted(set(self._graphs.full_decode_sizes) | set(self._graphs.piecewise_sizes))

    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int = 0,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        del max_query_len
        step = loop_execution.get()
        if (
            step is None
            or num_tokens <= 0
            or num_active_loras != 0
            or num_ubatches != 1
            or not self._graphs.warmed_up
        ):
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=num_active_loras,
                num_ubatches=num_ubatches,
            )

        # Keep dispatch a pure function of the synced arguments and globally intersected
        # graph inventories so upstream `sync_cudagraph_and_dp_padding` Call #2 always
        # returns an identical descriptor across active, 1-token prefill-tail, and dummy ranks.
        if uniform_token_count == 1 and self._graphs.mode.decode_mode() is CUDAGraphMode.FULL:
            padded = self._graphs.get_padded_num_reqs(num_tokens)
            if padded is not None:
                return BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.FULL,
                    num_tokens=padded,
                    num_reqs=padded,
                    uniform_token_count=1,
                    max_query_len=1,
                    num_active_loras=num_active_loras,
                    num_ubatches=num_ubatches,
                )

        if self._graphs.mode.mixed_mode() is CUDAGraphMode.PIECEWISE:
            padded = self._graphs.padded_piecewise_size(num_tokens)
            if padded is not None:
                return BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.PIECEWISE,
                    num_tokens=padded,
                    num_reqs=None,
                    num_active_loras=num_active_loras,
                    num_ubatches=num_ubatches,
                )

        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=num_active_loras,
            num_ubatches=num_ubatches,
        )

    def run_pw_graph(self, model: torch.nn.Module, model_inputs: dict[str, Any]) -> Any:
        # GPUModelRunner already entered set_forward_context with PIECEWISE mode,
        # synced num_tokens_across_dp, slot_mapping, and is_padding.
        return model(**model_inputs)

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> Any:
        step = loop_execution.get()
        state = step.dp_full_state if step is not None else None
        if step is None or state is None:
            raise RuntimeError("DP FULL loop graph replay missing prepared attention state")
        runner = self._runner
        step.dp_full_state = None
        slot_mappings_by_layer = build_slot_mappings_by_layer(
            state.slot_mappings, runner.kv_cache_config
        )
        num_tokens_across_dp = torch.full(
            (runner.dp_size,), desc.num_tokens, dtype=torch.int32, device="cpu"
        )
        model_inputs: dict[str, Any] = {
            "input_ids": state.input_batch.input_ids,
            "positions": state.input_batch.positions,
            "inputs_embeds": None,
            "intermediate_tensors": None,
            **(state.extra_inputs or {}),
        }
        with set_forward_context(
            state.attn_metadata,
            runner.vllm_config,
            num_tokens=desc.num_tokens,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            num_tokens_across_dp=num_tokens_across_dp,
            batch_descriptor=BatchDescriptor(num_tokens=desc.num_tokens),
            slot_mapping=slot_mappings_by_layer,
            is_padding=state.input_batch.is_padding,
        ):
            return runner.model(**model_inputs)


def check_graph_fallback(config: VllmConfig, step: LoopExecution, reason: str) -> None:
    """After dispatch peers can already be inside a captured collective."""
    if step.cudagraph_mode_override not in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE):
        return
    width = step.num_tokens_after_padding or sum(s.token_count for s in step.spans)
    if config.parallel_config.tensor_parallel_size > 1:
        # WorkerProc catches Exception but a non-output rank has no error
        # response. SystemExit reaches the executor's worker monitor instead.
        raise SystemExit(f"TP graph replay failed for {step.op.value} at width {width}: {reason}")
    if getattr(getattr(config, "parallel_config", None), "data_parallel_size", 1) > 1:
        raise SystemExit(f"DP graph replay failed for {step.op.value} at width {width}: {reason}")
    if config.kv_transfer_config is not None:
        raise RuntimeError(f"Required transfer graph replay failed: {reason}")
