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
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
    from vllm_rlt.worker.loop_execution import LoopExecution
    from vllm_rlt.worker.model_runner import LoopModelRunner

logger = init_logger("vllm.rlt.parallel_graph")


def _supports_tp_graphs(runner: LoopModelRunner) -> bool:
    from vllm.v1.executor.abstract import Executor
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    config = runner.vllm_config
    parallel = config.parallel_config
    supports = getattr(runner.model_state, "supports_tp_graph_padding", None)
    # One scheduled row per request, one TP group and no external state owner.
    # A worker exit must be observed even when only rank zero returns the RPC.
    return (
        supports is not None
        and parallel.world_size == parallel.tensor_parallel_size
        and parallel.data_parallel_size == 1
        and (
            not parallel.enable_expert_parallel
            or bool(getattr(runner.model_state, "supports_tp_ep_graph_padding", False))
        )
        and config.kv_transfer_config is None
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


def _supports_dp_graphs(runner: LoopModelRunner) -> bool:
    config = runner.vllm_config
    parallel = config.parallel_config
    supports = getattr(runner.model_state, "supports_dp_graph_padding", None)
    return (
        supports is not None
        and parallel.data_parallel_size > 1
        and parallel.tensor_parallel_size == 1
        and parallel.pipeline_parallel_size == 1
        and config.kv_transfer_config is None
        and config.lora_config is None
        and config.speculative_config is None
        and not LoopRuntimeConfig.from_additional_config(
            cast(Mapping[str, object], config.additional_config)
        ).self_speculation
        and runner.fast_prefill is None
        and runner._supports_input_layout(())
        and supports(runner)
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
    _intersect_inventories(graphs, local, inventories)
    logger.info(
        "RLT shared TP graphs: FULL=%s PIECEWISE=%s",
        graphs.full_decode_sizes,
        graphs.piecewise_sizes,
    )
    return True


def coordinate_dp_graphs(
    runner: LoopModelRunner, graphs: LoopCudaGraphManager, layout: LoopLayout
) -> bool:
    """Exchange completed stage graph captures across DP ranks and intersect buckets."""
    dp = runner.parallel_config.data_parallel_size
    if dp <= 1:
        return False
    local = (graphs.mode, graphs.capture_inventory(layout)) if _supports_dp_graphs(runner) else None
    inventories: list[tuple[CUDAGraphMode, dict] | None] = [None] * dp
    torch.distributed.all_gather_object(inventories, local, group=get_dp_group().cpu_group)
    if all(inventory is None for inventory in inventories):
        # Suppress any rank-local stage graph hits when DP graphs are unsupported.
        graphs.full_decode_sizes = ()
        graphs.piecewise_sizes = ()
        graphs.sizes = frozenset()
        return False

    # Retain only buckets with identical operation/layout signatures across every DP rank.
    # An empty intersection still installs the DP proxy so all ranks stay fail-closed eager.
    _intersect_inventories(graphs, local, inventories)
    graphs.sizes = frozenset((*graphs.full_decode_sizes, *graphs.piecewise_sizes))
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
        if step is None or step.dp_full_attn is None:
            raise RuntimeError("DP FULL loop graph replay missing prepared attention state")
        runner = self._runner
        input_batch, attn_metadata, slot_mappings = step.dp_full_attn
        extra_inputs = step.dp_full_extra_inputs or {}
        try:
            step.dp_full_attn = None
            step.dp_full_extra_inputs = None

            slot_mappings_by_layer = build_slot_mappings_by_layer(
                slot_mappings, runner.kv_cache_config
            )
            num_tokens_across_dp = torch.full(
                (runner.dp_size,), desc.num_tokens, dtype=torch.int32, device="cpu"
            )
            model_inputs: dict[str, Any] = {
                "input_ids": input_batch.input_ids,
                "positions": input_batch.positions,
                "inputs_embeds": None,
                "intermediate_tensors": None,
                **extra_inputs,
            }
            with set_forward_context(
                attn_metadata,
                runner.vllm_config,
                num_tokens=desc.num_tokens,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                num_tokens_across_dp=num_tokens_across_dp,
                batch_descriptor=BatchDescriptor(num_tokens=desc.num_tokens),
                slot_mapping=slot_mappings_by_layer,
                is_padding=input_batch.is_padding,
            ):
                return runner.model(**model_inputs)
        finally:
            step.dp_full_attn = None
            step.dp_full_extra_inputs = None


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
