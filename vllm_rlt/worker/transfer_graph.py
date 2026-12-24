"""Resolve the shared PD graph width once, before inspecting rank-local rows."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from vllm.config.compilation import CUDAGraphMode

from vllm_rlt.core.pd_prelude import valid_decode_installation
from vllm_rlt.worker.graph_utils import get_padded_size
from vllm_rlt.worker.parallel_graph import check_graph_fallback

if TYPE_CHECKING:
    from typing import Self

    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import BatchReqState

    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
    from vllm_rlt.worker.loop_execution import InputRowKey, LoopExecution


@dataclass(frozen=True, slots=True)
class TransferGraphPlan:
    # NONE is an explicit eager decision. It must bypass ordinary TP padding.
    mode: CUDAGraphMode = CUDAGraphMode.NONE
    live: int = 0
    physical: int = 0

    @classmethod
    def select(
        cls,
        graphs: LoopCudaGraphManager,
        output: LoopSchedulerOutput,
        *,
        direct: bool,
        coordinated: bool,
    ) -> Self:
        parallel = graphs.config.parallel_config
        if (
            output.transfer_replay is None
            or not direct
            or parallel.data_parallel_size != 1
            or (parallel.tensor_parallel_size > 1 and not coordinated)
        ):
            return cls()
        spans = output.spans
        live = output.total_num_scheduled_tokens
        if (
            output.kv_connector_metadata is not None
            or not spans
            or output.scheduled_spec_decode_tokens
            or len(output.num_scheduled_tokens) != len(spans)
            or any(output.num_scheduled_tokens.get(s.request_id) != s.token_count for s in spans)
        ):
            raise RuntimeError("Invalid transfer replay plan")
        if graphs.mode is CUDAGraphMode.PIECEWISE:
            if not all(s.prefill and not s.explicit_position for s in spans) or (
                sum(s.token_count for s in spans) != live
            ):
                raise RuntimeError("Invalid transfer prefill geometry")
            mode, sizes = CUDAGraphMode.PIECEWISE, graphs.piecewise_sizes
        elif graphs.mode is CUDAGraphMode.FULL_DECODE_ONLY:
            if (
                not valid_decode_installation(output)
                or live != len(spans)
                or any(s.token_count != 1 or s.explicit_position for s in spans)
            ):
                raise RuntimeError("Invalid transfer decode geometry")
            mode, sizes = CUDAGraphMode.FULL, graphs.full_decode_sizes
        else:
            return cls()
        if output.transfer_replay == "exact":
            return cls(mode, live, live) if live in sizes else cls()
        if output.transfer_replay != "padded":
            raise RuntimeError("Unknown transfer replay policy")
        physical = get_padded_size(sizes, live)
        return cls(mode, live, physical) if physical is not None else cls()

    def bind(
        self,
        config: VllmConfig,
        step: LoopExecution,
        batch: BatchReqState,
        desc: BatchExecutionDescriptor,
        rows: tuple[InputRowKey, ...] | None,
    ) -> BatchExecutionDescriptor:
        if self.mode is CUDAGraphMode.NONE:
            return desc
        decode = self.mode is CUDAGraphMode.FULL
        step.is_uniform_decode = decode
        step.cudagraph_mode_override = self.mode
        if self.physical > self.live:
            step.num_tokens_after_padding = self.physical
        # The imported suffix still owns a prompt position. MRv2 must agree
        # that every row can run as decode before a rank enters a collective.
        if (
            rows is None
            or len(rows) != len(step.spans)
            or batch.num_tokens != self.live
            or (decode and not batch.decode_graph_eligible)
            or (not decode and not all(prefill for _, _, _, _, prefill in rows))
        ):
            check_graph_fallback(config, step, "incompatible local rows")
        return replace(
            desc,
            cg_mode=self.mode,
            num_reqs=self.physical if decode else None,
            num_tokens=self.physical,
            uniform_token_count=1 if decode else None,
            max_query_len=1 if decode else None,
        )
