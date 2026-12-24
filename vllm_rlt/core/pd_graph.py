"""Authorize one replay policy for the whole logical PD step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.request import RequestStatus

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.core.pd_prelude import valid_decode_installation

if TYPE_CHECKING:
    from collections.abc import Container, Mapping
    from typing import Self

    from vllm.config import VllmConfig

    from vllm_rlt.core.loop_types import LoopSpan
    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.core.request import LoopRequest
    from vllm_rlt.core.state import _RequestState


@dataclass(frozen=True, slots=True)
class TransferGraphPolicy:
    producer: bool
    padding: bool
    first_prelude: bool = False

    @classmethod
    def from_config(cls, config: VllmConfig, *, producer: bool) -> Self | None:
        transfer = config.kv_transfer_config
        assert transfer is not None and config.model_config is not None
        padding = transfer.get_from_extra_config("rlt_graph_padding", False)
        eager = config.model_config.enforce_eager
        if not isinstance(padding, bool) or (padding and eager):
            raise ValueError("rlt_graph_padding requires a boolean and an enabled PD graph mode")
        first_prelude = transfer.get_from_extra_config("rlt_first_prelude_graph", False)
        if not isinstance(first_prelude, bool) or (first_prelude and (producer or eager)):
            raise ValueError("rlt_first_prelude_graph requires a boolean and D decode graphs")
        if eager:
            return None
        expected = CUDAGraphMode.PIECEWISE if producer else CUDAGraphMode.FULL_DECODE_ONLY
        if config.compilation_config.cudagraph_mode is not expected:
            role = "P" if producer else "D"
            raise ValueError(f"NIXL {role} supports eager execution or {expected.name}")
        return cls(producer, padding, first_prelude)

    def authorize(
        self,
        output: LoopSchedulerOutput,
        states: Mapping[str, _RequestState],
        pending_reads: Container[str],
    ) -> None:
        # Authorize the entire step only after the worker can install every imported row.
        output.transfer_replay = None
        installing = bool(output.scheduled_new_reqs)
        if (
            not output.spans
            or output.kv_connector_metadata is not None
            or output.scheduled_spec_decode_tokens
            or len(output.num_scheduled_tokens) != len(output.spans)
            or (
                not self.producer
                and (
                    (installing and not self.first_prelude)
                    or not valid_decode_installation(output)
                    or output.total_num_scheduled_tokens != len(output.spans)
                )
            )
        ):
            return
        for span in output.spans:
            req = states[span.request_id].request
            if (
                span.explicit_position
                or span.depth != output.spans[0].depth
                or req.status != RequestStatus.RUNNING
                or span.request_id in pending_reads
            ):
                return
            if self.producer:
                if (
                    not span.prefill
                    or req.kv_transfer_params is None
                    or req.num_preemptions
                    or span.token_start != req.num_computed_tokens
                    or span.token_end > req.num_prompt_tokens
                ):
                    return
            elif not self._decode_row(output.op, span, req, installing=installing):
                return
        output.transfer_replay = "padded" if self.padding else "exact"

    @staticmethod
    def _decode_row(
        op: LoopOp | None, span: LoopSpan, req: LoopRequest, *, installing: bool
    ) -> bool:
        if span.token_count != 1:
            return False
        if not span.prefill:
            return req.num_output_tokens > 0
        if installing:
            route = req.kv_transfer_params
            if route is None or route.get("remote_num_tokens") != span.token_start:
                return False
        elif op not in (LoopOp.CORE, LoopOp.CODA):
            return False
        return (
            span.chunk_id == 0
            and 0 < span.token_start == req.num_computed_tokens
            and span.token_end == req.num_prompt_tokens
            and not req.num_output_tokens
            and not req.num_preemptions
        )
