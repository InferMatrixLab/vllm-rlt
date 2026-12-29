"""Authoritative request progress and in-flight submission records."""

from dataclasses import dataclass, field

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.core.request import LoopRequest


@dataclass(slots=True)
class _SpeculativeBlock:
    token_start: int
    token_count: int


@dataclass(slots=True)
class _SpanProgress:
    token_start: int
    token_count: int
    depth_limit: int
    prefill: bool
    produces_token: bool
    adaptive: bool
    next_op: LoopOp | None
    next_depth: int = 0
    completed_depth: int = -1
    draft_eligible: bool = False
    draft_coda: bool = False
    draft_token: int | None = None
    input_token: int | None = None
    tentative: bool = False
    awaiting_commit_at: int | None = None
    coda_tail: bool = False
    chunk_id: int = 0
    speculative_block: _SpeculativeBlock | None = None
    ready_since_dispatch: int | None = None
    encoder_inputs: tuple[int, ...] = ()


@dataclass(slots=True)
class _RequestState:
    request: LoopRequest
    spans: dict[int, _SpanProgress] = field(default_factory=dict)
    num_in_flight_spans: int = 0
    new_block_ids: tuple[list[int], ...] | None = None
    next_chunk_id: int = 0
    ready_since_dispatch: int | None = None
    has_shallow_decode: bool = False


@dataclass(slots=True)
class _Submission:
    state: _RequestState
    work: _SpanProgress
    span: LoopSpan
    advanced_after_schedule: bool
    superseded: bool = False


ScheduledSpans = list[tuple[_RequestState, LoopSpan]]
