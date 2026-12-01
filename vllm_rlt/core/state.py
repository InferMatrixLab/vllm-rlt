"""Authoritative request progress and in-flight submission records."""

from dataclasses import dataclass, field

from vllm_rlt.core.loop import LoopOp, LoopSpan
from vllm_rlt.core.request import LoopRequest


@dataclass(slots=True)
class _SpeculativeBlock:
    start: int
    width: int


@dataclass(slots=True)
class _SpanProgress:
    start: int
    token_count: int
    depth_limit: int
    prefill: bool
    produces_token: bool
    adaptive: bool
    next_op: LoopOp | None
    next_depth: int = 0
    completed_depth: int = -1
    draft_coda: bool = False
    draft_token: int | None = None
    input_token: int | None = None
    tentative: bool = False
    awaiting_coda_at: int | None = None
    coda_tail: bool = False
    chunk_id: int = 0
    block: _SpeculativeBlock | None = None
    ready_dispatch: int | None = None


@dataclass(slots=True)
class _RequestState:
    request: LoopRequest
    spans: dict[int, _SpanProgress] = field(default_factory=dict)
    known_to_worker: bool = False
    in_flight: int = 0
    newly_allocated: tuple[list[int], ...] | None = None
    next_chunk_id: int = 0
    ready_dispatch: int | None = None


@dataclass(slots=True)
class _Submission:
    state: _RequestState
    work: _SpanProgress
    span: LoopSpan
    advanced: bool


ScheduledSpans = list[tuple[_RequestState, LoopSpan]]
