"""Work units exchanged between the loop scheduler and the model runner."""

from collections.abc import Callable
from dataclasses import dataclass, fields
from enum import StrEnum
from operator import attrgetter
from typing import Any


class LoopOp(StrEnum):
    PRELUDE = "prelude"
    CORE = "core"
    CODA = "coda"


@dataclass(frozen=True, slots=True)
class LoopLayout:
    num_loops: int
    has_prelude: bool
    has_coda: bool
    variable_depth: bool
    early_exit: bool = False
    self_speculation: bool = False
    prefer_running_core: bool = False
    full_input_admission: bool = False
    async_core_lookahead: bool = False
    # A separate Coda samples, so decode Cores may consume a tentative Prelude.
    supports_early_decode_core: bool = False

    @property
    def first_op(self) -> LoopOp:
        return LoopOp.PRELUDE if self.has_prelude else LoopOp.CORE

    @classmethod
    def from_model_config(cls, model_config: Any) -> "LoopLayout":
        # vLLM has already selected one implementation from the HF candidates.
        architecture = getattr(model_config, "architecture", None)
        if not isinstance(architecture, str) or not architecture.strip():
            raise ValueError("Missing or invalid model architecture for RLT loop layout")
        builder = _LOOP_LAYOUT_BUILDERS.get(architecture)
        if builder is None:
            raise ValueError(f"Unsupported RLT model architecture {architecture!r}")
        return builder(model_config)


LoopLayoutBuilder = Callable[[Any], LoopLayout]
_LOOP_LAYOUT_BUILDERS: dict[str, LoopLayoutBuilder] = {}


def register_loop_layout(architecture: str, builder: LoopLayoutBuilder) -> None:
    """Register a layout builder, allowing repeated registration of the same function."""
    existing = _LOOP_LAYOUT_BUILDERS.get(architecture)
    if existing is not None and existing is not builder:
        raise ValueError(f"Conflicting loop layout for architecture {architecture!r}")
    _LOOP_LAYOUT_BUILDERS[architecture] = builder


@dataclass(frozen=True, slots=True)
class LoopSpan:
    """A contiguous range of token positions at one loop depth."""

    request_id: str
    token_start: int
    token_count: int
    depth: int
    prefill: bool = False
    last_core: bool = False
    sample: bool = False
    exit_threshold: float | None = None
    min_loops: int = 1
    propose_draft: bool = False
    draft_coda: bool = False
    input_token: int | None = None
    coda_remainder: int = 0
    chunk_id: int = 0
    explicit_position: bool = False
    block_start: int | None = None

    def __post_init__(self) -> None:
        if self.token_start < 0 or self.token_count < 1 or self.depth < 0:
            raise ValueError("loop span needs a nonnegative start and depth and positive count")
        if self.coda_remainder < 0 or (self.coda_remainder and (not self.prefill or self.sample)):
            raise ValueError("a CODA remainder requires a nonsampling prefill prefix")

    def __reduce__(self):
        # Frozen slots normally reflect over every field on both sides of
        # each MP dispatch. Reuse the constructor and its validation instead.
        return type(self), _span_args(self)

    @property
    def token_end(self) -> int:
        return self.token_start + self.token_count

    @property
    def check_exit(self) -> bool:
        return self.exit_threshold is not None

    @property
    def verifies_block(self) -> bool:
        return self.block_start is not None and self.token_count > 1


_span_args = attrgetter(*(field.name for field in fields(LoopSpan)))


def is_draft_span(span: LoopSpan) -> bool:
    return (
        span.propose_draft
        or span.draft_coda
        or span.block_start is not None
        or span.input_token is not None
    )


def has_draft_work(spans: tuple[LoopSpan, ...]) -> bool:
    """Draft work can share a pass with regular rows, including in the last row."""
    return any(map(is_draft_span, spans))
