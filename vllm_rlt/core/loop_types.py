"""Work units exchanged between the loop scheduler and the model runner."""

from dataclasses import dataclass, fields
from enum import StrEnum
from operator import attrgetter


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

    @property
    def first_op(self) -> LoopOp:
        return LoopOp.PRELUDE if self.has_prelude else LoopOp.CORE

    @classmethod
    def from_model_config(cls, model_config) -> "LoopLayout":
        from vllm_rlt.models.looped_qwen35.config import (
            is_looped_qwen_model_config,
            resolve_looped_qwen_num_passes,
        )

        if is_looped_qwen_model_config(model_config):
            num_passes = resolve_looped_qwen_num_passes(model_config)
            return cls(num_passes, True, True, num_passes > 1)
        text = model_config.hf_text_config
        if text.model_type == "arloop":
            return cls(
                text.loop_count,
                False,
                False,
                False,
                async_core_lookahead=text.loop_count > 1,
            )
        if text.model_type == "ouro":
            return cls(
                text.total_ut_steps,
                False,
                False,
                True,
                early_exit=True,
                prefer_running_core=True,
                full_input_admission=True,
                async_core_lookahead=True,
                self_speculation=True,
            )
        if text.model_type == "dory":
            return cls(
                text.n_recurrent_loops,
                text.n_input_layers > 0,
                text.n_output_layers > 0,
                False,
            )
        loop = getattr(text, "loop_config", None)
        if loop and hasattr(text, "num_loop_passes"):
            return cls(
                text.num_loop_passes,
                True,
                True,
                loop["is_varloop"],
                self_speculation=True,
            )
        from vllm_rlt.models.looped_qwen4.config import (
            is_looped_qwen4_model_config,
            resolve_looped_qwen4_num_passes,
        )

        if is_looped_qwen4_model_config(model_config):
            num_passes = resolve_looped_qwen4_num_passes(model_config)
            return cls(num_passes, True, True, False)
        raise ValueError(f"the rlt scheduler does not support model type {text.model_type!r}")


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
