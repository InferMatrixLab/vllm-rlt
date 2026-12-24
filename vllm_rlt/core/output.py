"""Loop execution plans with a vLLM SchedulerOutput view of the work."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Self

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import LogprobsLists, ModelRunnerOutput

from vllm_rlt.core.loop_types import LoopOp, LoopSpan


@dataclass
class LoopSchedulerOutput(SchedulerOutput):
    op: LoopOp | None = None
    spans: tuple[LoopSpan, ...] = ()
    discarded_states: dict[str, tuple[int, ...]] = field(default_factory=dict)

    @property
    def needs_sampling_control(self) -> bool:
        """Grammar or speculative work can require a separate sampling phase."""
        return bool(
            self.has_structured_output_requests
            or self.has_structured_output_spec_decode
            or self.pending_structured_output_tokens
            or self.scheduled_spec_decode_tokens
            or self.num_spec_tokens_to_schedule
        )

    if TYPE_CHECKING:
        # vLLM constructs using cls even though its return type names the base class.
        @classmethod
        def make_empty(cls) -> Self: ...

    @classmethod
    def for_step(cls, op: LoopOp, spans: Iterable[LoopSpan]) -> "LoopSchedulerOutput":
        output = cls.make_empty()
        output.spans = tuple(spans)
        if not output.spans:
            raise ValueError("a loop op requires at least one span")
        output.op = op
        counts = output.num_scheduled_tokens
        for span in output.spans:
            counts[span.request_id] = counts.get(span.request_id, 0) + span.token_count
        output.total_num_scheduled_tokens = sum(counts.values())
        return output


@dataclass(slots=True)
class LoopModelRunnerOutput(ModelRunnerOutput):
    # Ordered by span, with None for spans that do not exit on this step.
    exit_depths: tuple[int | None, ...] = ()
    draft_tokens: dict[str, int] | None = None
    logprobs_by_request: dict[str, LogprobsLists] = field(default_factory=dict)
