"""Loop execution plans with a vLLM SchedulerOutput view of the work."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Self

from vllm.outputs import CompletionOutput
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
from vllm.v1.outputs import LogprobsLists, ModelRunnerOutput

from vllm_rlt.core.loop_types import LoopOp, LoopSpan


class LoopEngineCoreOutput(EngineCoreOutput):
    # Append to vLLM's array-like wire format. Older rows omit this field.
    exit_depths: list[int] | None = None


class LoopEngineCoreOutputs(EngineCoreOutputs):
    # The client decoder needs the concrete row type to retain trailing fields.
    outputs: list[LoopEngineCoreOutput] = []  # type: ignore[assignment]


@dataclass
class LoopCompletionOutput(CompletionOutput):
    exit_depths: list[int] | None = None


@dataclass
class LoopSchedulerOutput(SchedulerOutput):
    op: LoopOp | None = None
    spans: tuple[LoopSpan, ...] = ()
    # A veto applies to every execution group. Only workers know the captures.
    force_eager: bool = False
    # True when optimistic adaptive execution relies on GPU-masked packed decode.
    requires_async_masking: bool = False
    discarded_states: dict[str, tuple[int, ...]] = field(default_factory=dict)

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


def can_run_transfer_only(output: SchedulerOutput) -> bool:
    """A transfer-only dispatch bypasses all model and worker state updates."""
    empty = LoopSchedulerOutput.make_empty()
    empty.kv_connector_metadata = output.kv_connector_metadata
    empty.has_pending_kv_transfers = output.has_pending_kv_transfers
    empty.iteration_details = output.iteration_details
    return output == empty


@dataclass(slots=True)
class LoopModelRunnerOutput(ModelRunnerOutput):
    # Ordered by span, with None for spans that do not exit on this step.
    exit_depths: tuple[int | None, ...] = ()
    draft_tokens: dict[str, int] | None = None
    logprobs_by_request: dict[str, LogprobsLists] = field(default_factory=dict)
