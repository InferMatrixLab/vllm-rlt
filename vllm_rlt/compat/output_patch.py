"""Carry the final RLT trace through vLLM 0.35's Python output path."""

from functools import wraps

from vllm.outputs import CompletionOutput
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason, core_client
from vllm.v1.engine.output_processor import OutputProcessor, RequestState
from vllm.v1.metrics.stats import IterationStats

from vllm_rlt.core.output import LoopCompletionOutput, LoopEngineCoreOutput, LoopEngineCoreOutputs


def patch_output_processor() -> None:
    """Install before MPClient constructs its typed msgpack decoder."""
    if core_client.EngineCoreOutputs is LoopEngineCoreOutputs:
        return
    if core_client.EngineCoreOutputs is not EngineCoreOutputs:
        raise RuntimeError("rlt found an unexpected vLLM EngineCoreOutputs binding")

    update_stats = OutputProcessor._update_stats_from_output
    new_completion = RequestState._new_completion_output

    @wraps(update_stats)
    def update_with_depths(
        self: OutputProcessor,
        req_state: RequestState,
        engine_core_output: EngineCoreOutput,
        engine_core_timestamp: float | None,
        iteration_stats: IterationStats | None,
    ) -> None:
        # process_outputs has already looked up the child by internal ID here,
        # even when stats are disabled. Reuse that lookup and the native batch loop.
        if (
            isinstance(engine_core_output, LoopEngineCoreOutput)
            and engine_core_output.exit_depths is not None
            and req_state.output_kind == RequestOutputKind.FINAL_ONLY
        ):
            setattr(req_state, "_rlt_exit_depths", engine_core_output.exit_depths)
        update_stats(self, req_state, engine_core_output, engine_core_timestamp, iteration_stats)

    @wraps(new_completion)
    def completion_with_depths(
        self: RequestState,
        token_ids: list[int],
        finish_reason: FinishReason | None,
        stop_reason: int | str | None,
    ) -> CompletionOutput:
        output = new_completion(self, token_ids, finish_reason, stop_reason)
        depths = getattr(self, "_rlt_exit_depths", None)
        if depths is None:
            return output
        # Preserve the native fields before ParentRequest aggregates by index.
        return LoopCompletionOutput(**vars(output), exit_depths=depths)

    setattr(core_client, "EngineCoreOutputs", LoopEngineCoreOutputs)
    OutputProcessor._update_stats_from_output = update_with_depths  # type: ignore[method-assign]
    RequestState._new_completion_output = completion_with_depths  # type: ignore[method-assign]
