"""Check when an MRv2 decode frame can cross a loop pass boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.ec_connector import NO_OP_EC_CONNECTOR
from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR

from vllm_rlt.core.loop_types import LoopOp, LoopSpan, is_draft_span
from vllm_rlt.worker.loop_execution import CoreReplayFrame

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import ExecuteModelState

    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
    from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch
    from vllm_rlt.worker.model_runner import LoopModelRunner

    ForwardArgs = tuple[tuple[Any, ...], dict[str, Any]]


def invalidates_prepared_batch(output: LoopSchedulerOutput) -> bool:
    """Request or KV changes require unpacking the batch before updating its owners."""
    return bool(
        output.finished_req_ids
        or output.preempted_req_ids
        or output.scheduled_new_reqs
        or output.discarded_states
        or output.new_block_ids_to_zero
        or output.kv_cache_block_copies
        or any(blocks is not None for blocks in output.scheduled_cached_reqs.new_block_ids)
    )


def requires_input_preparation(output: LoopSchedulerOutput) -> bool:
    """MRv2 must process these updates even if the same packed rows survive."""
    cached = output.scheduled_cached_reqs
    return bool(
        output.op is None
        or cached.new_token_ids
        or len(cached.new_block_ids) != len(cached.req_ids)
        or output.scheduled_encoder_inputs
        or output.free_encoder_mm_hashes
        or output.encoder_input_updates
    )


def _direct_decode(span: LoopSpan, first: LoopSpan) -> bool:
    """One target token at one pass, with no sampling or branch decisions."""
    return (
        span.token_count == 1
        and not span.prefill
        and not span.sample
        and not span.explicit_position
        and not span.check_exit
        and not is_draft_span(span)
        and span.depth == first.depth
        and span.last_core == first.last_core
    )


@dataclass(frozen=True, slots=True, eq=False)
class CoreReplayController:
    """One serving capture's policy. Only PreparedBatch owns the borrowed views."""

    graphs: LoopCudaGraphManager
    mode: CUDAGraphMode
    full_sizes: tuple[int, ...]

    @classmethod
    def for_runner(cls, runner: LoopModelRunner) -> Self | None:
        # The caller uses LoopInputBuilder.supports_layout(runner, ()) to check
        # decode pipelining, PCP/DCP, speculation and microbatching.
        graphs = runner._loop_cudagraph_manager
        if (
            graphs is None
            or not graphs.full_decode_sizes
            or graphs.mode.decode_mode() is not CUDAGraphMode.FULL
        ):
            return None
        # The model must explicitly allow skipping preprocess_state / prepare_inputs.
        supports = getattr(runner.model_state, "supports_direct_core_replay", None)
        if not callable(supports) or supports(runner) is not True:
            return None
        # A model can sample on its final Core even when no span requests it.
        # Only MRv2 builds the state needed by that sampler.
        if (
            getattr(runner.model, "rlt_core_samples", False)
            or runner.parallel_config.enable_eplb
            or runner.uses_inputs_embeds
            or runner.use_aux_hidden_state_outputs
            or runner.aux_output_connector is not None
            or runner.kv_connector is not NO_OP_KV_CONNECTOR
            or runner.ec_connector is not NO_OP_EC_CONNECTOR
        ):
            return None
        return cls(graphs, graphs.mode, graphs.full_decode_sizes)

    def _accepts(
        self, step: LoopExecution, batch: PreparedBatch, forward_args: ForwardArgs
    ) -> bool:
        # Worker may pass intermediate_tensors=None. Anything else belongs to MRv2.
        args, kwargs = forward_args
        if kwargs or (args and (len(args) != 1 or args[0] is not None)):
            return False
        if not step.spans or step.compact_core or step.packed_core or step.merged_core:
            return False
        return (
            not step.explicit_positions
            and batch.keep_model_state
            and batch.packed_state is not None
            and step.cudagraph_manager is self.graphs
            and self.graphs.mode is self.mode
            and self.graphs.full_decode_sizes == self.full_sizes
            and batch.descriptor.cg_mode is CUDAGraphMode.FULL
            and not batch.descriptor.num_active_loras
            and batch.descriptor.num_tokens == batch.input_batch.num_tokens_after_padding
        )

    def make_frame(
        self,
        step: LoopExecution,
        batch: PreparedBatch,
        state: ExecuteModelState | None,
        forward_args: ForwardArgs,
    ) -> CoreReplayFrame | None:
        if step.op not in (LoopOp.PRELUDE, LoopOp.CORE) or step.prepared_batch is not batch:
            return None
        if step.op is LoopOp.CORE and step.spans and step.spans[0].last_core:
            return None
        # Keep the width selected by _pad_graph_inputs for this capture.
        if (
            not step.is_uniform_decode
            or step.cudagraph_mode_override is not CUDAGraphMode.FULL
            or not self._accepts(step, batch, forward_args)
            or (step.num_tokens_after_padding or len(step.spans)) != batch.descriptor.num_tokens
        ):
            return None
        metadata = batch.attn_metadata
        if state is None or state.attn_metadata is not metadata or metadata is None:
            return None
        if (
            state.input_batch is not batch.input_batch
            or not isinstance(state.slot_mappings_by_layer, dict)
            or state.aux_hidden_states is not None
            or state.ec_connector_output is not None
            or state.dp_sync_state is not None
            or state.num_spec_tokens_to_schedule
        ):
            return None
        first = step.spans[0]
        if not all(_direct_decode(span, first) for span in step.spans):
            return None
        return CoreReplayFrame(
            batch.row_keys,
            batch.descriptor.num_tokens,
            batch.input_batch,
            metadata,
            state.slot_mappings_by_layer,
            batch.model_positions,
        )

    def matches(
        self,
        runner: LoopModelRunner,
        step: LoopExecution,
        output: LoopSchedulerOutput,
        batch: PreparedBatch,
        frame: CoreReplayFrame,
        forward_args: ForwardArgs,
    ) -> bool:
        # Request deltas have already been applied by _update_loop_requests.
        if step.op is not LoopOp.CORE or not self._accepts(step, batch, forward_args):
            return False
        if (
            batch.input_batch is not frame.input_batch
            or batch.attn_metadata is not frame.attn_metadata
            or batch.row_keys != frame.row_keys
            or batch.descriptor.num_tokens != frame.width
        ):
            return False
        cached = output.scheduled_cached_reqs
        names = cached.req_ids
        starts = cached.num_computed_tokens
        scheduled = output.num_scheduled_tokens
        if names != frame.input_batch.req_ids or not (
            len(step.spans)
            == len(names)
            == len(starts)
            == len(scheduled)
            == output.total_num_scheduled_tokens
            == len(frame.row_keys)
        ):
            return False

        # Keep request order, physical slot and token position tied to the same row.
        slots = runner.req_states.req_id_to_index
        computed = runner.req_states.num_computed_tokens_np
        first = step.spans[0]
        for i, span in enumerate(step.spans):
            name, slot, start, count, prefill = frame.row_keys[i]
            if not _direct_decode(span, first):
                return False
            if not (span.request_id == name == names[i]):
                return False
            if prefill or count != 1 or scheduled.get(name) != 1 or slots.get(name) != slot:
                return False
            if not (span.token_start == start == starts[i] == computed[slot]):
                return False
        return True
