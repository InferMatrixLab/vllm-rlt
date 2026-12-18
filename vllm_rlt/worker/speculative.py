"""Retain uncommitted drafts and verify greedy speculative blocks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_rlt.worker.model_runner import LoopModelRunner


@torch.inference_mode()
def store_mixed_block_drafts(
    runner: LoopModelRunner,
    step: LoopExecution | None,
    input_batch: InputBatch,
    sampled_token_ids: torch.Tensor,
) -> None:
    if step is None or step.op is not LoopOp.CODA:
        return
    rows = [
        row
        for row, span in enumerate(step.ordered_spans)
        if span.draft_coda and span.block_start is not None
    ]
    if not rows:
        return
    row_ids = async_tensor_h2d(rows, dtype=torch.long, device=sampled_token_ids.device)
    step.uncommitted_row_ids = row_ids
    slots = input_batch.idx_mapping.index_select(0, row_ids).long()
    tokens = sampled_token_ids.index_select(0, row_ids)[:, 0]
    runner._block_draft_token_ids[slots, 0] = tokens.to(runner._block_draft_token_ids.dtype)


@torch.inference_mode()
def store_block_drafts(runner: LoopModelRunner, spans: tuple[LoopSpan, ...]) -> None:
    execution, runner.execute_model_state = runner.execute_model_state, None
    assert execution is not None and execution.hidden_states is not None
    batch = execution.input_batch
    tokens = _greedy_block_tokens(runner, execution.hidden_states[: batch.num_tokens])
    columns = async_tensor_h2d(
        [span.token_start - span.block_start for span in spans],  # type: ignore[operator]
        dtype=torch.long,
        device=tokens.device,
    )
    runner._block_draft_token_ids[batch.idx_mapping.long(), columns] = tokens


def _greedy_block_tokens(runner: LoopModelRunner, hidden_states: torch.Tensor) -> torch.Tensor:
    logits = runner.model_state.compute_sample_logits(hidden_states)
    if runner.masked_token_ids is not None:
        logits.index_fill_(-1, runner.masked_token_ids, float("-inf"))
    return logits.argmax(-1)


@torch.inference_mode()
def verify_speculative_block(runner: LoopModelRunner) -> AsyncOutput:
    execution, runner.execute_model_state = runner.execute_model_state, None
    assert execution is not None and execution.hidden_states is not None
    batch = execution.input_batch
    target = _greedy_block_tokens(runner, execution.hidden_states[: batch.num_tokens])
    width = int(batch.num_scheduled_tokens.max())
    columns = torch.arange(width, device=target.device)
    offsets = batch.query_start_loc[: batch.num_reqs + 1]
    lengths = offsets.diff()
    rows = offsets[:-1, None] + columns
    target = target[rows.clamp_max(batch.num_tokens - 1)]
    drafts = runner._block_draft_token_ids[:, : width - 1].index_select(0, batch.idx_mapping)
    # Keep the target prefix through the first mismatch, or the bonus row.
    matches = (target[:, :-1] == drafts) & (columns[:-1] < lengths[:, None] - 1)
    sampled = matches.cumprod(dim=1, dtype=torch.int32).sum(dim=1, dtype=torch.int32) + 1
    rejected = lengths - sampled
    result = ModelRunnerOutput(
        req_ids=batch.req_ids,
        sampled_token_ids=[],
        cudagraph_stats=execution.cudagraph_stats,
    )
    output = AsyncOutput(
        result,
        SamplerOutput(target, None, None, sampled, rejected),
        sampled,
        runner.main_stream,
        runner.output_copy_stream,
        runner.check_ep_fault,
        None,
    )
    runner.postprocess_sampled(batch.idx_mapping, target, sampled, rejected, offsets)
    return output


def mask_draft_samples(step: LoopExecution | None, num_sampled: torch.Tensor) -> torch.Tensor:
    if (
        step is not None
        and step.op is LoopOp.CODA
        and any(span.draft_coda for span in step.ordered_spans)
    ):
        row_ids = step.uncommitted_row_ids
        if row_ids is None:
            rows = [i for i, span in enumerate(step.ordered_spans) if span.draft_coda]
            row_ids = async_tensor_h2d(rows, dtype=torch.long, device=num_sampled.device)
            step.uncommitted_row_ids = row_ids
        num_sampled = num_sampled.clone()
        num_sampled.index_fill_(0, row_ids, 0)
    return num_sampled
