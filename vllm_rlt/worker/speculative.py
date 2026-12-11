"""Retain uncommitted drafts and verify speculative blocks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.sampling_params import SamplingParams
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.input_batch import InputBatch, expand_idx_mapping
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution

if TYPE_CHECKING:
    import numpy as np
    from vllm.v1.worker.gpu.sample.states import SamplingStates

    from vllm_rlt.worker.model_runner import LoopModelRunner


def _has_stochastic_rows(runner: LoopModelRunner, batch: InputBatch) -> bool:
    sampler = getattr(runner, "sampler", None)
    if sampler is None or getattr(runner, "_block_draft_logits", None) is None:
        return False
    return bool((sampler.sampling_states.temperature.np[batch.idx_mapping_np] > 0).any())


@torch.inference_mode()
def store_block_drafts(runner: LoopModelRunner, spans: tuple[LoopSpan, ...]) -> None:
    execution, runner.execute_model_state = runner.execute_model_state, None
    assert execution is not None and execution.hidden_states is not None
    batch = execution.input_batch
    hidden = execution.hidden_states[: batch.num_tokens]
    columns = async_tensor_h2d(
        [span.token_start - span.block_start for span in spans],  # type: ignore[operator]
        dtype=torch.long,
        device=hidden.device,
    )
    tokens = (
        _sample_block_drafts(runner, batch, hidden, columns)
        if _has_stochastic_rows(runner, batch)
        else _greedy_block_tokens(runner, hidden)
    )
    runner._block_draft_token_ids[batch.idx_mapping.long(), columns] = tokens


def _block_logits(runner: LoopModelRunner, hidden_states: torch.Tensor) -> torch.Tensor:
    logits = runner.model_state.compute_sample_logits(hidden_states)
    if runner.masked_token_ids is not None:
        logits.index_fill_(-1, runner.masked_token_ids, float("-inf"))
    return logits


def _greedy_block_tokens(runner: LoopModelRunner, hidden_states: torch.Tensor) -> torch.Tensor:
    return _block_logits(runner, hidden_states).argmax(-1)


def _filter_block_logits(
    sampling: SamplingStates,
    logits: torch.Tensor,
    slots: torch.Tensor,
    idx_mapping_np: np.ndarray,
) -> torch.Tensor:
    # Block eligibility covers sampling controls independent of token history.
    # Callers pass a writable FP32 tensor they own.
    sampling.apply_temperature(logits, slots, idx_mapping_np)
    sampling.apply_min_p(logits, slots, idx_mapping_np)
    return sampling.apply_top_k_top_p(logits, slots, idx_mapping_np)


def _sample_block_drafts(
    runner: LoopModelRunner, batch: InputBatch, hidden: torch.Tensor, columns: torch.Tensor
) -> torch.Tensor:
    assert runner.sampler is not None and runner._block_draft_logits is not None
    sampling = runner.sampler.sampling_states
    logits = _block_logits(runner, hidden).float()
    filtered = _filter_block_logits(
        sampling, logits.clone(), batch.idx_mapping, batch.idx_mapping_np
    )
    # The verifier scales the cache by temperature once. Preserve the sampled
    # support while retaining the original logits of its remaining tokens.
    logits.masked_fill_(filtered.isneginf(), float("-inf"))
    return gumbel_sample(
        filtered,
        batch.idx_mapping,
        sampling.temperature.gpu,
        sampling.seeds.gpu,
        batch.positions[: batch.num_tokens],
        apply_temperature=False,
        is_drafting=True,
        logits_cache=runner._block_draft_logits.values,
        logits_cache_col=columns,
        logits_cache_source=logits,
        use_fp64=runner.sampler.use_fp64_gumbel,
    )


def _sample_block_targets(
    runner: LoopModelRunner,
    batch: InputBatch,
    hidden: torch.Tensor,
    offsets: torch.Tensor,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert runner.sampler is not None and runner._block_draft_logits is not None
    sampling = runner.sampler.sampling_states
    slots, local = expand_idx_mapping(batch.idx_mapping, batch.num_tokens, offsets, width)
    logits = _filter_block_logits(
        sampling, _block_logits(runner, hidden).float(), slots, batch.idx_mapping_np
    )
    # A draft proposed by target row i appears at input row i+1 of its span.
    draft_inputs = runner._block_draft_token_ids[slots, (local - 1).clamp_min(0)]
    return rejection_sample(
        logits,
        runner._block_draft_logits,
        draft_inputs,
        offsets,
        batch.positions[: batch.num_tokens],
        batch.idx_mapping,
        slots,
        local,
        sampling.temperature.gpu,
        sampling.seeds.gpu,
        width - 1,
        use_fp64=runner.sampler.use_fp64_gumbel,
    )


@torch.inference_mode()
def profile_block_verification(runner: LoopModelRunner, hidden_states: torch.Tensor) -> None:
    if runner._block_draft_logits is None or runner.sampler is None:
        return
    scheduled = getattr(runner.vllm_config.scheduler_config, "max_num_scheduled_tokens", None)
    token_limit = min(runner.max_num_tokens, scheduled or runner.max_num_tokens)
    width = min(runner._block_draft_token_ids.shape[1] + 1, token_limit)
    num_reqs = min(runner.max_num_reqs, token_limit // width) if width > 1 else 0
    if num_reqs == 0:
        return
    rows = num_reqs * width
    warmup_params = SamplingParams.for_sampler_warmup()
    for req_idx in range(num_reqs):
        runner.sampler.add_request(req_idx, warmup_params)
    runner.sampler.apply_staged_writes()
    batch = InputBatch.make_dummy(num_reqs, rows, runner.input_buffers)
    offsets = batch.query_start_loc[: num_reqs + 1]
    runner._block_draft_token_ids[:num_reqs, : width - 1].zero_()
    cache_anchor = runner._block_draft_logits.values[:num_reqs, : width - 1, 0]
    cache_anchor.zero_()
    try:
        _sample_block_targets(runner, batch, hidden_states[:1].expand(rows, -1), offsets, width)
    finally:
        cache_anchor.fill_(float("-inf"))


def _verify_greedy_block(
    runner: LoopModelRunner,
    batch: InputBatch,
    hidden: torch.Tensor,
    offsets: torch.Tensor,
    width: int,
    lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    target = _greedy_block_tokens(runner, hidden)
    columns = torch.arange(width, device=target.device)
    rows = offsets[:-1, None] + columns
    target = target[rows.clamp_max(batch.num_tokens - 1)]
    drafts = runner._block_draft_token_ids[:, : width - 1].index_select(0, batch.idx_mapping)
    # Keep the target prefix through the first mismatch, or the bonus row.
    matches = (target[:, :-1] == drafts) & (columns[:-1] < lengths[:, None] - 1)
    sampled = matches.cumprod(dim=1, dtype=torch.int32).sum(dim=1, dtype=torch.int32) + 1
    return target, sampled


@torch.inference_mode()
def verify_speculative_block(runner: LoopModelRunner) -> AsyncOutput:
    execution, runner.execute_model_state = runner.execute_model_state, None
    assert execution is not None and execution.hidden_states is not None
    batch = execution.input_batch
    hidden = execution.hidden_states[: batch.num_tokens]
    width = int(batch.num_scheduled_tokens.max())
    offsets = batch.query_start_loc[: batch.num_reqs + 1]
    lengths = offsets.diff()
    target, sampled = (
        _sample_block_targets(runner, batch, hidden, offsets, width)
        if _has_stochastic_rows(runner, batch)
        else _verify_greedy_block(runner, batch, hidden, offsets, width, lengths)
    )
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
        rows = [i for i, span in enumerate(step.ordered_spans) if span.draft_coda]
        row_ids = torch.as_tensor(rows, device=num_sampled.device)
        step.uncommitted_row_ids = row_ids
        num_sampled = num_sampled.clone()
        num_sampled.index_fill_(0, row_ids, 0)
    return num_sampled
