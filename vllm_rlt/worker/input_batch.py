"""Prepare MRv2 inputs, loop row layouts and reusable execution frames."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_runner import BatchReqState, GPUModelRunner

from vllm_rlt.core.loop_types import LoopOp, LoopSpan, is_draft_span
from vllm_rlt.worker.core_replay import (
    CoreReplayController,
    invalidates_prepared_batch,
    requires_input_preparation,
)
from vllm_rlt.worker.kv_transfer import TransferOnlyKVConnector
from vllm_rlt.worker.loop_execution import (
    InputRowKey,
    LoopExecution,
    PreparedBatch,
    loop_execution,
)
from vllm_rlt.worker.parallel_graph import check_graph_fallback, log_tp_graph_fallback_once

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBuffers
    from vllm.v1.worker.gpu.states import RequestState

    from vllm_rlt.config import AscendPrefillBucket
    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.worker.core_replay import ForwardArgs
    from vllm_rlt.worker.model_runner import LoopModelRunner


@triton.jit
def _prepare_rows(
    Idx,
    Offsets,
    Computed,
    Prefill,
    TokenIds,
    LastSampled,
    DraftTokens,
    DraftColumns,
    NextPrefill,
    InputIds,
    Positions,
    SeqLens,
    QueryOffsets,
    LogitRows,
    Padding,
    BlockTablePtrs,
    BlockTableStrides,
    BlockSizes,
    SlotEnabled,
    SlotMappings,
    actual: tl.int32,
    padded: tl.int32,
    requests: tl.int32,
    max_requests: tl.constexpr,
    history_stride: tl.constexpr,
    next_stride: tl.constexpr,
    next_count: tl.constexpr,
    next_block: tl.constexpr,
    request_block: tl.constexpr,
    tile: tl.constexpr,
    group_count: tl.constexpr,
    group_tile: tl.constexpr,
    slot_stride: tl.constexpr,
    slot_capacity: tl.constexpr,
    pad_slot: tl.constexpr,
    span_positions: tl.constexpr,
    draft_stride: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    local = chunk * tile + tl.arange(0, tile)
    if row == requests:
        if group_count and chunk == 0:
            groups = tl.arange(0, group_tile)
            for begin in tl.range(actual, slot_capacity, tile):
                column = begin + tl.arange(0, tile)
                tl.store(
                    SlotMappings + groups[:, None] * slot_stride + column[None, :],
                    pad_slot,
                    (groups[:, None] < group_count) & (column[None, :] < slot_capacity),
                )
        trailing = actual + local
        tl.store(InputIds + trailing, 0, trailing < padded)
        tl.store(Positions + trailing, 0, trailing < padded)
        tl.store(Padding + trailing, True, trailing < padded)
        if chunk == 0:
            slots = requests + tl.arange(0, request_block)
            tl.store(SeqLens + slots, 0, slots < max_requests)
            tl.store(QueryOffsets + slots, actual, slots <= max_requests)
        return

    start = tl.load(Offsets + row).to(tl.int32)
    end = tl.load(Offsets + row + 1).to(tl.int32)
    if start + chunk * tile >= end:
        return
    slot = tl.load(Idx + row).to(tl.int32)
    position = tl.load(Computed + (row if span_positions else slot)).to(tl.int32)
    prompt_end = tl.load(Prefill + slot)
    if chunk == 0:
        tl.store(SeqLens + row, position + end - start)
        tl.store(QueryOffsets + row, start)
        tl.store(LogitRows + row, end - 1)
        if group_count:
            groups = tl.arange(0, group_tile)
            valid_group = groups < group_count
            table = tl.load(BlockTablePtrs + groups, valid_group, other=0).to(
                tl.pointer_type(tl.int32)
            )
            stride = tl.load(BlockTableStrides + groups, valid_group, other=0)
            size = tl.load(BlockSizes + groups, valid_group, other=1)
            enabled = tl.load(SlotEnabled + groups, valid_group, other=False)
            block = tl.load(
                table + slot * stride + position // size, valid_group & enabled, other=0
            )
            current_slot = tl.where(enabled, block.to(tl.int64) * size + position % size, pad_slot)
            tl.store(SlotMappings + groups * slot_stride + start, current_slot, valid_group)

    qpos = position + local
    valid = start + local < end
    if position < prompt_end:
        history = TokenIds + slot.to(tl.int64) * history_stride
        tokens = tl.load(history + qpos, valid, other=0)
        if not span_positions and chunk == 0:
            next_rows = tl.arange(0, next_block)
            next_pos = position + end - start + next_rows
            next_token = tl.load(
                history + next_pos, (next_rows < next_count) & (next_pos < prompt_end), other=0
            )
            tl.store(
                NextPrefill + next_rows * next_stride + slot, next_token, next_rows < next_count
            )
    else:
        token = tl.load(LastSampled + slot).to(tl.int32)
        if draft_stride:
            column = tl.load(DraftColumns + row)
            draft = tl.load(
                DraftTokens + slot.to(tl.int64) * draft_stride + column, column >= 0, other=0
            )
            token = tl.where(column >= 0, draft.to(tl.int32), token)
        tokens = tl.full((tile,), 0, tl.int32) + token
    tl.store(InputIds + start + local, tokens, valid)
    tl.store(Positions + start + local, qpos.to(tl.int64), valid)
    tl.store(Padding + start + local, False, valid)


class SingleLogitInputBuilder:
    def __init__(
        self, input_buffers: InputBuffers, req_states: RequestState, block_tables: BlockTables
    ) -> None:
        self.buffers = input_buffers
        self.requests = req_states
        self.block_tables = block_tables
        size, device = input_buffers.max_num_reqs, input_buffers.device
        self.logit_rows = torch.empty(size, device=device, dtype=torch.int64)
        self.logit_counts = torch.arange(size + 1, device=device, dtype=torch.int32)
        self.local_pos = torch.zeros(size, device=device, dtype=torch.int32)
        self.cpu_counts = np.arange(size + 1, dtype=np.int32)
        self._decode_packs: dict[
            int, tuple[tuple[int, int, np.dtype, bytes], np.ndarray, torch.Tensor]
        ] = {}

    def prepare(
        self,
        output: SchedulerOutput,
        state: BatchReqState,
        descriptor: BatchExecutionDescriptor,
        *,
        prepare_decode_slots: bool = False,
        positions: np.ndarray | None = None,
        draft_inputs: tuple[torch.Tensor, list[int]] | None = None,
        decode_depth: int = 0,
    ) -> InputBatch:
        num_reqs = len(state.req_ids)
        num_tokens = state.num_tokens
        padded = max(num_tokens, descriptor.num_tokens)
        num_reqs_padded = descriptor.num_reqs or num_reqs
        mapping = state.idx_mapping_np
        counts = state.num_scheduled_tokens
        buf = self.buffers
        req = self.requests

        decode_key = None
        if (
            positions is None
            and draft_inputs is None
            and not state.has_prefill
            and num_reqs > 0
            and num_tokens % num_reqs == 0
        ):
            width = num_tokens // num_reqs
            if width == 1 or (int(counts.min()) == width and int(counts.max()) == width):
                # Uniform query widths fix the offsets, and the kernel reads
                # current computed positions by slot.
                decode_key = (num_reqs, width, mapping.dtype, mapping.tobytes())
        cached = self._decode_packs.get(decode_depth)
        if decode_key is not None and cached is not None and decode_key == cached[0]:
            _, cpu_offsets, staged = cached
        else:
            # Successive exits can alternate different row layouts. Keep one
            # immutable pack per depth and replace it when that layout changes.
            cpu_offsets = np.empty(buf.max_num_reqs + 1, dtype=np.int32)
            cpu_offsets[0] = 0
            np.cumsum(counts, out=cpu_offsets[1 : num_reqs + 1])
            cpu_offsets[num_reqs + 1 :] = num_tokens
            pack = np.empty(
                (
                    2 + int(positions is not None) + int(draft_inputs is not None),
                    buf.max_num_reqs + 1,
                ),
                dtype=np.int64,
            )
            pack[0, :num_reqs] = mapping
            pack[0, num_reqs:] = 0
            pack[1] = cpu_offsets
            if positions is not None:
                pack[2, :num_reqs] = positions
            if draft_inputs is not None:
                pack[-1, :num_reqs] = draft_inputs[1]
            staged = async_tensor_h2d(pack, device=buf.device)
            if decode_key is None:
                self._decode_packs.pop(decode_depth, None)
            else:
                self._decode_packs[decode_depth] = (decode_key, cpu_offsets, staged)
        indices, offsets = staged[0], staged[1]
        token_tile = 256
        max_length = max(int(counts.max()), padded - num_tokens)
        tables = self.block_tables
        table_args = (
            (
                tables.block_table_ptrs,
                tables.block_table_strides,
                tables.block_sizes_tensor,
                tables.slot_mapping_enabled,
                tables.slot_mappings,
            )
            if prepare_decode_slots
            else (buf.positions,) * 5
        )
        groups = tables.num_kv_cache_groups if prepare_decode_slots else 0
        _prepare_rows[(num_reqs + 1, triton.cdiv(max_length, token_tile))](
            indices,
            offsets,
            req.num_computed_tokens.gpu if positions is None else staged[2],
            req.prefill_len.gpu,
            req.all_token_ids.gpu,
            req.last_sampled_tokens,
            req.last_sampled_tokens if draft_inputs is None else draft_inputs[0],
            indices if draft_inputs is None else staged[-1],
            req.next_prefill_tokens,
            buf.input_ids,
            buf.positions,
            buf.seq_lens,
            buf.query_start_loc,
            self.logit_rows,
            buf.is_padding,
            *table_args,
            num_tokens,
            padded,
            num_reqs,
            buf.max_num_reqs,
            req.all_token_ids.gpu.stride(0),
            req.next_prefill_tokens.stride(0),
            req.next_prefill_tokens.shape[0],
            triton.next_power_of_2(req.next_prefill_tokens.shape[0]),
            triton.next_power_of_2(buf.max_num_reqs + 1),
            token_tile,
            groups,
            triton.next_power_of_2(max(groups, 1)),
            tables.slot_mappings.stride(0) if groups else 0,
            tables.slot_mappings.shape[1] if groups else 0,
            PAD_SLOT_ID,
            positions is not None,
            0 if draft_inputs is None else draft_inputs[0].stride(0),
        )

        computed = req.num_computed_tokens_np[mapping] if positions is None else positions
        seq_lens_cpu = np.zeros(num_reqs_padded, dtype=np.int32)
        np.add(computed, counts, out=seq_lens_cpu[:num_reqs])
        indices = indices[:num_reqs]
        return InputBatch(
            req_ids=state.req_ids,
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs_padded,
            idx_mapping=indices,
            idx_mapping_np=mapping,
            expanded_idx_mapping=indices,
            expanded_local_pos=self.local_pos[:num_reqs],
            num_scheduled_tokens=counts,
            num_tokens=num_tokens,
            num_tokens_after_padding=padded,
            num_draft_tokens=0,
            num_draft_tokens_per_req=None,
            query_start_loc=buf.query_start_loc[: num_reqs_padded + 1],
            query_start_loc_np=cpu_offsets[: num_reqs_padded + 1],
            seq_lens=buf.seq_lens[:num_reqs_padded],
            seq_lens_cpu_upper_bound=torch.from_numpy(seq_lens_cpu),
            dcp_local_seq_lens=None,
            num_computed_tokens_np=computed,
            prefill_len_np=state.prefill_len_np,
            num_computed_prefill_tokens_np=state.num_computed_prefill_tokens_np,
            is_prefilling_np=state.is_prefilling_np,
            has_prefill=state.has_prefill,
            decode_graph_eligible=state.decode_graph_eligible,
            input_ids=buf.input_ids[:padded],
            positions=buf.positions[:padded],
            is_padding=buf.is_padding[:padded],
            logits_indices=self.logit_rows[:num_reqs],
            cu_num_logits=self.logit_counts[: num_reqs + 1],
            cu_num_logits_np=self.cpu_counts[: num_reqs + 1],
            has_structured_output_reqs=output.has_structured_output_requests,
            prompt_lens=None,
            prefill_runs_as_decode_np=state.prefill_runs_as_decode_np,
            max_seq_len_np=state.max_seq_len_np,
        )


def _gather_base_batch_req_state(
    runner: LoopModelRunner, scheduler_output: SchedulerOutput, dummy_run: bool
) -> tuple[BatchReqState | None, int | None]:
    if hasattr(runner, "_base_gather_batch_req_state"):
        return runner._base_gather_batch_req_state(scheduler_output, dummy_run)
    return GPUModelRunner.gather_batch_req_state(runner, scheduler_output, dummy_run)


def _prepare_base_inputs(
    runner: LoopModelRunner,
    scheduler_output: SchedulerOutput,
    batch_req_state: BatchReqState,
    batch_desc: BatchExecutionDescriptor,
    num_active_loras: int,
) -> InputBatch:
    if hasattr(runner, "_base_prepare_inputs"):
        return runner._base_prepare_inputs(
            scheduler_output, batch_req_state, batch_desc, num_active_loras
        )
    return GPUModelRunner.prepare_inputs(
        runner, scheduler_output, batch_req_state, batch_desc, num_active_loras
    )


def _prepare_base_attn(
    runner: LoopModelRunner, input_batch: InputBatch
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    if hasattr(runner, "_base_prepare_attn"):
        return runner._base_prepare_attn(input_batch)
    return GPUModelRunner.prepare_attn(runner, input_batch)


def _direct_group_ineligibility_reason(step: LoopExecution) -> str | None:
    """Return why `step` cannot use a direct shared graph, or None if eligible."""
    # Async prefill can submit the next chunk before the previous receipt.
    # update_requests() has installed its start position. The graph needs
    # one contiguous query per request, regardless of the cursor source.
    if step.explicit_positions and (
        not any(s.prefill for s in step.spans)
        or len({s.request_id for s in step.spans}) != len(step.spans)
    ):
        return "explicit_positions_layout"
    if step.compact_core or step.packed_core or step.merged_core:
        return "packed_or_merged_core"
    if any(is_draft_span(s) or s.check_exit for s in step.spans):
        return "speculation_or_early_exit"
    if step.op is LoopOp.CORE and any(
        s.depth != step.spans[0].depth or s.last_core != step.spans[0].last_core for s in step.spans
    ):
        return "mixed_core_depth"
    return None


def _matches_prefill_rows(
    bucket: AscendPrefillBucket, rows: tuple[InputRowKey, ...] | None
) -> bool:
    """Check the decode prefix and the longest row that owns any padding."""
    if not rows or len(rows) > bucket.requests:
        return False
    tail = rows[-1][3]
    padding = bucket.tokens
    for i, (_, _, start, count, prefill) in enumerate(rows):
        if i < bucket.decodes:
            if prefill or start <= 0 or count != 1:
                return False
        elif not prefill or start != 0 or not 2 <= count <= tail:
            return False
        padding -= count
    if len(rows) < bucket.requests:
        return bucket.accepts_prompt_rows(len(rows), bucket.tokens - padding, tail)
    return 0 <= padding and tail + padding <= bucket.max_query_len


class LoopInputBuilder:
    """Own loop input views until MRv2 reuses their backing buffers."""

    def __init__(self, *, self_speculation: bool = False) -> None:
        self.self_speculation = self_speculation
        self.tp_graph_padding = False
        self.dp_graph_padding = False
        self._tp_graph_fallback_causes: set[str] = set()
        self._core_replay: CoreReplayController | None = None
        self.prepared_batch: PreparedBatch | None = None
        self.single_logit_builder: SingleLogitInputBuilder | None = None

    def _get_single_logit_builder(self, runner: LoopModelRunner) -> SingleLogitInputBuilder:
        if self.single_logit_builder is None:
            self.single_logit_builder = SingleLogitInputBuilder(
                runner.input_buffers, runner.req_states, runner.block_tables
            )
        return self.single_logit_builder

    def gather_batch_req_state(
        self, runner: LoopModelRunner, scheduler_output: SchedulerOutput, dummy_run: bool
    ) -> tuple[BatchReqState | None, int | None]:
        step = loop_execution.get()
        if dummy_run or step is None or not step.compact_core or not step.explicit_positions:
            return _gather_base_batch_req_state(runner, scheduler_output, dummy_run)

        step.packed_core = runner._can_pack_core()
        if step.packed_core and len(step.spans) == len(scheduler_output.num_scheduled_tokens):
            # update_requests has already published each request's query start.
            step.core_row_positions = None
            batch, _ = _gather_base_batch_req_state(runner, scheduler_output, dummy_run)
            assert batch is not None
            by_id = {span.request_id: span for span in step.spans}
            step.ordered_spans = tuple(by_id[req_id] for req_id in batch.req_ids)
            # The native FULL graph has no per-row Loop routing.
            return batch._replace(decode_graph_eligible=False), None

        if step.packed_core:
            # Repeated requests have distinct query starts and cannot use the
            # native one-row-per-request layout.
            step.ordered_spans = tuple(sorted(step.spans, key=lambda span: span.token_count))
        else:
            step.ordered_spans = tuple(
                sorted(
                    step.spans,
                    key=lambda span: (
                        span.depth,
                        span.last_core,
                        span.token_count != runner.decode_query_len,
                        span.token_count,
                    ),
                )
            )
        req_ids = [span.request_id for span in step.ordered_spans]
        states = runner.req_states
        mapping = np.asarray([states.req_id_to_index[req_id] for req_id in req_ids], dtype=np.intp)
        counts = np.asarray([span.token_count for span in step.ordered_spans], dtype=np.int32)
        positions = step.core_row_positions = np.asarray(
            [span.token_start for span in step.ordered_spans], dtype=np.int32
        )
        prefill_lens = states.prefill_len.np[mapping]
        prefilling = positions < prefill_lens
        return BatchReqState(
            req_ids=req_ids,
            num_scheduled_tokens=counts,
            num_tokens=scheduler_output.total_num_scheduled_tokens,
            num_draft_tokens_np=None,
            idx_mapping_np=mapping,
            prefill_len_np=prefill_lens,
            num_computed_prefill_tokens_np=np.minimum(positions, prefill_lens),
            is_prefilling_np=prefilling,
            max_seq_len_np=None,
            has_prefill=bool(prefilling.any()),
            prefill_runs_as_decode_np=prefilling & (counts == 1) & (positions > 0),
            decode_graph_eligible=False,
        ), None

    def prepare_inputs(
        self,
        runner: LoopModelRunner,
        scheduler_output: SchedulerOutput,
        batch_req_state: BatchReqState,
        batch_desc: BatchExecutionDescriptor,
        num_active_loras: int,
    ) -> InputBatch:
        step = loop_execution.get()
        explicit_positions = step is not None and step.explicit_positions
        if step is not None and step.compact_core and explicit_positions:
            return self._prepare_explicit_core(
                runner, step, scheduler_output, batch_req_state, batch_desc
            )
        if step is not None and step.compact_core:
            batch_req_state = self._order_core_variants(step, batch_req_state)
        if self.self_speculation:
            spans = step.spans if step is not None else ()
            all_block = bool(spans) and all(span.block_start is not None for span in spans)
            # Block batches have one query width and a separate draft CODA group.
            block_draft_coda = all_block and spans[0].draft_coda
            piggyback_entry = (
                bool(spans)
                and runner._piggyback_draft_coda
                and step is not None
                and step.op in (LoopOp.PRELUDE, LoopOp.CORE)
                and all(
                    not span.prefill and span.token_count == 1 and span.depth == 0 for span in spans
                )
            )
            piggyback_coda = step is not None and step.mixed_block_coda
            verify_block = (
                all_block
                and step is not None
                and step.op in (LoopOp.CORE, LoopOp.CODA)
                and all(span.verifies_block and not span.prefill for span in spans)
            )
            keep_model_state = (
                not explicit_positions or (all_block and not block_draft_coda) or piggyback_entry
            )
        else:
            spans = ()
            all_block = block_draft_coda = piggyback_entry = piggyback_coda = verify_block = False
            keep_model_state = not explicit_positions
        batch_desc, row_keys, ordered_spans = self._prepare_input_layout(
            runner, step, batch_req_state, batch_desc, num_active_loras
        )
        # Single-candidate drafts can use graph padding but cannot borrow a target frame.
        if (
            self.self_speculation
            and not all_block
            and not piggyback_entry
            and not piggyback_coda
            and any(
                span.propose_draft or span.draft_coda or span.block_start is not None
                for span in spans
            )
        ):
            row_keys = None
        reuse_draft_coda = block_draft_coda or piggyback_coda
        prepared = self.prepared_batch
        if (
            step is not None
            and row_keys is not None
            and prepared is not None
            and prepared.descriptor == batch_desc
            and (reuse_draft_coda or prepared.keep_model_state == keep_model_state)
            and (not (all_block or piggyback_entry) or step.op is not LoopOp.PRELUDE)
            and (
                prepared.row_keys == row_keys
                or (
                    piggyback_coda
                    and len(prepared.row_keys) == len(row_keys)
                    and set(prepared.row_keys) == set(row_keys)
                )
            )
        ):
            if reuse_draft_coda:
                # Publish the target continuation before reading the shallow state.
                prepared.unpack_state()
            if prepared.row_keys == row_keys:
                assert ordered_spans is not None
                step.ordered_spans = ordered_spans
            else:
                order = {req_id: index for index, req_id in enumerate(prepared.input_batch.req_ids)}
                step.ordered_spans = tuple(
                    sorted(step.spans, key=lambda span: order[span.request_id])
                )
            step.prepared_batch = prepared
            return prepared.input_batch

        is_single_token_block = (all_block and spans[0].token_count == 1) or (
            piggyback_entry and any(span.block_start is not None for span in spans)
        )
        should_cache_batch = row_keys is not None and not block_draft_coda
        self.clear_prepared_batch()
        prepare_decode_slots = False
        built_draft_inputs = None
        if (
            row_keys is not None
            and (not explicit_positions or is_single_token_block or verify_block)
            and getattr(runner, "_early_uva_release", False)
            and runner.parallel_config.world_size == 1
            and runner.fast_prefill is None
            and runner.model_config.rswa_window is None
            and runner.model_state.num_new_sampled_tokens_per_step == 1
            and (verify_block or self._can_build_single_logit_inputs(row_keys, batch_req_state))
        ):
            assert step is not None
            prepare_decode_slots = (
                should_cache_batch
                and step.is_uniform_decode is True
                and not verify_block
                and not batch_req_state.has_prefill
                and runner.pcp_manager is None
                and runner.block_tables.cp_size == 1
                and runner.block_tables.num_kv_cache_groups > 0
            )
            if is_single_token_block and self._reads_block_input_ids(runner, step):
                drafted = {
                    span.request_id: span.token_start - span.block_start - 1
                    for span in step.spans
                    if span.block_start is not None
                }
                columns = [drafted.get(req, -1) for req in batch_req_state.req_ids]
                if any(column >= 0 for column in columns):
                    built_draft_inputs = (runner._block_draft_token_ids, columns)
            batch = self._get_single_logit_builder(runner).prepare(
                scheduler_output,
                batch_req_state,
                batch_desc,
                prepare_decode_slots=prepare_decode_slots,
                draft_inputs=built_draft_inputs,
                decode_depth=(
                    -1
                    if step.packed_core
                    else (
                        step.spans[0].depth
                        if getattr(runner.model, "rlt_core_fast_path", False)
                        else 0
                    )
                ),
            )
        else:
            # Ascend FULL would append another dummy request for a padded
            # prefill. Keep the live query boundaries for slots and sampling.
            # Only the SFA metadata builder sees a bucket-sized causal query.
            native_desc = batch_desc
            if step is not None and step.prefill_bucket is not None:
                native_desc = replace(batch_desc, cg_mode=CUDAGraphMode.NONE)
            batch = _prepare_base_inputs(
                runner, scheduler_output, batch_req_state, native_desc, num_active_loras
            )
            if step is not None and step.num_tokens_after_padding is not None:
                batch.input_ids[batch.num_tokens :].zero_()
                batch.positions[batch.num_tokens :].zero_()
        self.prepared_batch = (
            PreparedBatch(
                row_keys,  # type: ignore[arg-type]
                batch_desc,
                batch,
                decode_slots_prepared=prepare_decode_slots,
                # Overlapping chunks keep activations by request and token position while
                # borrowing inputs only for an identical physical batch.
                keep_model_state=keep_model_state,
            )
            if should_cache_batch and row_keys is not None
            else None
        )
        if step is not None:
            step.prepared_batch = self.prepared_batch
            self._order_spans_and_apply_drafts(
                runner, step, batch, built_draft_inputs, ordered_spans
            )
        return batch

    def _prepare_explicit_core(
        self,
        runner: LoopModelRunner,
        step: LoopExecution,
        scheduler_output: SchedulerOutput,
        batch_req_state: BatchReqState,
        batch_desc: BatchExecutionDescriptor,
    ) -> InputBatch:
        self.clear_prepared_batch()
        real_tokens = batch_req_state.num_tokens
        graphs = runner._loop_cudagraph_manager
        width = (
            graphs.padded_compact_size(real_tokens, step.packed_core)
            if graphs is not None
            else None
        )
        mode = CUDAGraphMode.NONE if width is None else CUDAGraphMode.PIECEWISE
        if width is not None:
            step.num_tokens_after_padding = width
            step.cudagraph_mode_override = mode
        # The upstream descriptor counts unique request IDs. A packed
        # batch owns one query row per span, including repeated IDs.
        batch_desc = replace(
            batch_desc,
            cg_mode=mode,
            num_reqs=None,
            num_tokens=real_tokens if width is None else width,
            uniform_token_count=None,
            max_query_len=None,
        )
        inputs = self._get_single_logit_builder(runner).prepare(
            scheduler_output, batch_req_state, batch_desc, positions=step.core_row_positions
        )
        if step.packed_core and step.decode_slot_capacity:
            rows = tuple(
                (span.request_id, int(slot), span.token_start, 1, False)
                for span, slot in zip(
                    step.ordered_spans, batch_req_state.idx_mapping_np, strict=True
                )
            )
            step.prepared_batch = PreparedBatch(rows, batch_desc, inputs, keep_model_state=False)
        return inputs

    @staticmethod
    def _order_core_variants(step: LoopExecution, batch_req_state: BatchReqState) -> BatchReqState:
        # Preserve MRv2's decode/prefill ordering within each variant. Its
        # native slot and block tables then have contiguous sub-batch views.
        variants = {span.request_id: (span.depth, span.last_core) for span in step.spans}
        order = sorted(
            range(len(batch_req_state.req_ids)),
            key=lambda index: variants[batch_req_state.req_ids[index]],
        )
        return batch_req_state._replace(
            req_ids=[batch_req_state.req_ids[index] for index in order],
            num_scheduled_tokens=batch_req_state.num_scheduled_tokens[order],
            idx_mapping_np=batch_req_state.idx_mapping_np[order],
            prefill_len_np=batch_req_state.prefill_len_np[order],
            num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np[order],
            is_prefilling_np=batch_req_state.is_prefilling_np[order],
            prefill_runs_as_decode_np=(
                None
                if batch_req_state.prefill_runs_as_decode_np is None
                else batch_req_state.prefill_runs_as_decode_np[order]
            ),
        )

    @staticmethod
    def packed_decode_sample_rows(batch: InputBatch, sample_rows: Sequence[int]) -> InputBatch:
        """Select exiting single-token rows without reordering the packed decode batch."""
        count = len(sample_rows)
        if count == batch.num_reqs:
            return batch
        start = sample_rows[0]
        row_idx_np: slice | np.ndarray
        row_idx_cpu: slice | torch.Tensor
        row_idx_gpu: slice | torch.Tensor
        if sample_rows[-1] - start + 1 == count:
            row_idx_np = row_idx_cpu = row_idx_gpu = slice(start, start + count)
            logits_indices = batch.logits_indices[row_idx_gpu]
        else:
            row_idx_np = np.asarray(sample_rows, dtype=np.intp)
            row_idx_cpu = torch.from_numpy(row_idx_np)
            row_idx_gpu = async_tensor_h2d(
                row_idx_np, device=batch.idx_mapping.device, dtype=torch.long
            )
            logits_indices = row_idx_gpu
        idx_mapping = batch.idx_mapping[row_idx_gpu]
        return replace(
            batch,
            req_ids=[batch.req_ids[i] for i in sample_rows],
            num_reqs=count,
            num_reqs_after_padding=count,
            idx_mapping=idx_mapping,
            idx_mapping_np=batch.idx_mapping_np[row_idx_np],
            expanded_idx_mapping=idx_mapping,
            expanded_local_pos=batch.expanded_local_pos[:count],
            num_scheduled_tokens=batch.num_scheduled_tokens[row_idx_np],
            num_tokens=count,
            num_tokens_after_padding=count,
            query_start_loc=batch.query_start_loc[: count + 1],
            query_start_loc_np=batch.query_start_loc_np[: count + 1],
            seq_lens=batch.seq_lens[row_idx_gpu],
            seq_lens_cpu_upper_bound=batch.seq_lens_cpu_upper_bound[row_idx_cpu],
            num_computed_tokens_np=batch.num_computed_tokens_np[row_idx_np],
            prefill_len_np=batch.prefill_len_np[row_idx_np],
            num_computed_prefill_tokens_np=batch.num_computed_prefill_tokens_np[row_idx_np],
            is_prefilling_np=batch.is_prefilling_np[row_idx_np],
            prefill_runs_as_decode_np=(
                None
                if batch.prefill_runs_as_decode_np is None
                else batch.prefill_runs_as_decode_np[row_idx_np]
            ),
            max_seq_len_np=(
                None if batch.max_seq_len_np is None else batch.max_seq_len_np[row_idx_np]
            ),
            # Keep full input_ids/positions because Sampler indexes them by logits_indices.
            logits_indices=logits_indices,
            cu_num_logits=batch.cu_num_logits[: count + 1],
            cu_num_logits_np=batch.cu_num_logits_np[: count + 1],
        )

    def _prepare_input_layout(
        self,
        runner: LoopModelRunner,
        step: LoopExecution | None,
        state: BatchReqState,
        desc: BatchExecutionDescriptor,
        num_active_loras: int,
    ) -> tuple[
        BatchExecutionDescriptor, tuple[InputRowKey, ...] | None, tuple[LoopSpan, ...] | None
    ]:
        # TP and NIXL commit to one shared width before validating local
        # rows. Ordinary TP1 can use the resolved rows to size draft batches.
        graph_step = (
            step
            if step is not None
            and step.cudagraph_mode_override is not CUDAGraphMode.NONE
            and runner._loop_cudagraph_manager is not None
            else None
        )
        if graph_step is not None:
            transfer = isinstance(getattr(runner, "kv_connector", None), TransferOnlyKVConnector)
            shared = transfer or runner.parallel_config.tensor_parallel_size > 1
            if shared:
                desc = self._pad_graph_inputs(runner, graph_step, state, desc, transfer=transfer)
        rows, ordered = self._resolve_input_rows(
            runner, step, state, num_active_loras, allow_drafts=True
        )
        if graph_step is not None:
            if shared:
                self._check_graph_rows(runner, graph_step, state, rows, transfer=transfer)
            elif rows is not None or self.dp_graph_padding:
                # Under DP graph padding, always inherit upstream's synced DP descriptor
                # even if local row resolution fails so a rank never diverges locally.
                desc = self._pad_graph_inputs(runner, graph_step, state, desc, rows)
        return desc, rows, ordered

    @staticmethod
    def _check_graph_rows(
        runner: LoopModelRunner,
        step: LoopExecution,
        state: BatchReqState,
        rows: tuple[InputRowKey, ...] | None,
        *,
        transfer: bool,
    ) -> None:
        if step.cudagraph_mode_override not in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE):
            return
        if step.is_uniform_decode:
            tokens = len(step.spans)
            compatible = state.decode_graph_eligible if transfer else not state.has_prefill
        else:
            tokens = sum(span.token_count for span in step.spans)
            if step.prefill_bucket is not None:
                compatible = state.has_prefill and _matches_prefill_rows(step.prefill_bucket, rows)
            else:
                compatible = not transfer or (
                    rows is not None and all(prefill for _, _, _, _, prefill in rows)
                )
        if (
            rows is None
            or len(rows) != len(step.spans)
            or state.num_tokens != tokens
            or not compatible
        ):
            check_graph_fallback(runner.vllm_config, step, "incompatible local rows")

    def _supports_graph_dispatch(self, runner: LoopModelRunner) -> bool:
        # Native dispatch owns DP counts. TP ranks need a coordinated inventory
        # even when a local FULL graph happens to fit without padding.
        return runner.dp_size == 1 and (
            runner.parallel_config.tensor_parallel_size == 1 or self.tp_graph_padding
        )

    def _pad_graph_inputs(
        self,
        runner: LoopModelRunner,
        step: LoopExecution,
        batch_req_state: BatchReqState,
        batch_desc: BatchExecutionDescriptor,
        rows: tuple[InputRowKey, ...] | None = None,
        *,
        transfer: bool = False,
    ) -> BatchExecutionDescriptor:
        graphs = runner._loop_cudagraph_manager
        assert graphs is not None
        dp_size = runner.dp_size
        tp = runner.parallel_config.tensor_parallel_size > 1
        shared = transfer or tp
        if dp_size > 1 and not shared:
            # Native dispatch has already synchronized DP counts and mode across ranks.
            if self.dp_graph_padding:
                step.apply_dp_graph_mode(batch_desc.cg_mode, batch_desc.num_tokens)
            return batch_desc

        def fallback_shared(cause: str, message: str, *args: object) -> BatchExecutionDescriptor:
            if shared:
                step.cudagraph_mode_override = CUDAGraphMode.NONE
                if tp and "startup_disabled" not in self._tp_graph_fallback_causes:
                    log_tp_graph_fallback_once(
                        self._tp_graph_fallback_causes, cause, message, *args
                    )
            if transfer:
                step.cudagraph_manager = None
            return batch_desc

        if dp_size > 1:
            return fallback_shared(
                "dp_gt_1",
                "RLT TP graph dispatch falling back to eager before dispatch: "
                "DP > 1 is not supported for shared TP graph padding.",
            )
        if tp and not self.tp_graph_padding:
            return fallback_shared(
                "tp_padding_disabled",
                "RLT TP graph dispatch falling back to eager before dispatch: "
                "shared TP graph padding is disabled.",
            )
        if shared:
            non_direct_reason = _direct_group_ineligibility_reason(step)
            if non_direct_reason is not None:
                return fallback_shared(
                    f"non_direct_group:{non_direct_reason}",
                    "RLT TP graph dispatch falling back to eager before dispatch: "
                    "group is not eligible for shared TP graphs (%s).",
                    non_direct_reason,
                )
        elif rows is None:
            return batch_desc

        # The D scheduler has checked the final imported prompt position. It
        # remains a prefill row, even when MRv2 can run it as one decode token.
        extension = transfer and graphs.mode is CUDAGraphMode.FULL_DECODE_ONLY
        uniform_decode = all(
            s.token_count == 1 and (extension or not s.prefill) for s in step.spans
        )
        if shared:
            real_tokens = (
                len(step.spans) if uniform_decode else sum(s.token_count for s in step.spans)
            )
        else:
            real_tokens = batch_req_state.num_tokens
        verify_requests = None
        width = step.spans[0].token_count
        if (
            not shared
            and rows is not None
            and width > 1
            and all(span.verifies_block and span.token_count == width for span in step.spans)
        ):
            verify_requests = graphs.get_padded_num_reqs(len(rows), width)
            uniform_decode = verify_requests is not None
        step.is_uniform_decode = uniform_decode
        mode = graphs.mode.decode_mode() if uniform_decode else graphs.mode.mixed_mode()
        # Prefill inventory is independent of same-width decode captures.
        if (
            not uniform_decode
            and not transfer
            and (select := getattr(graphs, "select_prefill_bucket", None)) is not None
            and (shared or _direct_group_ineligibility_reason(step) is None)
            and (bucket := select(step.spans)) is not None
            and (shared or _matches_prefill_rows(bucket, rows))
        ):
            step.prefill_bucket = bucket
            step.cudagraph_mode_override = CUDAGraphMode.FULL
            if bucket.tokens > real_tokens:
                step.num_tokens_after_padding = bucket.tokens
            return replace(
                batch_desc,
                cg_mode=CUDAGraphMode.FULL,
                num_reqs=bucket.requests,
                num_tokens=bucket.tokens,
                uniform_token_count=bucket.tokens if bucket.requests == 1 else None,
                max_query_len=bucket.max_query_len,
            )
        # A staged backend may own a narrower PIECEWISE route independently
        # of the engine mode. The complete FULL layout above gets first choice.
        if (
            mode is CUDAGraphMode.NONE
            and not uniform_decode
            and not transfer
            and (piecewise := getattr(graphs, "select_piecewise_prefill", None)) is not None
            and (shared or _direct_group_ineligibility_reason(step) is None)
            and (capacity := piecewise(step.spans)) is not None
        ):
            mode = CUDAGraphMode.PIECEWISE
            tokens = capacity
            step.cudagraph_mode_override = mode
        elif verify_requests is not None:
            tokens = verify_requests * width
        elif mode is CUDAGraphMode.FULL and uniform_decode:
            if not shared and batch_req_state.has_prefill:
                return batch_desc
            tokens = graphs.get_padded_num_reqs(real_tokens)
            # A lookup miss is still before the TP replay commitment. The
            # ordinary decode rows can use a common mixed-mode capture.
            if (
                tokens is None
                and tp
                and not transfer
                and graphs.mode is CUDAGraphMode.FULL_AND_PIECEWISE
            ):
                mode = CUDAGraphMode.PIECEWISE
                tokens = graphs.padded_piecewise_size(real_tokens)
        elif mode is CUDAGraphMode.PIECEWISE and not step.packed_core:
            # Packed Ouro decode only replays FULL graphs.
            tokens = graphs.padded_piecewise_size(real_tokens)
        else:
            tokens = None
        if tokens is None:
            if mode is CUDAGraphMode.NONE:
                kind = "decode" if uniform_decode else "mixed"
                return fallback_shared(
                    f"mode_none:{kind}",
                    "RLT TP graph dispatch falling back to eager before dispatch: "
                    "graph mode %s does not capture %s steps.",
                    graphs.mode.name,
                    kind,
                )
            return fallback_shared(
                f"no_matching_bucket:{mode.name}",
                "RLT TP graph dispatch falling back to eager before dispatch: "
                "no matching %s graph bucket (first seen for %s, %d tokens).",
                mode.name,
                step.op.value,
                real_tokens,
            )
        if mode is CUDAGraphMode.FULL:
            step.cudagraph_mode_override = mode
        if (
            shared
            or tokens > real_tokens
            or verify_requests is not None
            or (mode is CUDAGraphMode.FULL and batch_desc.cg_mode is not CUDAGraphMode.FULL)
        ):
            if tokens > real_tokens:
                step.num_tokens_after_padding = tokens
            step.cudagraph_mode_override = mode
            query_width = width if verify_requests is not None else 1
            batch_desc = replace(
                batch_desc,
                cg_mode=mode,
                num_reqs=tokens // query_width if mode is CUDAGraphMode.FULL else None,
                num_tokens=tokens,
                uniform_token_count=query_width if mode is CUDAGraphMode.FULL else None,
                max_query_len=query_width if mode is CUDAGraphMode.FULL else None,
            )
        return batch_desc

    def _order_spans_and_apply_drafts(
        self,
        runner: LoopModelRunner,
        step: LoopExecution,
        batch: InputBatch,
        built_draft_inputs: tuple[torch.Tensor, list[int]] | None,
        ordered_spans: tuple[LoopSpan, ...] | None = None,
    ) -> None:
        if ordered_spans is not None:
            step.ordered_spans = ordered_spans
        else:
            by_id = defaultdict(list)
            for span in step.spans:
                by_id[span.request_id].append(span)
            step.ordered_spans = tuple(
                span for request_id in batch.req_ids for span in by_id[request_id]
            )
        reads_block_input = self._reads_block_input_ids(runner, step)
        draft_inputs = []
        offset = 0
        for span in step.ordered_spans:
            if span.input_token is not None:
                batch.input_ids[offset] = span.input_token
            elif (
                built_draft_inputs is None
                and reads_block_input
                and span.block_start is not None
                and span.token_start > span.block_start
            ):
                draft_inputs.append(
                    (
                        offset,
                        runner.req_states.req_id_to_index[span.request_id],
                        span.token_start - span.block_start - 1,
                    )
                )
            offset += span.token_count
        if draft_inputs:
            rows, slots, drafts = async_tensor_h2d(
                draft_inputs,
                dtype=torch.long,
                device=batch.input_ids.device,
            ).unbind(1)
            tokens = runner._block_draft_token_ids[slots, drafts]
            batch.input_ids.index_copy_(0, rows, tokens.to(batch.input_ids.dtype))

    @staticmethod
    def _reads_block_input_ids(runner: LoopModelRunner, step: LoopExecution) -> bool:
        return step.op is runner._first_op and step.spans[0].depth == 0

    @staticmethod
    def _can_build_single_logit_inputs(rows: tuple[InputRowKey, ...], state: BatchReqState) -> bool:
        return all(
            start + count <= prompt_end if prefilling else count == 1
            for (_, _, start, count, prefilling), prompt_end in zip(
                rows, state.prefill_len_np, strict=True
            )
        )

    def supports_layout(
        self, runner: LoopModelRunner, spans: tuple[LoopSpan, ...], *, allow_drafts: bool = False
    ) -> bool:
        return (
            not runner._decode_pipeline
            and (
                not getattr(runner.model, "rlt_core_samples", False)
                or getattr(runner.model, "rlt_core_fast_path", False)
            )
            and runner.pcp_manager is None
            and runner.dcp_size == 1
            and runner.ubatch_runner is None
            and runner.speculator is None
            and not any(
                span.input_token is not None
                or (not allow_drafts and (span.propose_draft or span.draft_coda))
                for span in spans
            )
        )

    def _resolve_input_rows(
        self,
        runner: LoopModelRunner,
        step: LoopExecution | None,
        batch_req_state: BatchReqState,
        num_active_loras: int,
        *,
        allow_drafts: bool = False,
    ) -> tuple[tuple[InputRowKey, ...] | None, tuple[LoopSpan, ...] | None]:
        if (
            step is None
            or step.compact_core
            or num_active_loras
            or batch_req_state.num_draft_tokens_np is not None
            or (batch_req_state.has_prefill and runner.fast_prefill is not None)
            or not self.supports_layout(runner, step.spans, allow_drafts=allow_drafts)
            or (
                step.op is LoopOp.CORE
                and not step.merged_core
                and not step.packed_core
                and len({(span.depth, span.last_core) for span in step.spans}) > 1
            )
        ):
            return None, None
        # MRv2 uses one input row for a contiguous prelude, when the
        # scheduler prepares several independently scheduled chunks.
        prelude = step.explicit_positions and step.op is LoopOp.PRELUDE
        by_id: dict[str, LoopSpan] = {}
        grouped: dict[str, list[LoopSpan]] | None = None
        for span in step.spans:
            previous = by_id.get(span.request_id)
            if previous is not None:
                if not (prelude and previous.prefill and span.prefill):
                    return None, None
                if previous.token_end != span.token_start:
                    return None, None
                if grouped is None:
                    grouped = {}
                grouped.setdefault(span.request_id, [previous]).append(span)
                span = replace(previous, token_count=previous.token_count + span.token_count)
            by_id[span.request_id] = span
        if len(by_id) != len(batch_req_state.req_ids):
            return None, None
        computed_tokens = runner.req_states.num_computed_tokens_np
        rows = []
        ordered_spans: list[LoopSpan] = []
        for req_id, slot, count, prefilling in zip(
            batch_req_state.req_ids,
            batch_req_state.idx_mapping_np,
            batch_req_state.num_scheduled_tokens,
            batch_req_state.is_prefilling_np,
            strict=True,
        ):
            matched = by_id.get(req_id)
            if (
                matched is None
                or matched.token_start != computed_tokens[slot]
                or matched.token_count != count
                or (step.is_uniform_decode and matched.prefill != prefilling)
            ):
                return None, None
            rows.append(
                (req_id, int(slot), matched.token_start, matched.token_count, bool(prefilling))
            )
            if grouped is not None and req_id in grouped:
                ordered_spans.extend(grouped[req_id])
            else:
                ordered_spans.append(matched)
        return tuple(rows), tuple(ordered_spans)

    def get_input_row_keys(
        self,
        runner: LoopModelRunner,
        step: LoopExecution | None,
        batch_req_state: BatchReqState,
        num_active_loras: int,
        *,
        allow_drafts: bool = False,
    ) -> tuple[InputRowKey, ...] | None:
        return self._resolve_input_rows(
            runner, step, batch_req_state, num_active_loras, allow_drafts=allow_drafts
        )[0]

    def prepare_attn(
        self, runner: LoopModelRunner, input_batch: InputBatch
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        prepared = self.prepared_batch
        if prepared is None or prepared.input_batch is not input_batch:
            return _prepare_base_attn(runner, input_batch)
        if prepared.attn_inputs is None:
            if prepared.decode_slots_prepared:
                tables = runner.block_tables
                prepared.attn_inputs = (
                    tables.gather_block_tables(
                        input_batch.idx_mapping,
                        num_reqs_padded=input_batch.num_reqs_after_padding,
                        num_computed_tokens=runner.req_states.num_computed_tokens.gpu,
                    ),
                    tables.slot_mappings[:, : input_batch.num_tokens_after_padding],
                )
            else:
                prepared.attn_inputs = _prepare_base_attn(runner, input_batch)
        return prepared.attn_inputs

    def reset_graph_capture(self) -> None:
        """Drop eligibility before warming a new or temporary capture pool."""
        self.clear_prepared_batch()
        self.tp_graph_padding = False
        self.dp_graph_padding = False
        self._core_replay = None

    def discard_replay_frame(self) -> None:
        if self.prepared_batch is not None:
            self.prepared_batch.replay_frame = None

    def configure_core_replay(self, runner: LoopModelRunner) -> None:
        """Resolve once after final capture, when model state and connectors are bound."""
        self.discard_replay_frame()
        self._core_replay = (
            CoreReplayController.for_runner(runner)
            if self._supports_graph_dispatch(runner) and self.supports_layout(runner, ())
            else None
        )

    def invalidate_replay_frame_if_needed(self, output: LoopSchedulerOutput) -> None:
        """Apply the request delta once, before any group can borrow the frame."""
        prepared = self.prepared_batch
        if prepared is None:
            return
        # Unpack borrowed state before mutating the request or KV tables.
        if invalidates_prepared_batch(output):
            self.clear_prepared_batch()
        elif prepared.replay_frame is not None and requires_input_preparation(output):
            prepared.replay_frame = None

    def _replay_for_group(
        self, runner: LoopModelRunner, single_group: bool
    ) -> CoreReplayController | None:
        # DP size can change after capture. Borrowing skips _pad_graph_inputs.
        if self._core_replay is not None and single_group and self._supports_graph_dispatch(runner):
            return self._core_replay
        return None

    def try_bind_core_replay(
        self,
        runner: LoopModelRunner,
        step: LoopExecution,
        output: LoopSchedulerOutput,
        *,
        single_group: bool,
        forward_args: ForwardArgs,
    ) -> bool:
        """Bind one matching group or discard the stale frame."""
        batch = self.prepared_batch
        if batch is None or batch.replay_frame is None:
            return False
        frame = batch.replay_frame
        replay = self._replay_for_group(runner, single_group)
        if replay is None or not replay.matches(runner, step, output, batch, frame, forward_args):
            batch.replay_frame = None
            return False
        step.cudagraph_mode_override = CUDAGraphMode.FULL
        step.is_uniform_decode = True
        if frame.width > len(step.spans):
            step.num_tokens_after_padding = frame.width
        step.ordered_spans = step.spans
        step.prepared_batch = batch
        return True

    def update_replay_frame(
        self,
        runner: LoopModelRunner,
        step: LoopExecution,
        *,
        single_group: bool,
        forward_args: ForwardArgs,
    ) -> None:
        batch = self.prepared_batch
        if batch is None:
            return
        replay = self._replay_for_group(runner, single_group)
        batch.replay_frame = (
            replay.make_frame(step, batch, runner.execute_model_state, forward_args)
            if replay is not None
            else None
        )

    def clear_prepared_batch(self) -> None:
        if self.prepared_batch is not None:
            self.prepared_batch.replay_frame = None
            self.prepared_batch.unpack_state()
            self.prepared_batch.graph_cache = None
            self.prepared_batch = None
