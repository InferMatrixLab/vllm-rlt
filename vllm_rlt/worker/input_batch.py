"""Prepare MRv2 inputs, loop row layouts and reusable execution frames."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import replace
from itertools import repeat
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_runner import BatchReqState, GPUModelRunner

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import InputRowKey, LoopExecution, PreparedBatch, loop_execution

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBuffers
    from vllm.v1.worker.gpu.states import RequestState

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
            int, tuple[tuple[int, np.dtype, bytes], np.ndarray, torch.Tensor]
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
            and num_tokens == num_reqs
        ):
            # Scheduled rows are positive. Unit query lengths fix the offsets,
            # and the kernel reads current computed positions by slot.
            decode_key = (num_reqs, mapping.dtype, mapping.tobytes())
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


def _graph_descriptor(
    desc: BatchExecutionDescriptor,
    mode: CUDAGraphMode,
    tokens: int,
    query_width: int = 1,
) -> BatchExecutionDescriptor:
    full = mode is CUDAGraphMode.FULL
    return replace(
        desc,
        cg_mode=mode,
        num_reqs=tokens // query_width if full else None,
        num_tokens=tokens,
        uniform_token_count=query_width if full else None,
        max_query_len=query_width if full else None,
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


class LoopInputBuilder:
    """Own loop input views until MRv2 reuses their backing buffers."""

    def __init__(self) -> None:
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

        model_state = getattr(runner, "model_state", None)
        can_pack = getattr(model_state, "can_pack_core", None)
        step.packed_core = can_pack is not None and can_pack()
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

    def _prepare_npu_loop_inputs(
        self,
        runner: LoopModelRunner,
        step: LoopExecution | None,
        scheduler_output: SchedulerOutput,
        batch_req_state: BatchReqState,
        batch_desc: BatchExecutionDescriptor,
        num_active_loras: int,
    ) -> InputBatch | None:
        device = getattr(runner, "device", None)
        if (
            getattr(device, "type", None) != "npu"
            or step is None
            or step.op is not LoopOp.CORE
            or num_active_loras
            or batch_req_state.num_draft_tokens_np is not None
            or len(step.spans) != len(batch_req_state.req_ids)
        ):
            return None
        can_replay = getattr(runner.model, "rlt_can_replay_decode_graph", None)
        if can_replay is None or not can_replay(step):
            return None

        by_id = {span.request_id: span for span in step.spans}
        row_keys = self._build_input_row_keys(
            runner,
            batch_req_state,
            by_id,
            repeat(1, len(batch_req_state.req_ids)),
            repeat(False, len(batch_req_state.req_ids)),
        )
        if row_keys is None:
            return None

        graphs = getattr(runner, "_loop_cudagraph_manager", None)
        padded = (
            graphs.padded_decode_size(batch_req_state.num_tokens)
            if graphs is not None and getattr(graphs, "warmed_up", False)
            else None
        )
        if padded is not None:
            step.cudagraph_mode_override = CUDAGraphMode.FULL
            step.num_tokens_after_padding = padded
            effective_desc = _graph_descriptor(batch_desc, CUDAGraphMode.FULL, padded)
        else:
            effective_desc = batch_desc

        prepared = self.prepared_batch
        if (
            prepared is not None
            and prepared.row_keys == row_keys
            and prepared.descriptor == effective_desc
        ):
            return self._reuse_prepared_batch(step, prepared)

        self.clear_prepared_batch()
        batch = _prepare_base_inputs(
            runner, scheduler_output, batch_req_state, effective_desc, num_active_loras
        )
        self.prepared_batch = PreparedBatch(row_keys, effective_desc, batch)
        step.prepared_batch = self.prepared_batch
        self._order_spans_and_apply_drafts(runner, step, batch, None)
        return batch

    def prepare_inputs(
        self,
        runner: LoopModelRunner,
        scheduler_output: SchedulerOutput,
        batch_req_state: BatchReqState,
        batch_desc: BatchExecutionDescriptor,
        num_active_loras: int,
    ) -> InputBatch:
        step = loop_execution.get()
        if (
            npu_batch := self._prepare_npu_loop_inputs(
                runner, step, scheduler_output, batch_req_state, batch_desc, num_active_loras
            )
        ) is not None:
            return npu_batch
        explicit_positions = step is not None and step.explicit_positions
        if step is not None and step.compact_core and explicit_positions:
            return self._prepare_explicit_core(
                runner, step, scheduler_output, batch_req_state, batch_desc
            )
        if step is not None and step.compact_core:
            batch_req_state = self._order_core_variants(step, batch_req_state)
        # Draft batches use the ordinary tensor layout for graph padding.
        # Their Coda consumes draft state, so they cannot borrow a target frame.
        # A shallow Coda reads draft state. Between Prelude and L1, and
        # across target verification steps, the same prepared row geometry
        # can safely retain the model state for that execution path.
        block_state = step is not None and all(
            span.verifies_block
            or (
                span.block_start is not None
                and span.depth == 0
                and step.op in (LoopOp.PRELUDE, LoopOp.CORE)
            )
            for span in step.spans
        )
        keep_model_state = not explicit_positions or block_state
        draft_batch = (
            step is not None
            and not block_state
            and any(
                span.propose_draft or span.draft_coda or span.block_start is not None
                for span in step.spans
            )
        )
        row_keys = self.get_input_row_keys(
            runner,
            step,
            batch_req_state,
            num_active_loras,
            allow_drafts=True,
        )
        block_rows = row_keys is not None and all(
            span.block_start is not None and span.token_count == 1
            for span in step.spans  # type: ignore[union-attr]
        )
        input_row_keys = row_keys
        if (
            row_keys is not None
            and runner._loop_cudagraph_manager is not None
            and runner.parallel_config.tensor_parallel_size == 1
        ):
            assert step is not None
            batch_desc = self._pad_graph_inputs(runner, step, batch_req_state, batch_desc, row_keys)
        if draft_batch:
            row_keys = None
        prepared = self.prepared_batch
        if (
            row_keys is not None
            and prepared is not None
            and (prepared.row_keys == row_keys and prepared.descriptor == batch_desc)
            and prepared.keep_model_state == keep_model_state
            and (not block_state or step.op is not LoopOp.PRELUDE)  # type: ignore[union-attr]
        ):
            assert step is not None
            return self._reuse_prepared_batch(step, prepared)

        self.clear_prepared_batch()
        prepare_decode_slots = False
        built_draft_inputs = None
        if (
            (row_keys is not None or block_rows)
            and (not explicit_positions or block_rows)
            and getattr(runner, "_early_uva_release", False)
            and runner.parallel_config.world_size == 1
            and runner.fast_prefill is None
            and runner.model_config.rswa_window is None
            and runner.model_state.num_new_sampled_tokens_per_step == 1
            and self._can_build_single_logit_inputs(input_row_keys, batch_req_state)  # type: ignore[arg-type]
        ):
            assert step is not None
            prepare_decode_slots = (
                row_keys is not None
                and step.is_uniform_decode is True
                and not batch_req_state.has_prefill
                and runner.pcp_manager is None
                and runner.block_tables.cp_size == 1
                and runner.block_tables.num_kv_cache_groups > 0
            )
            if block_rows and step.op is LoopOp.PRELUDE:
                drafted = {
                    span.request_id: span.token_start - span.block_start - 1  # type: ignore[operator]
                    for span in step.spans
                }
                columns = [drafted[req] for req in batch_req_state.req_ids]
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
            batch = _prepare_base_inputs(
                runner, scheduler_output, batch_req_state, batch_desc, num_active_loras
            )
            if step is not None and step.num_tokens_after_padding is not None:
                batch.input_ids[batch.num_tokens :].zero_()
                batch.positions[batch.num_tokens :].zero_()
        self.prepared_batch = (
            PreparedBatch(
                row_keys,
                batch_desc,
                batch,
                decode_slots_prepared=prepare_decode_slots,
                # Overlapping chunks keep activations by request and token position while
                # borrowing inputs only for an identical physical batch.
                keep_model_state=keep_model_state,
            )
            if row_keys is not None
            else None
        )
        if step is not None:
            step.prepared_batch = self.prepared_batch
            self._order_spans_and_apply_drafts(runner, step, batch, built_draft_inputs)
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

    def _pad_graph_inputs(
        self,
        runner: LoopModelRunner,
        step: LoopExecution,
        batch_req_state: BatchReqState,
        batch_desc: BatchExecutionDescriptor,
        rows: tuple[InputRowKey, ...],
    ) -> BatchExecutionDescriptor:
        real_tokens = batch_req_state.num_tokens
        uniform_decode = real_tokens == len(rows) and not any(span.prefill for span in step.spans)
        graphs = runner._loop_cudagraph_manager
        assert graphs is not None
        verify_requests = None
        if all(
            span.verifies_block and span.token_count == graphs.verify_query_len
            for span in step.spans
        ):
            verify_requests = graphs.get_padded_verify_num_reqs(len(rows))
            uniform_decode = verify_requests is not None
        step.is_uniform_decode = uniform_decode
        mode = graphs.mode.decode_mode() if uniform_decode else graphs.mode.mixed_mode()
        if verify_requests is not None:
            tokens = verify_requests * graphs.verify_query_len
        elif mode is CUDAGraphMode.FULL and uniform_decode and not batch_req_state.has_prefill:
            tokens = graphs.padded_decode_size(real_tokens)
        elif mode is CUDAGraphMode.PIECEWISE and not step.packed_core:
            # Packed Ouro decode only replays FULL graphs.
            tokens = graphs.padded_piecewise_size(real_tokens)
        else:
            tokens = None
        if tokens is not None and (
            tokens > real_tokens
            or verify_requests is not None
            or (mode is CUDAGraphMode.FULL and batch_desc.cg_mode is not CUDAGraphMode.FULL)
        ):
            if tokens > real_tokens:
                step.num_tokens_after_padding = tokens
            step.cudagraph_mode_override = mode
            query_width = graphs.verify_query_len if verify_requests is not None else 1
            batch_desc = _graph_descriptor(batch_desc, mode, tokens, query_width)
        return batch_desc

    def _order_spans_and_apply_drafts(
        self,
        runner: LoopModelRunner,
        step: LoopExecution,
        batch: InputBatch,
        built_draft_inputs: tuple[torch.Tensor, list[int]] | None,
    ) -> None:
        by_id = defaultdict(list)
        for span in step.spans:
            by_id[span.request_id].append(span)
        step.ordered_spans = tuple(
            span for request_id in batch.req_ids for span in by_id[request_id]
        )
        draft_inputs = []
        offset = 0
        for span in step.ordered_spans:
            if span.input_token is not None:
                batch.input_ids[offset] = span.input_token
            elif (
                built_draft_inputs is None
                and step.op is LoopOp.PRELUDE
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
    def _can_build_single_logit_inputs(rows: tuple[InputRowKey, ...], state: BatchReqState) -> bool:
        return all(
            start + count <= prompt_end if prefilling else count == 1
            for (_, _, start, count, prefilling), prompt_end in zip(
                rows, state.prefill_len_np, strict=True
            )
        )

    def supports_layout(
        self,
        runner: LoopModelRunner,
        spans: tuple[LoopSpan, ...],
        *,
        allow_drafts: bool = False,
    ) -> bool:
        return (
            getattr(getattr(runner, "device", None), "type", None) != "npu"
            and not runner._decode_pipeline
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

    def get_input_row_keys(
        self,
        runner: LoopModelRunner,
        step: LoopExecution | None,
        batch_req_state: BatchReqState,
        num_active_loras: int,
        *,
        allow_drafts: bool = False,
    ) -> tuple[InputRowKey, ...] | None:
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
            return None
        # MRv2 uses one input row for a contiguous prelude, when the
        # scheduler prepares several independently scheduled chunks.
        prelude = step.explicit_positions and step.op is LoopOp.PRELUDE
        by_id: dict[str, LoopSpan] = {}
        for span in step.spans:
            previous = by_id.get(span.request_id)
            if previous is not None:
                if not (prelude and previous.prefill and span.prefill):
                    return None
                if previous.token_end != span.token_start:
                    return None
                span = replace(previous, token_count=previous.token_count + span.token_count)
            by_id[span.request_id] = span
        return self._build_input_row_keys(
            runner,
            batch_req_state,
            by_id,
            batch_req_state.num_scheduled_tokens,
            batch_req_state.is_prefilling_np,
        )

    @staticmethod
    def _build_input_row_keys(
        runner: LoopModelRunner,
        batch_req_state: BatchReqState,
        by_id: dict[str, LoopSpan],
        counts: Iterable[int],
        prefilling_flags: Iterable[bool],
    ) -> tuple[InputRowKey, ...] | None:
        if len(by_id) != len(batch_req_state.req_ids):
            return None
        computed_tokens = runner.req_states.num_computed_tokens_np
        rows: list[InputRowKey] = []
        for req_id, slot, count, prefilling in zip(
            batch_req_state.req_ids,
            batch_req_state.idx_mapping_np,
            counts,
            prefilling_flags,
            strict=True,
        ):
            matched = by_id.get(req_id)
            if (
                matched is None
                or matched.token_start != computed_tokens[slot]
                or matched.token_count != count
            ):
                return None
            rows.append(
                (req_id, int(slot), matched.token_start, matched.token_count, bool(prefilling))
            )
        return tuple(rows)

    @staticmethod
    def _reuse_prepared_batch(step: LoopExecution, prepared: PreparedBatch) -> InputBatch:
        order = {req_id: index for index, req_id in enumerate(prepared.input_batch.req_ids)}
        step.ordered_spans = tuple(sorted(step.spans, key=lambda span: order[span.request_id]))
        step.prepared_batch = prepared
        return prepared.input_batch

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

    def clear_prepared_batch(self) -> None:
        if self.prepared_batch is not None:
            self.prepared_batch.unpack_state()
            self.prepared_batch.graph_cache = None
            self.prepared_batch = None
