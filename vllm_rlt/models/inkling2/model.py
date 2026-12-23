"""Resume Inkling's upstream layer loop at Prelude, CORE, and Coda boundaries."""

from __future__ import annotations

from collections import defaultdict
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.models.inkling2.nvidia.loop import Inkling2LoopForConditionalGeneration
from vllm.models.inkling2.nvidia.ops import use_sm100_kernels
from vllm.models.inkling2.nvidia.ops.attn_res import attn_res
from vllm.models.inkling2.nvidia.sconv import conv_metadata
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.models.inkling2.compact_core import execute_compact_core
from vllm_rlt.models.inkling2.metadata import bind_uniform_decode_plan
from vllm_rlt.models.inkling2.model_state import LoopInklingModelState
from vllm_rlt.models.inkling2.state import (
    CoreRoutes,
    _InklingBatchState,
    _InklingDecodeStatePool,
    _InklingState,
    _InklingStateSlot,
    gather_state_rows,
    prepare_routes,
    route_live_rows,
)
from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch, loop_execution

if TYPE_CHECKING:
    from vllm.sequence import IntermediateTensors

    from vllm_rlt.core.loop_types import LoopSpan
    from vllm_rlt.models.inkling2.compact_core import _PackedCoreExecution

_coda_tail_padding: ContextVar[torch.Tensor | None] = ContextVar(
    "rlt_coda_tail_padding", default=None
)
AllReducePlan = list[tuple[bool, bool]]
CoreRowRoutes = tuple[tuple[list[int], torch.Tensor], tuple[list[int], torch.Tensor]]


class LoopInklingForConditionalGeneration(Inkling2LoopForConditionalGeneration):
    rlt_loop_ops = True
    rlt_partition_core_variants = True

    @staticmethod
    def get_model_state_cls() -> type[LoopInklingModelState]:
        return LoopInklingModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]] | IntermediateTensors:
        step = loop_execution.get()
        if step is None:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        if use_sm100_kernels() and not getattr(self, "_rlt_uniform_decode_plan", False):
            for layer in self.model.layers:
                bind_uniform_decode_plan(layer.attn)
            self._rlt_uniform_decode_plan = True
        if step.op is LoopOp.PRELUDE and inputs_embeds is None:
            inputs_embeds = self.model.embed_input_ids(input_ids)
        return self._forward_step(step, positions, inputs_embeds)

    def _forward_step(
        self, step: LoopExecution, positions: torch.Tensor, inputs_embeds: torch.Tensor | None
    ) -> torch.Tensor:
        model = self.model
        # Within the scaling floor the native formula yields exactly 1.
        # The prologue already has an unscaled branch with the same rounding.
        floor = model.config.log_scaling_n_floor
        identity_scale = (
            step.max_model_len is not None
            and floor is not None
            and floor > 0
            and floor & (floor - 1) == 0
            and step.max_model_len <= floor
        )
        scale_tau = floor is not None and not identity_scale
        if step.op is LoopOp.CORE:
            self._drop_unused_draft_states(step, step.ordered_spans)
        if step.compact_core:
            tau = model._log_scaling_tau(positions) if scale_tau else None
            return execute_compact_core(self, step, positions, tau)
        plan = [(False, False)] * 2
        workspace = model.allreduce_workspace
        if workspace is not None and conv_metadata(model.layers[0].conv_state) is not None:
            plan = workspace.plan(positions.numel())

        prepared = step.prepared_batch
        if prepared is not None and not prepared.keep_model_state:
            prepared = None
        if step.op is LoopOp.PRELUDE:
            assert inputs_embeds is not None
            return self._forward_prelude(step, positions, inputs_embeds, scale_tau, plan, prepared)

        pending = prepared.packed_state if prepared is not None else None
        if pending is not None:
            assert isinstance(pending, _InklingBatchState)
            assert prepared is not None
            prepared.packed_state = None
            state = pending.state
        else:
            state = self._pop_batch_state(step)
        if step.op is LoopOp.CODA:
            return self._forward_coda(step, positions, state, scale_tau, plan)
        return self._forward_core(step, positions, state, scale_tau, plan, prepared)

    def _forward_prelude(
        self,
        step: LoopExecution,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor,
        scale_tau: bool,
        plan: AllReducePlan,
        prepared: PreparedBatch | None,
    ) -> torch.Tensor:
        model = self.model
        core = model.loop_core
        if prepared is not None:
            prepared.unpack_state()
        stack = inputs_embeds.new_empty((model._max_loop_blocks() + 1, *inputs_embeds.shape))
        stack[0].copy_(inputs_embeds)
        blocks, inputs = self._execute_layers(
            step,
            range(core.start),
            0,
            stack,
            0,
            None,
            None,
            core.start,
            0,
            positions,
            scale_tau,
            plan,
        )
        if step.graph_stack is not None:
            stack = step.graph_stack
        state = _InklingState(
            stack,
            stack[blocks].clone(),
            inputs,
            None,
            blocks,
            blocks,
            uses_graph_stack=step.graph_stack is not None,
        )
        self._save_batch_state(step, state, prepared)
        return state.stack[state.num_blocks]

    def _forward_coda(
        self,
        step: LoopExecution,
        positions: torch.Tensor,
        state: _InklingState,
        scale_tau: bool,
        plan: AllReducePlan,
    ) -> torch.Tensor:
        model = self.model
        core = model.loop_core
        _, inputs = self._execute_layers(
            step,
            range(core.stop, len(model.layers)),
            0,
            state.stack,
            state.num_blocks,
            state.inputs,
            None,
            len(model.layers),
            0,
            positions,
            scale_tau,
            plan,
        )
        return inputs[0]

    def _forward_core(
        self,
        step: LoopExecution,
        positions: torch.Tensor,
        state: _InklingState,
        scale_tau: bool,
        plan: AllReducePlan,
        prepared: PreparedBatch | None,
    ) -> torch.Tensor:
        model = self.model
        core = model.loop_core
        depth = step.ordered_spans[0].depth
        final = step.ordered_spans[0].last_core
        proposal = step.merged_block_l1 or step.ordered_spans[0].propose_draft
        conv = (
            conv_metadata(model.layers[core.start].conv_states[depth])
            if step.merged_core and not step.decode_slot_capacity
            else None
        )
        if conv is not None:
            routes = prepare_routes(step.ordered_spans, positions.device)
        else:
            routes = self._prepare_core_routes(step, positions.device) if step.merged_core else None
        # Ordinary graph replay shares one handoff per depth. Keep the
        # continuing and terminal handoffs for multi-row verification.
        span = step.ordered_spans[0]
        verify_block = not span.prefill and span.token_count > 1
        handoff_to_coda = (
            (step.cudagraph_manager is not None and not verify_block)
            or final
            or proposal
            or step.merged_core
        )
        blocks, inputs = self._execute_layers(
            step,
            core,
            depth,
            state.stack,
            state.num_blocks,
            state.inputs,
            state.bank,
            core.stop if handoff_to_coda else core.start,
            0 if handoff_to_coda else depth + 1,
            positions,
            scale_tau,
            plan,
        )
        if step.graph_stack is not None:
            state.stack = step.graph_stack
            state.uses_graph_stack = True
        if conv is not None or routes is not None:
            self._store_propose_drafts(
                step, state.stack, state.prelude, inputs, state.prelude_blocks, blocks
            )
        if conv is not None:
            self._store_fused_core_routes(step, state, blocks, inputs, routes, conv.seq_idx)
            return state.stack[blocks]
        if routes is not None:
            self._store_merged_core(step, state, blocks, inputs, routes)
            return state.stack[blocks]
        prelude_dests = state.inputs if state.bank is not None else None
        state.num_blocks = blocks
        state.inputs = inputs
        if final:
            state.bank = None
        else:
            if proposal:
                if step.merged_block_l1:
                    self._store_propose_drafts(
                        step, state.stack, state.prelude, inputs, state.prelude_blocks, blocks
                    )
                else:
                    state.store_draft_rows(step.ordered_spans, step.draft_states_by_request)
            self._prepare_next_core_state(state, prelude_dests)
        self._save_batch_state(step, state, prepared)
        return state.stack[state.num_blocks]

    def _save_batch_state(
        self, step: LoopExecution, state: _InklingState, prepared: PreparedBatch | None
    ) -> None:
        if prepared is None:
            state.store_rows(step.ordered_spans, step.states_by_request)
            return
        if step.cudagraph_manager is not None and (
            step.op is LoopOp.PRELUDE or step.ordered_spans[0].last_core
        ):
            # These outputs can alias a replay buffer that the next use of the graph overwrites.
            state.inputs = state.inputs.clone()
        pool = self._get_decode_state_pool(step)
        prepared.packed_state = _InklingBatchState(
            state,
            step.ordered_spans,
            step.states_by_request,
            pool,
            tuple(row[1] for row in prepared.row_keys) if pool is not None else (),
            prepared.input_batch.idx_mapping if pool is not None else None,
        )

    @staticmethod
    def _drop_unused_draft_states(step: LoopExecution, spans: tuple[LoopSpan, ...]) -> None:
        if not step.draft_states_by_request:
            return
        for span in spans:
            if (
                span.depth == 1
                and not span.verifies_block
                and (drafts := step.draft_states_by_request.get(span.request_id))
            ):
                drafts.pop(span.token_start, None)

    @staticmethod
    def _store_propose_drafts(
        step: LoopExecution,
        stack: torch.Tensor,
        prelude: torch.Tensor,
        inputs: torch.Tensor,
        prelude_blocks: int,
        blocks: int,
    ) -> None:
        proposals: list[tuple[int, int, LoopSpan]] = []
        offset = 0
        for span in step.ordered_spans:
            end = offset + span.token_count
            if span.propose_draft:
                proposals.append((offset, end, span))
            offset = end
        if not proposals:
            return
        draft_state = _InklingState(stack, prelude, inputs, None, prelude_blocks, blocks)
        first_start, last_end = proposals[0][0], proposals[-1][1]
        # One contiguous snapshot clone covers all proposal rows (avoids per-request clones).
        snapshot = draft_state.slice_rows(first_start, last_end)
        for start, end, span in proposals:
            step.draft_states_by_request.setdefault(span.request_id, {})[span.token_start] = (
                snapshot.slice_rows(start - first_start, end - first_start, copy=False)
            )

    @staticmethod
    def _pop_core_states(
        step: LoopExecution, spans: tuple[LoopSpan, ...], *, copy_slots: bool = True
    ) -> list[_InklingState]:
        states = [step.states_by_request[span.request_id].pop(span.token_start) for span in spans]
        # Mixed CORE can retain an input row after the decode slot is reused.
        return [
            state.get_row_state(copy=copy_slots) if isinstance(state, _InklingStateSlot) else state
            for state in states
        ]

    def _pop_batch_state(self, step: LoopExecution) -> _InklingState:
        states = []
        for span in step.ordered_spans:
            positions = (
                step.draft_states_by_request if span.draft_coda else step.states_by_request
            )[span.request_id]
            if span.verifies_block and step.op is LoopOp.CORE and span.depth == 1:
                states.extend(positions.pop(i) for i in range(span.token_start, span.token_end))
                continue
            state = positions.pop(span.token_start)
            if span.coda_remainder:
                assert step.op is LoopOp.CODA and isinstance(state, _InklingState)
                end = span.token_count + span.coda_remainder
                assert state.prelude.shape[0] == end
                positions[span.token_end] = state.slice_rows(span.token_count, end, copy=False)
                state = state.slice_rows(0, span.token_count, copy=False)
            states.append(state)
        prepared = step.prepared_batch
        first = states[0]
        if isinstance(first, _InklingState) and first.frame is not None:
            frame = first.frame
            expected = step.num_tokens_after_padding or sum(
                span.token_count for span in step.ordered_spans
            )
            if frame.prelude.shape[0] == expected:
                offset = 0
                for row in states:
                    if (
                        not isinstance(row, _InklingState)
                        or row.frame is not frame
                        or row.frame_start != offset
                    ):
                        break
                    offset += row.prelude.shape[0]
                else:
                    if offset == frame.live_tokens:
                        return frame
        if (
            isinstance(first, _InklingStateSlot)
            and prepared is not None
            and all(
                isinstance(item, _InklingStateSlot)
                and item.state is first.state
                and item.index == row[1]
                for item, row in zip(states, prepared.row_keys, strict=True)
            )
        ):
            return first.state.select_rows(
                prepared.input_batch.idx_mapping, step.num_tokens_after_padding
            )
        zero_storage = getattr(self, "_state_padding_buffers", None)
        if step.num_tokens_after_padding is not None and zero_storage is None:
            zero_storage = self._state_padding_buffers = {}
        return _InklingState.concatenate(
            [
                item.get_row_state(copy=len(states) == 1)
                if isinstance(item, _InklingStateSlot)
                else item
                for item in states
            ],
            step.num_tokens_after_padding,
            zero_storage,
        )

    def _get_decode_state_pool(self, step: LoopExecution) -> _InklingDecodeStatePool | None:
        if not step.decode_slot_capacity or step.prepared_batch is None:
            return None
        pool = getattr(self, "_decode_state_pool", None)
        if pool is None:
            pool = self._decode_state_pool = _InklingDecodeStatePool(step.decode_slot_capacity)
        return pool

    def _store_packed_decode(
        self,
        step: LoopExecution,
        pool: _InklingDecodeStatePool,
        states: list[_InklingState],
        execution: _PackedCoreExecution,
    ) -> None:
        prepared = step.prepared_batch
        assert prepared is not None
        routed = defaultdict(list)
        for index, (span, state) in enumerate(zip(step.ordered_spans, states, strict=True)):
            routed[span.last_core, not span.last_core and state.bank is not None].append(index)
        order = async_tensor_h2d(
            [index for indices in routed.values() for index in indices],
            device=execution.stack.device,
            dtype=torch.long,
        )
        offset = 0
        for (terminal, reuse_inputs), indices in routed.items():
            end = offset + len(indices)
            rows = order[offset:end]
            offset = end
            source = _InklingState(
                execution.stack.index_select(1, rows),
                torch.cat([states[index].prelude for index in indices], dim=0),
                execution.coda_inputs.index_select(1, rows) if terminal else None,
                None,
                states[0].prelude_blocks,
                execution.num_blocks,
            )
            if not terminal:
                previous = (
                    torch.cat([states[index].inputs for index in indices], dim=1)
                    if reuse_inputs
                    else None
                )
                self._prepare_next_core_state(source, previous)
            pool.store(
                source,
                tuple(step.ordered_spans[index] for index in indices),
                step.states_by_request,
                tuple(prepared.row_keys[index][1] for index in indices),
                prepared.input_batch.idx_mapping.index_select(0, rows),
            )

    def _prepare_next_core_state(
        self, state: _InklingState, prelude_dests: torch.Tensor | None = None
    ) -> None:
        model = self.model
        blocks = state.prelude_blocks
        state.bank = state.stack[blocks + 1 : state.num_blocks + 1].clone()
        state.num_blocks = blocks
        state.stack[blocks].copy_(state.prelude)
        if prelude_dests is None:
            prelude_dests = attn_res(
                state.stack[:blocks],
                state.prelude,
                None,
                model.attn_res.attn_queries[model.loop_core.start - 1],
                None,
                0.0,
                True,
            )
        state.inputs = prelude_dests

    @staticmethod
    def _prepare_core_routes(step: LoopExecution, device: torch.device) -> CoreRowRoutes:
        continuing, terminal = [], []
        continuing_rows, terminal_rows = [], []
        offset = 0
        for index, span in enumerate(step.ordered_spans):
            spans, rows = (
                (terminal, terminal_rows) if span.last_core else (continuing, continuing_rows)
            )
            spans.append(index)
            end = offset + span.token_count
            rows.extend(range(offset, end))
            offset = end
        # MRv2's pinned, nonblocking input transfer keeps the host ahead of replay.
        indices = async_tensor_h2d(continuing_rows + terminal_rows, device=device, dtype=torch.long)
        cutoff = len(continuing_rows)
        return ((continuing, indices[:cutoff]), (terminal, indices[cutoff:]))

    def _store_fused_core_routes(
        self,
        step: LoopExecution,
        state: _InklingState,
        blocks: int,
        inputs: torch.Tensor,
        routes: CoreRoutes,
        seq_idx: torch.Tensor,
    ) -> None:
        continuing_rows = routes.lengths[0]
        continue_width = continuing_rows
        if step.cudagraph_manager is not None:
            cg = step.cudagraph_manager
            if any(span.prefill for span in routes.spans[0]):
                padded = cg.padded_piecewise_size(continuing_rows)
            elif routes.spans[0][0].verifies_block:
                query_len = routes.spans[0][0].token_count
                reqs = cg.get_padded_num_reqs(len(routes.spans[0]), query_len)
                padded = None if reqs is None else reqs * query_len
            else:
                padded = cg.get_padded_num_reqs(continuing_rows)
            continue_width = padded or continuing_rows
        cont_stack, cont_prelude, cont_inputs, bank, term_stack, term_prelude, term_inputs = (
            route_live_rows(state, blocks, inputs, routes, seq_idx, continue_width)
        )
        prelude_blocks = state.prelude_blocks
        continuing = _InklingState(
            cont_stack,
            cont_prelude,
            cont_inputs,
            bank,
            prelude_blocks,
            prelude_blocks,
        )
        if continuing.inputs is None:
            model = self.model
            continuing.inputs = attn_res(
                cont_stack[:prelude_blocks, :continuing_rows],
                cont_prelude[:continuing_rows],
                None,
                model.attn_res.attn_queries[model.loop_core.start - 1],
                None,
                0.0,
                True,
            )
        terminal = _InklingState(
            term_stack,
            term_prelude,
            term_inputs,
            None,
            prelude_blocks,
            blocks,
        )
        if continuing.inputs.shape[1] < continue_width:
            continuing.inputs = torch.nn.functional.pad(
                continuing.inputs, (0, 0, 0, continue_width - continuing_rows)
            )
        continuing.store_rows(routes.spans[0], step.states_by_request, copy=False, keep_frame=True)
        terminal.store_rows(routes.spans[1], step.states_by_request, copy=False)

    def _store_merged_core(
        self,
        step: LoopExecution,
        state: _InklingState,
        blocks: int,
        inputs: torch.Tensor,
        routes: CoreRowRoutes,
    ) -> None:
        # The last layer writes the same stack for both routes. Its Coda mix is
        # consumed by terminal rows; continuing rows re-mix the Prelude stack.
        pool = self._get_decode_state_pool(step)
        for final, (indices, rows) in zip((False, True), routes, strict=True):
            spans = tuple(step.ordered_spans[i] for i in indices)
            source_inputs = inputs if final else state.inputs if state.bank is not None else None
            child = _InklingState(
                *gather_state_rows(
                    state.stack,
                    state.prelude,
                    source_inputs,
                    None,
                    rows,
                    blocks + 1,
                ),
                state.prelude_blocks,
                blocks,
            )
            if not final:
                self._prepare_next_core_state(child, child.inputs)
            if pool is None:
                child.store_rows(spans, step.states_by_request, copy=False)
            else:
                prepared = step.prepared_batch
                assert prepared is not None
                pool.store(
                    child,
                    spans,
                    step.states_by_request,
                    (prepared.row_keys[i][1] for i in indices),
                    prepared.input_batch.idx_mapping.index_select(0, rows),
                )

    def _coda_mlp_padding(
        self, step: LoopExecution, positions: torch.Tensor
    ) -> torch.Tensor | None:
        if (
            not step.coda_tail_moe
            or step.op is not LoopOp.CODA
            or positions.numel() < 256
            or not any(span.prefill for span in step.ordered_spans)
        ):
            return None
        moe = self.model.layers[-1].mlp
        if not getattr(moe, "_rlt_tail_padding", False):
            forward = moe.forward

            def masked_mlp(*args, **kwargs):
                padding = _coda_tail_padding.get()
                if padding is None:
                    return forward(*args, **kwargs)
                context = get_forward_context()
                original = context.is_padding
                context.is_padding = padding
                try:
                    return forward(*args, **kwargs)
                finally:
                    context.is_padding = original

            moe.forward = masked_mlp
            moe._rlt_tail_padding = True

        # The last layer has already produced attention KV for every row.
        # Retain the short-conv window at each request's tail for sampling
        # and for the next chunk's causal convolution.
        width = self.model.layers[-1].mlp_sconv.conv_weight.shape[1]
        padding = np.ones(positions.numel(), dtype=np.bool_)
        start = 0
        for span in step.ordered_spans:
            end = start + span.token_count
            padding[max(start, end - width) : end] = False
            start = end
        return async_tensor_h2d(padding, device=positions.device, dtype=torch.bool)

    def _execute_layers(
        self,
        step: LoopExecution,
        layers: range,
        depth: int,
        stack: torch.Tensor,
        blocks: int,
        inputs: torch.Tensor | None,
        bank: torch.Tensor | None,
        next_layer: int,
        next_depth: int,
        positions: torch.Tensor,
        scale_tau: bool,
        plan: AllReducePlan,
    ) -> tuple[int, torch.Tensor]:
        coda_padding = self._coda_mlp_padding(step, positions)

        graphs = step.cudagraph_manager
        mode = graphs.mode_for(step) if graphs is not None else CUDAGraphMode.NONE
        # FULL graphs can compute the native scaling from their captured position input.
        full_tau = scale_tau and mode is CUDAGraphMode.FULL
        tau = self.model._log_scaling_tau(positions) if scale_tau and not full_tau else None

        def compute(stack, inputs, bank, positions, tau, coda_padding):
            if full_tau:
                tau = self.model._log_scaling_tau(positions)
            _, output = self._run_layers(
                layers,
                depth,
                stack,
                blocks,
                inputs,
                bank,
                next_layer,
                next_depth,
                positions,
                tau,
                plan,
                coda_padding,
            )
            return output

        if graphs is None:
            return self._run_layers(
                layers,
                depth,
                stack,
                blocks,
                inputs,
                bank,
                next_layer,
                next_depth,
                positions,
                tau,
                plan,
                coda_padding,
            )
        variant = (
            step.op,
            layers.start,
            layers.stop,
            depth,
            blocks,
            next_layer,
            next_depth,
            tuple(plan),
            full_tau,
        )
        completed = blocks + sum(i % self.model.block_size == 0 for i in layers)
        output, _ = graphs.run(
            variant,
            step,
            compute,
            stack,
            inputs,
            bank,
            positions,
            tau,
            coda_padding,
            mode=mode,
            stack_input_blocks=blocks + 1,
            stack_output_blocks=0 if step.op is LoopOp.CODA else completed + 1,
            positions_index=3,
        )
        return completed, output

    def _run_layers(
        self,
        layers: range,
        depth: int,
        stack: torch.Tensor,
        blocks: int,
        inputs: torch.Tensor | None,
        bank: torch.Tensor | None,
        next_layer: int,
        next_depth: int,
        positions: torch.Tensor,
        tau: torch.Tensor | None,
        plan: AllReducePlan,
        coda_padding: torch.Tensor | None = None,
    ) -> tuple[int, torch.Tensor]:
        model = self.model
        for layer in layers:
            following = layer + 1
            following_depth = depth
            if following == layers.stop:
                following, following_depth = next_layer, next_depth
            if following == len(model.layers):
                query, norm = model.attn_res.output_query, model.norm
            else:
                query = model.attn_res.attn_queries[following - 1]
                norm = None if following_depth else model.layers[following].attn_norm
            padding = (
                coda_padding if following == len(model.layers) and layer + 1 == following else None
            )
            token = _coda_tail_padding.set(padding) if padding is not None else None
            try:
                blocks, inputs = model._run_layer(
                    layer, depth, stack, blocks, inputs, bank, query, norm, positions, tau, plan
                )
            finally:
                if token is not None:
                    _coda_tail_padding.reset(token)
        return blocks, inputs
