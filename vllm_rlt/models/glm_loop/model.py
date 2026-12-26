"""Stage-first GLM-5.4 adapter reusing upstream vLLM `glm_loop` layers."""

from __future__ import annotations

from functools import partial
from typing import Any, cast

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.fused_embed_norm import fused_embed_norm
from vllm.models.deepseek_v32.nvidia.model import DeepseekV32DecoderLayer
from vllm.models.glm_loop.common.layout import compute_glm_loop_damp_beta
from vllm.models.glm_loop.common.multimodal import GlmLoopForConditionalGeneration
from vllm.models.glm_loop.nvidia.model import GlmLoopForCausalLM, GlmLoopModel
from vllm.sequence import IntermediateTensors

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.models.glm_loop.config import (
    GlmLoopStageConfig,
    GlmLoopTopkPlan,
    resolve_boundary_topk_anchors,
    resolve_glm_loop_stage_config,
)
from vllm_rlt.models.glm_loop.layers import (
    apply_final_norm,
    commit_cycle_stream,
    materialize_residual_stream,
    reset_glm_loop_normed_state,
    run_stage_slots,
)
from vllm_rlt.models.glm_loop.model_state import LoopGlmModelState
from vllm_rlt.models.glm_loop.state import (
    GlmLoopBatchState,
    fill_empty_topk,
    pop_and_pack_stage_states,
    store_stage_states,
)
from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch, loop_execution


class LoopGlmModel(GlmLoopModel):
    """Execute upstream `GlmLoopModel` one stage (`PRELUDE / CORE[k] / CODA`) per forward."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # Defer RLT-only geometry/runtime validation and anchor Top-K buffer
        # resolution until RLT startup (`validate_rlt_runtime`) or first RLT
        # stage forward so non-RLT `vllm serve` users with `vllm-rlt` installed
        # (e.g. non-GLM-5.4 geometries, SM100 specialized_decode, or PP > 1)
        # stay completely unaffected.
        self._rlt_stage_cfg: GlmLoopStageConfig | None = None
        self._rlt_topk_plan: GlmLoopTopkPlan | None = None
        self._anchor_topk_buffers: dict[int, torch.Tensor] | None = None
        self._step_cache = next(
            (
                cache
                for layer in self.layers
                if (cache := getattr(getattr(layer, "self_attn", None), "loop_step_cache", None))
                is not None
            ),
            None,
        )

    @property
    def _stage_cfg(self) -> GlmLoopStageConfig:
        if self._rlt_stage_cfg is None:
            self._rlt_stage_cfg = resolve_glm_loop_stage_config(self.config)
        return self._rlt_stage_cfg

    @property
    def _topk_plan(self) -> GlmLoopTopkPlan:
        if self._rlt_topk_plan is None:
            self._rlt_topk_plan = resolve_boundary_topk_anchors(
                self._stage_cfg, getattr(self.config, "index_topk_pattern", None)
            )
        return self._rlt_topk_plan

    def validate_rlt_runtime(self) -> None:
        """Fail fast on RLT-incompatible GLM-5.4 runtime modes and bind anchor buffers."""
        if get_pp_group().world_size > 1:
            raise ValueError(
                "vLLM-RLT GLM-5.4 stage execution requires pipeline_parallel_size == 1"
            )
        # Upstream `GlmLoopDecoderLayer.__init__` installs specialized-decode MoE
        # hooks only when `specialized_decode_config(vllm_config)` is active
        # (non-None `self.decode_boundaries`). That fused boundary assumes one
        # monolithic 106-slot forward and is incompatible with stage execution.
        if self.decode_boundaries is not None:
            raise ValueError(
                "vLLM-RLT GLM-5.4 stage execution does not support upstream specialized_decode "
                "boundaries; disable specialized_decode or enable expert parallelism"
            )
        _ = self._stage_cfg
        _ = self._topk_plan
        if self._anchor_topk_buffers is None:
            self._anchor_topk_buffers = self._resolve_anchor_topk_buffers()

    def _reset_step_cache(self) -> None:
        """Reset upstream `GlmLoopStepCache` at stage and capture boundaries.

        Upstream `GlmLoopStepCache` keys on `get_forward_context()` identity.
        Resetting inside every `_exec_*` stage body (not only in `forward()`)
        prevents `LoopCudaGraphManager.run()`'s warmup pass from leaking
        eagerly allocated `"window"` / `"mrope"` tensors into the subsequent
        `torch.cuda.graph` capture under the same `ForwardContext`, and drops
        graph-pool references before capture closes.
        """
        if self._step_cache is not None:
            self._step_cache._context = None
            self._step_cache._values.clear()

    def _reset_stage_transient_state(self) -> None:
        reset_glm_loop_normed_state()
        self._reset_step_cache()

    def _resolve_anchor_topk_buffers(self) -> dict[int, torch.Tensor]:
        """Collect logical Top-K buffers owned by boundary anchors and verify aliasing."""
        buffers: dict[int, torch.Tensor] = {}
        for anchor in self._topk_plan.all_boundary_anchors:
            attn = self.layers[anchor].self_attn
            buf = getattr(attn, "topk_indices_buffer", None)
            if buf is None:
                buf = getattr(getattr(attn, "impl", None), "topk_indices_buffer", None)
            if not isinstance(buf, torch.Tensor):
                raise RuntimeError(
                    f"GLM-5.4 anchor slot {anchor} does not expose topk_indices_buffer"
                )
            buffers[anchor] = buf

        # Verify every later-cycle slot reads the exact paired cycle-0 anchor buffer.
        pattern = self.config.index_topk_pattern
        for later_slot, src_slot in self.loop_layout.alias_pairs:
            anchor = src_slot
            while pattern[anchor] != "F":
                anchor -= 1
            expected = buffers.get(anchor)
            if expected is None:
                continue
            later_attn = self.layers[later_slot].self_attn
            later_attn_buf = getattr(later_attn, "topk_indices_buffer", None)
            later_impl_buf = getattr(getattr(later_attn, "impl", None), "topk_indices_buffer", None)
            found = [
                buf for buf in (later_attn_buf, later_impl_buf) if isinstance(buf, torch.Tensor)
            ]
            if not found:
                raise RuntimeError(
                    f"GLM-5.4 later-cycle slot {later_slot} does not expose topk_indices_buffer"
                )
            if any(buf is not expected for buf in found):
                raise RuntimeError(
                    f"GLM-5.4 later-cycle slot {later_slot} topk_indices_buffer does not "
                    f"alias cycle-0 anchor slot {anchor}"
                )
        return buffers

    def _embed_prelude(
        self,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if inputs_embeds is not None:
            return inputs_embeds, None
        if self.replicated_embed:
            assert input_ids is not None
            first_layer = cast(DeepseekV32DecoderLayer, self.layers[0])
            return cast(
                tuple[torch.Tensor, torch.Tensor],
                fused_embed_norm(
                    input_ids,
                    cast(torch.Tensor, self.embed_tokens.weight),
                    chain_weight=cast(torch.Tensor, first_layer.input_layernorm.weight),
                    eps=self.config.rms_norm_eps,
                ),
            )
        assert input_ids is not None
        return self.embed_input_ids(input_ids), None

    def _save_stage_state(
        self,
        step: LoopExecution,
        prepared: PreparedBatch | None,
        stack: torch.Tensor,
        beta: torch.Tensor | None,
        anchor_ids: tuple[int, ...],
        *,
        source_stage: tuple[str, int],
        from_graph: bool = False,
    ) -> None:
        anchor_buffers = self._anchor_topk_buffers
        if anchor_buffers is None:
            anchor_buffers = self._anchor_topk_buffers = self._resolve_anchor_topk_buffers()
        if prepared is not None:
            prepared.packed_state = GlmLoopBatchState(
                stack=stack,
                beta=beta,
                spans=step.ordered_spans,
                states_by_request=step.states_by_request,
                anchor_buffers=anchor_buffers,
                anchor_ids=anchor_ids,
                source_stage=source_stage,
                from_graph=from_graph,
            )
        else:
            store_stage_states(
                step.states_by_request,
                step.ordered_spans,
                stack[0],
                beta,
                anchor_buffers,
                anchor_ids,
                clone=from_graph or bool(anchor_ids),
            )

    def _restore_stage_state(
        self,
        step: LoopExecution,
        prepared: PreparedBatch | None,
        total_rows: int,
        restore_anchor_ids: tuple[int, ...],
        *,
        expected_source_stage: tuple[str, int],
        expect_beta: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return `(stack, beta)` with `stack` shaped `(1, total_rows, hidden)`."""
        live_rows = sum(span.token_count for span in step.ordered_spans)
        pending = prepared.packed_state if prepared is not None else None
        anchor_buffers = self._anchor_topk_buffers
        if anchor_buffers is None:
            anchor_buffers = self._anchor_topk_buffers = self._resolve_anchor_topk_buffers()
        if pending is not None:
            if not isinstance(pending, GlmLoopBatchState):
                raise TypeError(f"Expected GlmLoopBatchState, got {type(pending).__name__}")
            assert prepared is not None
            if (
                pending.matches_spans(step.ordered_spans)
                and pending.source_stage == expected_source_stage
                and pending.stack.shape[1] == total_rows
                and (
                    not expect_beta
                    or (pending.beta is not None and pending.beta.shape[0] == total_rows)
                )
                and all(anchor in pending.anchor_ids for anchor in restore_anchor_ids)
            ):
                prepared.packed_state = None
                if live_rows < total_rows:
                    for anchor in restore_anchor_ids:
                        fill_empty_topk(anchor_buffers[anchor], live_rows, total_rows)
                return pending.stack, pending.beta
            prepared.unpack_state()

        hidden, beta = pop_and_pack_stage_states(
            step.states_by_request,
            step.ordered_spans,
            total_rows,
            anchor_buffers,
            restore_anchor_ids,
            expect_beta=expect_beta,
        )
        return hidden.unsqueeze(0), beta

    def _run_stage_op(
        self,
        step: LoopExecution,
        variant: tuple[Any, ...],
        fn: Any,
        stack: torch.Tensor,
        positions: torch.Tensor,
        *extra_inputs: torch.Tensor | None,
        stack_input_blocks: int,
        stack_output_blocks: int,
    ) -> tuple[torch.Tensor, bool]:
        step.graph_stack = None
        graphs = step.cudagraph_manager
        if graphs is not None and positions.ndim == 1:
            tokens = int(positions.shape[-1])
            mode = graphs.mode_for(step, tokens)
            if mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE) and tokens in graphs.sizes:
                output, used_graph = graphs.run(
                    variant,
                    step,
                    fn,
                    stack,
                    positions,
                    *extra_inputs,
                    mode=mode,
                    stack_input_blocks=stack_input_blocks,
                    stack_output_blocks=stack_output_blocks,
                    positions_index=1,
                )
                return output, used_graph
        return fn(stack, positions, *extra_inputs), False

    def _exec_prelude_ids(
        self,
        stack: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        self._reset_stage_transient_state()
        try:
            hidden_states, attn_in = self._embed_prelude(input_ids, None)
            start, end = self._stage_cfg.slot_range_for_op(LoopOp.PRELUDE)
            hidden_states, residual, mlp_reduced = run_stage_slots(
                self.layers, start, end, positions, hidden_states, attn_in
            )
            x0 = materialize_residual_stream(hidden_states, residual, mlp_reduced)
            stack[0].copy_(x0)
            return compute_glm_loop_damp_beta(self.loop_damp_gates[0], x0)
        finally:
            self._reset_stage_transient_state()

    def _exec_prelude_embeds(
        self,
        stack: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor,
    ) -> torch.Tensor:
        self._reset_stage_transient_state()
        try:
            hidden_states, attn_in = self._embed_prelude(None, inputs_embeds)
            start, end = self._stage_cfg.slot_range_for_op(LoopOp.PRELUDE)
            hidden_states, residual, mlp_reduced = run_stage_slots(
                self.layers, start, end, positions, hidden_states, attn_in
            )
            x0 = materialize_residual_stream(hidden_states, residual, mlp_reduced)
            stack[0].copy_(x0)
            return compute_glm_loop_damp_beta(self.loop_damp_gates[0], x0)
        finally:
            self._reset_stage_transient_state()

    def _exec_core(
        self,
        depth: int,
        has_next_beta: bool,
        stack: torch.Tensor,
        positions: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        self._reset_stage_transient_state()
        try:
            cycle_input = stack[0]
            start, end = self._stage_cfg.slot_range_for_op(LoopOp.CORE, depth)
            # First layer of a cycle mutates its residual input in place; retain `cycle_input`.
            hidden_states, residual, mlp_reduced = run_stage_slots(
                self.layers, start, end, positions, cycle_input.clone()
            )
            cycle_output = materialize_residual_stream(hidden_states, residual, mlp_reduced)
            x_next = commit_cycle_stream(cycle_input, cycle_output, beta)
            stack[0].copy_(x_next)
            if has_next_beta:
                return compute_glm_loop_damp_beta(self.loop_damp_gates[depth + 1], x_next)
            return stack[0]
        finally:
            self._reset_stage_transient_state()

    def _exec_coda(
        self,
        stack: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        self._reset_stage_transient_state()
        try:
            start, end = self._stage_cfg.slot_range_for_op(LoopOp.CODA)
            hidden_states, residual, mlp_reduced = run_stage_slots(
                self.layers, start, end, positions, stack[0]
            )
            return apply_final_norm(hidden_states, residual, mlp_reduced, self.norm)
        finally:
            self._reset_stage_transient_state()

    def _forward_prelude(
        self,
        step: LoopExecution,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        prepared: PreparedBatch | None,
    ) -> torch.Tensor:
        if prepared is not None:
            prepared.unpack_state()
        total_rows = int(positions.shape[-1])
        dtype = (
            inputs_embeds.dtype
            if inputs_embeds is not None
            else cast(torch.Tensor, self.embed_tokens.weight).dtype
        )
        stack = torch.empty(
            (1, total_rows, self.config.hidden_size), dtype=dtype, device=positions.device
        )
        if inputs_embeds is not None:
            beta0, used_graph = self._run_stage_op(
                step,
                ("prelude_embeds",),
                self._exec_prelude_embeds,
                stack,
                positions,
                inputs_embeds,
                stack_input_blocks=0,
                stack_output_blocks=1,
            )
        else:
            assert input_ids is not None
            beta0, used_graph = self._run_stage_op(
                step,
                ("prelude_ids",),
                self._exec_prelude_ids,
                stack,
                positions,
                input_ids,
                stack_input_blocks=0,
                stack_output_blocks=1,
            )
        out_stack = step.graph_stack if (used_graph and step.graph_stack is not None) else stack
        if step.is_dp_dummy:
            return out_stack[0]
        anchors = self._topk_plan.anchors_for_next_stage(LoopOp.PRELUDE, 0, self._stage_cfg.cycles)
        self._save_stage_state(
            step,
            prepared,
            out_stack,
            beta0,
            anchors,
            source_stage=(LoopOp.PRELUDE.value, 0),
            from_graph=used_graph,
        )
        return out_stack[0]

    def _forward_core(
        self,
        step: LoopExecution,
        positions: torch.Tensor,
        prepared: PreparedBatch | None,
    ) -> torch.Tensor:
        total_rows = int(positions.shape[-1])
        if step.is_dp_dummy:
            # Run the final loop cycle on idle DP ranks: it executes the exact same
            # shared MoE EP collectives (`slots 26..53`) as cycle 0 while skipping
            # all 7 DSA indexers and reading empty `-1` Top-K rows.
            depth = self._stage_cfg.cycles - 1
            restore_anchors = self._topk_plan.anchors_consumed_by_stage(LoopOp.CORE, depth)
            anchor_buffers = self._anchor_topk_buffers
            if anchor_buffers is None:
                anchor_buffers = self._anchor_topk_buffers = self._resolve_anchor_topk_buffers()
            for anchor in restore_anchors:
                fill_empty_topk(anchor_buffers[anchor], 0, total_rows)
            dtype = cast(torch.Tensor, self.embed_tokens.weight).dtype
            stack = torch.zeros(
                (1, total_rows, self.config.hidden_size), dtype=dtype, device=positions.device
            )
            dummy_beta = torch.zeros((total_rows, 1), dtype=dtype, device=positions.device)
            out, used_graph = self._run_stage_op(
                step,
                ("core", depth, False),
                partial(self._exec_core, depth, False),
                stack,
                positions,
                dummy_beta,
                stack_input_blocks=1,
                stack_output_blocks=1,
            )
            out_stack = step.graph_stack if (used_graph and step.graph_stack is not None) else stack
            return out_stack[0]

        depth = step.ordered_spans[0].depth
        if any(span.depth != depth for span in step.ordered_spans[1:]):
            raise ValueError("GLM-5.4 CORE execution group must have a uniform loop depth")
        restore_anchors = self._topk_plan.anchors_consumed_by_stage(LoopOp.CORE, depth)
        expected_source = (
            (LoopOp.PRELUDE.value, 0) if depth == 0 else (LoopOp.CORE.value, depth - 1)
        )
        stack, beta = self._restore_stage_state(
            step,
            prepared,
            total_rows,
            restore_anchors,
            expected_source_stage=expected_source,
            expect_beta=True,
        )
        if beta is None:
            raise ValueError("GLM-5.4 CORE stage requires saved beta damp gate state")

        has_next_beta = depth + 1 < self._stage_cfg.cycles
        out, used_graph = self._run_stage_op(
            step,
            ("core", depth, has_next_beta),
            partial(self._exec_core, depth, has_next_beta),
            stack,
            positions,
            beta,
            stack_input_blocks=1,
            stack_output_blocks=1,
        )
        out_stack = step.graph_stack if (used_graph and step.graph_stack is not None) else stack
        beta_next = out if has_next_beta else None
        next_anchors = self._topk_plan.anchors_for_next_stage(
            LoopOp.CORE, depth, self._stage_cfg.cycles
        )
        self._save_stage_state(
            step,
            prepared,
            out_stack,
            beta_next,
            next_anchors,
            source_stage=(LoopOp.CORE.value, depth),
            from_graph=used_graph,
        )
        return out_stack[0]

    def _forward_coda(
        self,
        step: LoopExecution,
        positions: torch.Tensor,
        prepared: PreparedBatch | None,
    ) -> torch.Tensor:
        total_rows = int(positions.shape[-1])
        restore_anchors = self._topk_plan.anchors_consumed_by_stage(LoopOp.CODA, 0)
        if step.is_dp_dummy:
            anchor_buffers = self._anchor_topk_buffers
            if anchor_buffers is None:
                anchor_buffers = self._anchor_topk_buffers = self._resolve_anchor_topk_buffers()
            for anchor in restore_anchors:
                fill_empty_topk(anchor_buffers[anchor], 0, total_rows)
            dtype = cast(torch.Tensor, self.embed_tokens.weight).dtype
            stack = torch.zeros(
                (1, total_rows, self.config.hidden_size), dtype=dtype, device=positions.device
            )
        else:
            stack, _ = self._restore_stage_state(
                step,
                prepared,
                total_rows,
                restore_anchors,
                expected_source_stage=(LoopOp.CORE.value, self._stage_cfg.cycles - 1),
                expect_beta=False,
            )
        out, _ = self._run_stage_op(
            step,
            ("coda",),
            self._exec_coda,
            stack,
            positions,
            stack_input_blocks=1,
            stack_output_blocks=0,
        )
        return out

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        step = loop_execution.get()
        if step is None:
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)

        self.validate_rlt_runtime()
        if intermediate_tensors is not None:
            raise ValueError(
                "vLLM-RLT GLM-5.4 stage execution does not accept pipeline intermediate_tensors"
            )
        if self.aux_hidden_state_layers:
            raise NotImplementedError(
                "vLLM-RLT GLM-5.4 stage execution does not yet support aux_hidden_state_layers"
            )
        if not getattr(self, "_next_norms_bound", False):
            self._bind_next_norms()

        prepared = step.prepared_batch
        if prepared is not None and not prepared.keep_model_state:
            if prepared.packed_state is not None:
                prepared.unpack_state()
            prepared = None

        self._reset_stage_transient_state()
        try:
            if step.op is LoopOp.PRELUDE:
                return self._forward_prelude(step, input_ids, positions, inputs_embeds, prepared)
            if step.op is LoopOp.CORE:
                return self._forward_core(step, positions, prepared)
            if step.op is LoopOp.CODA:
                return self._forward_coda(step, positions, prepared)
            raise ValueError(f"Unsupported GLM-5.4 loop operation {step.op!r}")
        finally:
            self._reset_stage_transient_state()


class LoopGlmForCausalLM(GlmLoopForCausalLM):
    """Text-only GLM-5.4 causal LM integrated with the vLLM-RLT loop scheduler."""

    model_cls = LoopGlmModel
    rlt_loop_ops = True

    def validate_rlt_runtime(self) -> None:
        self.model.validate_rlt_runtime()

    @classmethod
    def get_model_state_cls(cls) -> type[LoopGlmModelState]:
        return LoopGlmModelState


class LoopGlmForConditionalGeneration(GlmLoopForConditionalGeneration):
    """Multimodal GLM-5.4 wrapper delegating stage execution to `LoopGlmForCausalLM`."""

    rlt_loop_ops = True

    def validate_rlt_runtime(self) -> None:
        self.language_model.model.validate_rlt_runtime()

    @classmethod
    def get_model_state_cls(cls) -> type[LoopGlmModelState]:
        return LoopGlmModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | IntermediateTensors:
        step = loop_execution.get()
        if step is None:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )
