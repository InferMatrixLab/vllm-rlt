"""Ouro's recurrent layer execution on vLLM's dense model components."""

from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import unified_kv_cache_update
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.llama import LlamaDecoderLayer, LlamaForCausalLM
from vllm.platforms import current_platform
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from vllm_rlt.config import LoopRuntimeConfig, supports_packed_cross_depth_decode
from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.models.ouro.packed import OuroPackedDecode, _OuroGraphCapture, _OuroState
from vllm_rlt.worker.loop_execution import loop_execution, prepare_cached_attn_metadata

if TYPE_CHECKING:
    from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata

    from vllm_rlt.models.ouro.sparse import OuroSparseReferencePool


def _backfill_kv(layer, key, value):
    key = key.view(-1, layer.num_kv_heads, layer.head_size)
    value = value.view(-1, layer.num_kv_heads, layer.head_size_v)
    slots = get_forward_context().slot_mapping
    if isinstance(slots, dict):
        layer_slots = slots.get(layer.layer_name)
        if layer_slots is not None and key.shape[0] > layer_slots.shape[0]:
            n = layer_slots.shape[0]
            key = key[:n]
            value = value[:n]
    unified_kv_cache_update(key, value, layer.layer_name)


def _mask_slot_mapping(slot_mapping, active):
    """Share masked tensors across layer names attached to the same KV group."""
    by_tensor = {}
    result = {}
    for name, slots in slot_mapping.items():
        if id(slots) not in by_tensor:
            n = slots.shape[0]
            if active.shape[0] == n:
                mask = ~active
            elif active.shape[0] > n:
                mask = ~active[:n]
            else:
                padded_active = torch.zeros(n, dtype=torch.bool, device=slots.device)
                padded_active[: active.shape[0]] = active
                mask = ~padded_active
            by_tensor[id(slots)] = slots.masked_fill(mask, -1)
        result[name] = by_tensor[id(slots)]
    return result


class _OuroDecoderLayer(LlamaDecoderLayer):
    def __init__(self, vllm_config, prefix):
        super().__init__(vllm_config, prefix)
        config = vllm_config.model_config.hf_config
        self.input_layernorm_2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm_2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        owner = self.self_attn.attn
        self.pass_caches = nn.ModuleList(
            Attention(
                owner.num_heads,
                owner.head_size,
                self.self_attn.scaling,
                num_kv_heads=owner.num_kv_heads,
                cache_config=vllm_config.cache_config,
                per_layer_sliding_window=owner.sliding_window,
                attn_backend=owner.get_attn_backend(),
                prefix=f"{owner.layer_name}.pass{depth}",
            )
            for depth in range(1, config.total_ut_steps)
        )

    def _project_qkv(self, positions, hidden_states, residual):
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        attention = self.self_attn
        qkv, _ = attention.qkv_proj(hidden_states)
        query, key, value = qkv.split(
            [attention.q_size, attention.kv_size, attention.kv_size], dim=-1
        )
        query, key = attention.rotary_emb(positions, query, key)
        return query, key, value, residual

    def _apply_attention_output_and_mlp(self, attention_output, residual):
        projected, _ = self.self_attn.o_proj(attention_output)
        hidden_states, residual = self.post_attention_layernorm(
            self.input_layernorm_2(projected), residual
        )
        return self.post_attention_layernorm_2(self.mlp(hidden_states)), residual

    def _get_attention_for_depth(self, depth):
        return self.pass_caches[depth - 1] if depth else self.self_attn.attn

    def forward(self, positions, hidden_states, residual, depth, *, packed=None):
        if packed is not None:
            return self._forward_packed(positions, hidden_states, residual, *packed)
        query, key, value, residual = self._project_qkv(positions, hidden_states, residual)
        hidden_states, residual = self._apply_attention_output_and_mlp(
            self._get_attention_for_depth(depth)(query, key, value), residual
        )
        return hidden_states, residual, key, value

    def forward_sparse(self, positions, hidden_states, residual, depth, pool, index):
        from vllm_rlt.ops.ouro_sparse_attention import (
            pass2_capture_attention,
            sparse_paged_attention,
        )

        query, key, value, residual = self._project_qkv(positions, hidden_states, residual)
        attn = self._get_attention_for_depth(depth)
        meta = cast("TritonAttentionMetadata", get_forward_context().attn_metadata[attn.layer_name])
        scale = cast(float, self.self_attn.scaling)
        query = query.view(-1, attn.num_heads, attn.head_size)
        # This path replaces Attention.forward, including its single KV update.
        _backfill_kv(attn, key, value)
        ref = pool.layer(index, query.shape[0])
        args = (query, attn.kv_cache, meta.block_table, meta.seq_lens, ref, pool.workspace)
        if depth == 1:
            output = pass2_capture_attention(
                *args, ratio=pool.options.ouro_sparse_ratio, scale=scale
            )
        else:
            output = sparse_paged_attention(*args, scale=scale)
        return self._apply_attention_output_and_mlp(output.flatten(1), residual)

    def _forward_packed(self, positions, hidden_states, residual, view, metadata):
        query, key, value, residual = self._project_qkv(positions, hidden_states, residual)
        owner = self.self_attn.attn
        query = query.view(-1, owner.num_heads, owner.head_size)
        key_3d = key.view(-1, owner.num_kv_heads, owner.head_size)
        value_3d = value.view(-1, owner.num_kv_heads, owner.head_size_v)
        attention_output = torch.empty_like(query, memory_format=torch.contiguous_format)
        owner.impl.do_kv_cache_update(owner, key_3d, value_3d, view.cache, metadata.slot_mapping)
        owner.impl.forward(owner, query, key_3d, value_3d, view.cache, metadata, attention_output)
        return self._apply_attention_output_and_mlp(attention_output.flatten(1), residual)


class _OuroModelState(DefaultModelState):
    def create_loop_graph_capture(self, runner, *, has_prefill_shapes):
        return _OuroGraphCapture(
            runner,
            runner.get_model(),
            supports_packed_cross_depth_decode(
                self.vllm_config, getattr(runner, "kv_cache_config", None)
            ),
        )

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata=None,
    ):
        build_attn = super().prepare_attn
        return prepare_cached_attn_metadata(
            loop_execution.get(),
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
            build=lambda mode: build_attn(
                input_batch,
                mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                for_capture,
                ubatch_idx,
                model_specific_attn_metadata,
            ),
        )


class LoopOuroForCausalLM(LlamaForCausalLM):
    rlt_loop_ops = True
    rlt_core_samples = True
    rlt_core_fast_path = True
    sparse_pool: "OuroSparseReferencePool | None" = None

    @staticmethod
    def get_model_state_cls():
        if getattr(current_platform, "device_type", None) == "npu":
            from vllm_rlt.worker.npu_graph import LoopOuroAscendModelState

            return LoopOuroAscendModelState
        return _OuroModelState

    def __init__(self, *, vllm_config, prefix=""):
        config = vllm_config.model_config.hf_config
        if getattr(config, "rope_parameters", None) is None:
            config.rope_parameters = {"rope_type": "default", "rope_theta": config.rope_theta}
        super().__init__(vllm_config=vllm_config, prefix=prefix, layer_type=_OuroDecoderLayer)
        self.model.early_exit_gate = nn.Linear(config.hidden_size, 1)
        self.packed_decode = OuroPackedDecode(self, vllm_config.scheduler_config.max_num_seqs)
        if (vllm_config.additional_config or {}).get("rlt_ouro_sparse_mode", "off") != "off":
            from vllm_rlt.models.ouro.sparse import OuroSparseReferencePool

            options = LoopRuntimeConfig.from_additional_config(vllm_config.additional_config)
            self.sparse_pool = OuroSparseReferencePool.for_model(
                vllm_config, self.model.layers, options
            )
            self.rlt_release_state = self.sparse_pool.release

    def can_pack_decode(self, attn_groups=None) -> bool:
        return self.packed_decode.ready(attn_groups)

    def rlt_can_replay_decode_graph(self, step) -> bool:
        if step.op is not LoopOp.CORE or not step.spans:
            return False
        depth = step.spans[0].depth
        return all(
            span.depth == depth and not span.prefill and span.token_count == 1
            for span in step.spans
        )

    def _can_replay_ascend_graph(self, step, depth: int, batch_size: int) -> bool:
        graphs = step.cudagraph_manager
        return (
            graphs is not None
            and getattr(graphs.config, "lora_config", None) is None
            and hasattr(graphs, "replay_pass")
            and step.cudagraph_mode_override is CUDAGraphMode.FULL
            and graphs.has_graph(depth, batch_size)
            and self.rlt_can_replay_decode_graph(step)
        )

    def _run_pass_static(
        self, positions, hidden_states, depth, k_out=None, v_out=None, gate_out=None
    ):
        residual = None
        for layer_idx, layer in enumerate(self.model.layers):
            hidden_states, residual, key, value = layer(positions, hidden_states, residual, depth)
            if k_out is not None and v_out is not None:
                k_out[layer_idx].copy_(key)
                v_out[layer_idx].copy_(value)
        output, _ = self.model.norm(hidden_states, residual)
        if gate_out is not None:
            gate_out.copy_(self.model.early_exit_gate(output).float().sigmoid().squeeze(-1))
        return output

    def _run_depth0_static(self, input_ids, positions, k_out=None, v_out=None, gate_out=None):
        hidden_states = self.model.embed_input_ids(input_ids)
        return self._run_pass_static(positions, hidden_states, 0, k_out, v_out, gate_out)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        step = loop_execution.get()
        if step is None:
            hidden_states = (
                self.model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
            )
            for depth in range(self.config.total_ut_steps):
                hidden_states, _ = self._run_pass(positions, hidden_states, depth, capture_kv=False)
            return hidden_states

        if step.packed_core:
            return self.packed_decode.run(step, input_ids, positions)

        spans = step.ordered_spans
        if spans[0].depth == 0:
            return self._forward_core(step, input_ids, positions, None)

        # Track every pop until continuing rows have returned to the runner.
        # Packing, graph submission and saving outputs can all fail in between.
        packed_states = []
        try:
            if spans[0].depth == 1 and spans[0].verifies_block:
                for span in spans:
                    for pos in range(span.token_start, span.token_end):
                        packed_states.append(step.states_by_request[span.request_id].pop(pos))
            else:
                for span in spans:
                    packed_states.append(
                        step.states_by_request[span.request_id].pop(span.token_start)
                    )
            return self._forward_core(step, input_ids, positions, packed_states)
        except BaseException:
            if self.sparse_pool is not None:
                for state in packed_states:
                    self.sparse_pool.release(state)
            raise

    def _forward_core(self, step, input_ids, positions, packed_states):
        spans = step.ordered_spans
        depth = spans[0].depth
        batch_size = positions.numel()
        needs_exit_check = any(span.check_exit for span in spans)
        states = packed_states
        if depth == 1 and spans[0].verifies_block:
            # Pass 0 saved each position separately. Uniform blocks keep their first state.
            states = packed_states[:: spans[0].token_count]
        pool = self.sparse_pool
        stage = pool.prepare(step, states, batch_size) if pool is not None else 0
        # Only adaptive decode can later visit a depth skipped for this token.
        can_backfill = depth + 1 < self.config.total_ut_steps
        adaptive_kv = needs_exit_check and can_backfill
        if depth == 0:
            hidden_states = (
                None
                if self._can_replay_ascend_graph(step, 0, batch_size)
                else self.model.embed_input_ids(input_ids)
            )
        else:
            hidden_list = [
                self.packed_decode.slot_hidden_row(state.slot)
                if state.slot is not None
                else state.hidden_states
                for state in packed_states
            ]
            hidden_states = self._pack_hidden_states(hidden_list, batch_size)
        (hidden_states, kv), used_graph, gate_out = self._execute_pass(
            step,
            positions,
            hidden_states,
            depth,
            can_backfill=can_backfill,
            needs_kv_for_backfill=adaptive_kv,
            sparse_stage=stage,
        )
        if pool is not None and states is not None:
            pool.finish(spans, states, stage)
        if all(span.last_core for span in spans) and not adaptive_kv:
            return hidden_states

        counts = [span.token_count for span in spans]
        live_hidden = hidden_states[: sum(counts)]
        hidden_rows = live_hidden.split(counts)
        if states is None:
            states = [_OuroState(rows) for rows in hidden_rows]
        adaptive_exits = (
            self._adaptive_exits(spans, states, hidden_rows, live_hidden, gate_out=gate_out)
            if needs_exit_check
            else ()
        )
        finished = [span.last_core or span.request_id in adaptive_exits for span in spans]
        clone_continuing = used_graph
        if used_graph and not any(finished):
            # Every span continues; one copy isolates all saved rows from later replays.
            hidden_rows = live_hidden.clone().split(counts)
            clone_continuing = False
        for span, state, rows, terminal in zip(spans, states, hidden_rows, finished, strict=True):
            if terminal:
                if span.check_exit:
                    step.exit_depths[span.request_id] = depth
            else:
                state.hidden_states = rows.clone() if clone_continuing else rows
                state.slot = None
                step.states_by_request.setdefault(span.request_id, {})[span.token_start] = state
        if adaptive_kv:
            backfill = [
                terminal and span.check_exit for span, terminal in zip(spans, finished, strict=True)
            ]
            if any(backfill) and not self.packed_decode.try_same_depth_backfill(
                depth, backfill, counts
            ):
                graphs = step.cudagraph_manager
                if (
                    used_graph
                    and graphs is not None
                    and hasattr(graphs, "replay_backfill")
                    and graphs.has_backfill_graphs(depth, batch_size)
                    and self._replay_backfill_graph(graphs, depth, batch_size, backfill, counts)
                ):
                    return hidden_states
                if kv:
                    self._backfill(depth, kv, backfill, counts)
        return hidden_states

    @staticmethod
    def _pack_hidden_states(hidden_list: list[torch.Tensor], total_rows: int) -> torch.Tensor:
        first = hidden_list[0]
        if len(hidden_list) == 1 and first.shape[0] == total_rows:
            return first
        if len(hidden_list) == total_rows:
            return torch.cat(hidden_list)
        hidden_states = first.new_empty((total_rows, *first.shape[1:]))
        if len(hidden_list) == 1:
            live_rows = first.shape[0]
            hidden_states[:live_rows].copy_(first)
        else:
            live_rows = sum(tensor.shape[0] for tensor in hidden_list)
            torch.cat(hidden_list, out=hidden_states[:live_rows])
        if live_rows < total_rows:
            hidden_states[live_rows:].zero_()
        return hidden_states

    def _execute_pass(
        self,
        step,
        positions,
        hidden_states,
        depth,
        *,
        can_backfill,
        needs_kv_for_backfill,
        sparse_stage=0,
    ):
        batch_size = positions.numel()
        if self._can_replay_ascend_graph(step, depth, batch_size):
            graphs = step.cudagraph_manager
            output, k_out, v_out, gate_out = graphs.replay_pass(
                depth, batch_size, hidden_states, get_forward_context().attn_metadata
            )
            need_eager_kv = needs_kv_for_backfill and not (
                hasattr(graphs, "has_backfill_graphs")
                and graphs.has_backfill_graphs(depth, batch_size)
            )
            kv = (
                tuple(zip(k_out, v_out, strict=True))
                if need_eager_kv and k_out is not None and v_out is not None
                else ()
            )
            return (output, kv), True, gate_out

        graphs = step.cudagraph_manager
        mode = (
            graphs.mode_for(step)
            if graphs is not None
            and hasattr(graphs, "mode_for")
            and getattr(graphs.config, "lora_config", None) is None
            else CUDAGraphMode.NONE
        )
        if sparse_stage and mode is not CUDAGraphMode.FULL:
            return self._run_sparse_pass(positions, hidden_states, depth), False, None
        if mode is CUDAGraphMode.NONE or (
            mode is CUDAGraphMode.PIECEWISE and needs_kv_for_backfill
        ):
            return (
                self._run_pass(positions, hidden_states, depth, capture_kv=needs_kv_for_backfill),
                False,
                None,
            )

        # A decode graph can serve both exiting and continuing rows at the same depth.
        capture_kv = not sparse_stage and mode is CUDAGraphMode.FULL and can_backfill

        def run_pass(stack, pos):
            if sparse_stage:
                return self._run_sparse_pass(pos, stack[0], depth)
            return self._run_pass(
                pos,
                stack[0],
                depth,
                capture_kv=capture_kv if graphs.warming_up else needs_kv_for_backfill,
            )

        result, used_graph = graphs.run(
            (depth, False, sparse_stage) if sparse_stage else (depth, capture_kv),
            step,
            run_pass,
            hidden_states.unsqueeze(0),
            positions,
            mode=mode,
            stack_input_blocks=1,
            stack_output_blocks=0,
            positions_index=1,
        )
        return result, used_graph, None

    def _adaptive_exits(self, spans, states, hidden_rows, live_hidden=None, *, gate_out=None):
        checked = [
            (span, state, rows)
            for span, state, rows in zip(spans, states, hidden_rows, strict=True)
            if span.check_exit and not span.last_core
        ]
        if not checked:
            return set()
        if gate_out is not None:
            checked_indices = [
                idx for idx, span in enumerate(spans) if span.check_exit and not span.last_core
            ]
            hazards = gate_out[checked_indices]
        else:
            if (
                live_hidden is not None
                and len(checked) == len(spans)
                and live_hidden.shape[0] == len(spans)
            ):
                gate_input = live_hidden
            elif len(checked) == 1:
                gate_input = checked[0][2]
            else:
                gate_input = torch.cat([row for _, _, row in checked])
            hazards = self.model.early_exit_gate(gate_input).float().sigmoid().squeeze(-1)
        device = hazards.device
        survival = 1.0 - hazards
        if checked[0][0].depth > 0:
            # A preceding pass saved every checked row, either directly or in its MRv2 slot.
            previous = [
                state.survival_probability
                if state.slot is None
                else self.packed_decode.slot_survival(state.slot)
                for _, state, _ in checked
            ]
            survival = torch.stack(previous) * survival
        for (_, state, _), surv in zip(checked, survival.unbind(0), strict=True):
            state.survival_probability = surv
        if all(span.depth + 1 < span.min_loops for span, _, _ in checked):
            return set()
        first_threshold = checked[0][0].exit_threshold
        if all(span.exit_threshold == first_threshold for span, _, _ in checked):
            reached = (1.0 - survival) >= first_threshold
        else:
            thresholds = async_tensor_h2d(
                [span.exit_threshold for span, _, _ in checked],
                dtype=torch.float32,
                device=device,
            )
            reached = (1.0 - survival) >= thresholds
        return {
            span.request_id
            for (span, _, _), done in zip(checked, reached.tolist(), strict=True)
            if done and span.depth + 1 >= span.min_loops
        }

    @staticmethod
    def _replay_backfill_graph(graphs, depth, batch_size, backfill, counts) -> bool:
        slots = get_forward_context().slot_mapping
        if (
            not isinstance(slots, dict)
            or not slots
            or (src_slots := next(iter(slots.values()))[:batch_size]).shape[0] != batch_size
        ):
            return False
        rows = [
            terminal for terminal, count in zip(backfill, counts, strict=True) for _ in range(count)
        ]
        if all(rows) and len(rows) == batch_size:
            graphs.replay_backfill(depth, batch_size, src_slots, active=None)
        else:
            active = torch.as_tensor(
                rows + [False] * (batch_size - len(rows)),
                dtype=torch.bool,
                device=src_slots.device,
            )
            graphs.replay_backfill(depth, batch_size, src_slots, active=active)
        return True

    def _backfill(self, depth, kv, backfill, counts):
        context = get_forward_context()
        slots = context.slot_mapping
        try:
            rows = [
                terminal
                for terminal, count in zip(backfill, counts, strict=True)
                for _ in range(count)
            ]
            key_rows = kv[0][0].shape[0]
            if (not all(rows) or len(rows) < key_rows) and isinstance(slots, dict):
                active = torch.as_tensor(
                    rows + [False] * (key_rows - len(rows)), device=kv[0][0].device
                )
                context.slot_mapping = _mask_slot_mapping(slots, active)
            for layer, (key, value) in zip(self.model.layers, kv, strict=True):
                for cache in layer.pass_caches[depth:]:
                    _backfill_kv(cache, key, value)
        finally:
            context.slot_mapping = slots

    def _run_sparse_pass(self, positions, hidden_states, depth):
        residual = None
        for index, layer in enumerate(self.model.layers):
            hidden_states, residual = layer.forward_sparse(
                positions, hidden_states, residual, depth, self.sparse_pool, index
            )
        output, _ = self.model.norm(hidden_states, residual)
        return output, []

    def _run_pass(self, positions, hidden_states, depth, *, capture_kv):
        residual = None
        kv = []
        for layer in self.model.layers:
            hidden_states, residual, key, value = layer(positions, hidden_states, residual, depth)
            if capture_kv:
                kv.append((key, value))
        hidden_states, _ = self.model.norm(hidden_states, residual)
        return hidden_states, kv
