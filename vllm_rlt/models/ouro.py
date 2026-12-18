"""Ouro's recurrent layer execution on vLLM's dense model components."""

from collections import defaultdict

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

from vllm_rlt.config import supports_packed_cross_depth_decode
from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.models.ouro_packed import OuroPackedDecode, _OuroGraphCapture, _OuroState
from vllm_rlt.worker.loop_execution import loop_execution, prepare_cached_attn_metadata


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


def _iter_attn_metadata(attn_metadata):
    if isinstance(attn_metadata, dict):
        yield from attn_metadata.values()
    elif isinstance(attn_metadata, list):
        for item in attn_metadata:
            if isinstance(item, dict):
                yield from item.values()
            elif item is not None:
                yield item
    elif attn_metadata is not None:
        yield attn_metadata


def _collect_attn_metadata_slots(attn_metadata):
    originals = []
    for meta in _iter_attn_metadata(attn_metadata):
        slots = getattr(meta, "slot_mapping", None)
        if isinstance(slots, torch.Tensor):
            originals.append((meta, slots))
    return originals


def _mask_attn_metadata_slots(meta_originals, active):
    """Prepare masked per-metadata slot mappings for backends reading attn_metadata."""
    by_tensor = {}
    masked = []
    for meta, slots in meta_originals:
        if id(slots) not in by_tensor:
            by_tensor[id(slots)] = slots.masked_fill(~active[: slots.shape[0]], -1)
        masked.append((meta, by_tensor[id(slots)]))
    return masked


def _snapshot_unique_slot_tensors(ctx, num_real: int):
    """Snapshot unique underlying slot tensors by data_ptr (longest view wins)."""
    by_ptr: dict[int, torch.Tensor] = {}

    def _record(tensor):
        if isinstance(tensor, torch.Tensor) and tensor.shape[0] >= num_real:
            ptr = tensor.data_ptr()
            existing = by_ptr.get(ptr)
            if existing is None or tensor.shape[0] > existing.shape[0]:
                by_ptr[ptr] = tensor

    if isinstance(ctx.slot_mapping, dict):
        for slots in ctx.slot_mapping.values():
            _record(slots)
    for _, slots in _collect_attn_metadata_slots(ctx.attn_metadata):
        _record(slots)
    return [(tensor, tensor[:num_real].clone()) for tensor in by_ptr.values()]


def _clone_slot_mapping_dict(orig_slots):
    """Clone each unique tensor in a forward_context.slot_mapping dict."""
    by_id: dict[int, torch.Tensor] = {}
    cloned = {}
    for name, slots in orig_slots.items():
        if id(slots) not in by_id:
            by_id[id(slots)] = slots.clone()
        cloned[name] = by_id[id(slots)]
    return cloned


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

    def forward_mixed(self, positions, hidden_states, residual, groups, meta_originals=()):
        query, key, value, residual = self._project_qkv(positions, hidden_states, residual)
        attention = torch.empty_like(query)
        context = get_forward_context()
        original = context.slot_mapping
        try:
            for depth, rows, slots, masked_meta in groups:
                context.slot_mapping = slots
                for meta, masked_slots in masked_meta:
                    meta.slot_mapping = masked_slots
                output = self._get_attention_for_depth(depth)(query, key, value)
                attention.index_copy_(0, rows, output.index_select(0, rows))
        finally:
            context.slot_mapping = original
            for meta, orig_slots in meta_originals:
                meta.slot_mapping = orig_slots
        hidden_states, residual = self._apply_attention_output_and_mlp(attention, residual)
        return hidden_states, residual, key, value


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

    def can_pack_decode(self, attn_groups=None) -> bool:
        return self.packed_decode.ready(attn_groups)

    def rlt_can_replay_decode_graph(self, step) -> bool:
        if step.op is not LoopOp.CORE or not step.spans:
            return False
        first = step.spans[0]
        depth = first.depth
        fused_loops = first.fused_loops
        check_exit = first.check_exit
        return all(
            span.depth == depth
            and span.fused_loops == fused_loops
            and (fused_loops == 1 or span.check_exit == check_exit)
            and not span.prefill
            and span.token_count == 1
            for span in step.spans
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

    def _run_all_passes_static(self, input_ids, positions):
        hidden_states = self.model.embed_input_ids(input_ids)
        for depth in range(self.config.total_ut_steps):
            hidden_states = self._run_pass_static(positions, hidden_states, depth)
        return hidden_states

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
        if getattr(current_platform, "device_type", None) == "npu" and (
            any(span.fused_loops > 1 for span in spans)
            or any(span.depth != spans[0].depth for span in spans[1:])
            or step.cudagraph_manager is not None
        ):
            return self._forward_npu(step, input_ids, positions)
        first = spans[0]
        depth = first.depth
        needs_exit_check = any(span.check_exit for span in spans)
        states = None
        # Only adaptive decode can later visit a depth skipped for this token.
        can_backfill = depth + 1 < self.config.total_ut_steps
        adaptive_kv = needs_exit_check and can_backfill
        if depth == 0:
            hidden_states = self.model.embed_input_ids(input_ids)
        else:
            states = [
                step.states_by_request[span.request_id].pop(span.token_start) for span in spans
            ]
            hidden_list = [
                self.packed_decode.slot_hidden_row(state.slot)
                if state.slot is not None
                else state.hidden_states
                for state in states
            ]
            hidden_states = self._pack_hidden_states(hidden_list, positions.numel())
        (hidden_states, kv), used_graph = self._execute_pass(
            step,
            positions,
            hidden_states,
            depth,
            can_backfill=can_backfill,
            needs_kv_for_backfill=adaptive_kv,
        )
        if all(span.last_core for span in spans) and not adaptive_kv:
            return hidden_states

        counts = [span.token_count for span in spans]
        live_hidden = hidden_states[: sum(counts)]
        hidden_rows = live_hidden.split(counts)
        if states is None:
            states = [_OuroState(rows) for rows in hidden_rows]
        adaptive_exits = (
            self._adaptive_exits(spans, states, hidden_rows, live_hidden)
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
            if any(backfill):
                if not self.packed_decode.try_same_depth_backfill(depth, backfill, counts) and kv:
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
        self, step, positions, hidden_states, depth, *, can_backfill, needs_kv_for_backfill
    ):
        graphs = step.cudagraph_manager
        mode = (
            graphs.mode_for(step)
            if graphs is not None and getattr(graphs.config, "lora_config", None) is None
            else CUDAGraphMode.NONE
        )
        if mode is CUDAGraphMode.NONE or (
            mode is CUDAGraphMode.PIECEWISE and needs_kv_for_backfill
        ):
            return (
                self._run_pass(positions, hidden_states, depth, capture_kv=needs_kv_for_backfill),
                False,
            )

        # A decode graph can serve both exiting and continuing rows at the same depth.
        capture_kv = mode is CUDAGraphMode.FULL and can_backfill

        def run_pass(stack, pos):
            return self._run_pass(
                pos,
                stack[0],
                depth,
                capture_kv=capture_kv if graphs.warming_up else needs_kv_for_backfill,
            )

        return graphs.run(
            (depth, capture_kv),
            step,
            run_pass,
            hidden_states.unsqueeze(0),
            positions,
            mode=mode,
            stack_input_blocks=1,
            stack_output_blocks=0,
            positions_index=1,
        )

    def _adaptive_exits(self, spans, states, hidden_rows, live_hidden=None):
        checked = [
            (span, state, rows)
            for span, state, rows in zip(spans, states, hidden_rows, strict=True)
            if span.check_exit and not span.last_core
        ]
        if not checked:
            return set()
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

    def _backfill(self, depth, kv, backfill, counts):
        context = get_forward_context()
        slots = context.slot_mapping
        try:
            if not all(backfill):
                key = kv[0][0]
                rows = [
                    terminal
                    for terminal, count in zip(backfill, counts, strict=True)
                    for _ in range(count)
                ]
                active = torch.as_tensor(
                    rows + [False] * (key.shape[0] - len(rows)), device=key.device
                )
                context.slot_mapping = _mask_slot_mapping(slots, active)
            for layer, (key, value) in zip(self.model.layers, kv, strict=True):
                for cache in layer.pass_caches[depth:]:
                    _backfill_kv(cache, key, value)
        finally:
            context.slot_mapping = slots

    def _run_pass(self, positions, hidden_states, depth, *, capture_kv):
        residual = None
        kv = []
        for layer in self.model.layers:
            hidden_states, residual, key, value = layer(positions, hidden_states, residual, depth)
            if capture_kv:
                kv.append((key, value))
        hidden_states, _ = self.model.norm(hidden_states, residual)
        return hidden_states, kv

    def _forward_npu(self, step, input_ids, positions):
        spans = step.ordered_spans
        depth = spans[0].depth
        if all(span.depth == depth for span in spans[1:]):
            return self._forward_same_depth(step, input_ids, positions, depth)
        return self._forward_mixed(step, input_ids, positions)

    def _forward_same_depth(self, step, input_ids, positions, depth):
        spans = step.ordered_spans
        num_real = sum(span.token_count for span in spans)
        fused_loops = spans[0].fused_loops
        graphs = step.cudagraph_manager
        batch_size = positions.numel()
        if fused_loops > 1:
            assert depth == 0 and all(span.fused_loops == fused_loops for span in spans[1:])
            if any(span.check_exit for span in spans):
                assert all(span.check_exit for span in spans)
                return self._forward_adaptive_fused(
                    step, input_ids, positions, fused_loops, num_real, batch_size
                )
            if (
                graphs is not None
                and step.cudagraph_mode_override is CUDAGraphMode.FULL
                and fused_loops == self.config.total_ut_steps
                and hasattr(graphs, "has_fused_graph")
                and graphs.has_fused_graph(batch_size)
                and self.rlt_can_replay_decode_graph(step)
            ):
                return graphs.replay_fused(batch_size, get_forward_context().attn_metadata)
            use_reduced_graph = (
                graphs is not None
                and step.cudagraph_mode_override is CUDAGraphMode.FULL
                and hasattr(graphs, "has_graph")
                and hasattr(graphs, "replay_depth0")
                and all(graphs.has_graph(d, batch_size) for d in range(fused_loops))
                and self.rlt_can_replay_decode_graph(step)
            )
            if use_reduced_graph:
                ctx = get_forward_context()
                cur_resolved = None
                output, k_out, v_out, _ = graphs.replay_depth0(batch_size, ctx.attn_metadata)
                if hasattr(graphs, "resolve_tasks"):
                    cur_resolved = graphs.resolve_tasks(1, batch_size, ctx.attn_metadata)
                for d in range(1, fused_loops):
                    hidden_in = output[:num_real]
                    if cur_resolved is not None:
                        output, k_out, v_out, _ = graphs.replay(
                            d,
                            batch_size,
                            hidden_in,
                            ctx.attn_metadata,
                            resolved_tasks=cur_resolved,
                        )
                    else:
                        output, k_out, v_out, _ = graphs.replay(
                            d, batch_size, hidden_in, ctx.attn_metadata
                        )
                    cur_resolved = (
                        graphs.resolve_tasks(d + 1, batch_size, ctx.attn_metadata)
                        if d + 1 < fused_loops and hasattr(graphs, "resolve_tasks")
                        else None
                    )
                if fused_loops < self.config.total_ut_steps:
                    orig_slots = ctx.slot_mapping
                    if (
                        hasattr(graphs, "replay_backfill")
                        and graphs.has_backfill_graphs(fused_loops - 1, batch_size)
                        and isinstance(orig_slots, dict)
                        and orig_slots
                        and (first_slots := next(iter(orig_slots.values())))[:batch_size].shape[0]
                        == batch_size
                    ):
                        graphs.replay_backfill(
                            fused_loops - 1, batch_size, first_slots[:batch_size], active=None
                        )
                    elif k_out is not None and v_out is not None:
                        for target_depth in range(fused_loops, self.config.total_ut_steps):
                            cache_idx = target_depth - 1
                            for layer_idx, layer in enumerate(self.model.layers):
                                _backfill_kv(
                                    layer.pass_caches[cache_idx],
                                    k_out[layer_idx],
                                    v_out[layer_idx],
                                )
                return output
            hidden_states = self.model.embed_input_ids(input_ids[:num_real])
            kv_layers = ()
            for d in range(depth, depth + fused_loops):
                needs_kv = (
                    d == depth + fused_loops - 1
                    and depth + fused_loops < self.config.total_ut_steps
                )
                hidden_states, kv_layers = self._run_pass(
                    positions[:num_real], hidden_states, d, capture_kv=needs_kv
                )
            if depth + fused_loops < self.config.total_ut_steps and kv_layers:
                for target_depth in range(depth + fused_loops, self.config.total_ut_steps):
                    cache_idx = target_depth - 1
                    for layer, (key, value) in zip(self.model.layers, kv_layers, strict=True):
                        _backfill_kv(layer.pass_caches[cache_idx], key, value)
            return hidden_states

        ranges = []
        states = []
        missing_rows = []
        start = 0
        for span in spans:
            end = start + span.token_count
            ranges.append((start, end))
            stash = step.states_by_request.setdefault(span.request_id, {})
            state = stash.pop(span.token_start, None)
            states.append(state)
            if state is None:
                missing_rows.append((len(states) - 1, start, end))
            start = end

        use_graph = (
            graphs is not None
            and step.cudagraph_mode_override is CUDAGraphMode.FULL
            and hasattr(graphs, "has_graph")
            and graphs.has_graph(depth, batch_size)
            and self.rlt_can_replay_decode_graph(step)
        )
        use_depth0_graph = (
            use_graph
            and depth == 0
            and len(missing_rows) == len(spans)
            and hasattr(graphs, "replay_depth0")
        )
        if use_depth0_graph:
            states = [_OuroState(None) for _ in spans]
            hidden_states = None
        elif len(missing_rows) == len(spans):
            embedded = self.model.embed_input_ids(input_ids[:num_real])
            if len(spans) == 1:
                states[0] = _OuroState(embedded)
            else:
                for idx, s, e in missing_rows:
                    states[idx] = _OuroState(embedded[s:e])
            hidden_states = embedded
        elif not missing_rows:
            hidden_states = (
                states[0].hidden_states
                if len(states) == 1
                else torch.cat([state.hidden_states for state in states])
            )
        else:
            embedded = self.model.embed_input_ids(input_ids[:num_real])
            for idx, s, e in missing_rows:
                states[idx] = _OuroState(embedded[s:e])
            hidden_states = torch.cat([state.hidden_states for state in states])

        gate_out = None
        if use_depth0_graph:
            ctx = get_forward_context()
            output, k_out, v_out, gate_out = graphs.replay_depth0(batch_size, ctx.attn_metadata)
            kv_layers = (
                [(k_out[i], v_out[i]) for i in range(len(self.model.layers))]
                if k_out is not None and v_out is not None
                else ()
            )
        elif use_graph:
            ctx = get_forward_context()
            assert hidden_states is not None
            output, k_out, v_out, gate_out = graphs.replay(
                depth, batch_size, hidden_states, ctx.attn_metadata
            )
            kv_layers = (
                [(k_out[i], v_out[i]) for i in range(len(self.model.layers))]
                if k_out is not None and v_out is not None
                else ()
            )
        else:
            needs_kv = depth + 1 < self.config.total_ut_steps and any(
                not span.prefill and (span.last_core or span.check_exit) for span in spans
            )
            assert hidden_states is not None
            output, kv_layers = self._run_pass(
                positions[:num_real], hidden_states[:num_real], depth, capture_kv=needs_kv
            )

        checked = [
            (span, state, row_start)
            for span, state, (row_start, _) in zip(spans, states, ranges, strict=True)
            if span.check_exit and not span.last_core
        ]
        exit_ids = set()
        if checked:
            if gate_out is not None:
                hazards_all = gate_out[:num_real]
                hazard_slices = [
                    hazards_all[row_start : row_start + 1] for _, _, row_start in checked
                ]
            else:
                row_idx = torch.as_tensor(
                    [row_start for _, _, row_start in checked],
                    dtype=torch.long,
                    device=output.device,
                )
                checked_hidden = output[row_idx]
                hazards = self.model.early_exit_gate(checked_hidden).float().sigmoid().squeeze(-1)
                if hazards.ndim == 0:
                    hazards = hazards.unsqueeze(0)
                hazard_slices = [hazards[row : row + 1] for row in range(len(checked))]
            eligible = []
            for (span, state, _), pass_hazard in zip(checked, hazard_slices, strict=True):
                pass_survival_probability = 1.0 - pass_hazard
                state.survival_probability = (
                    pass_survival_probability
                    if state.survival_probability is None
                    else state.survival_probability * pass_survival_probability
                )
                if span.depth + 1 >= span.min_loops:
                    eligible.append((span, 1.0 - state.survival_probability >= span.exit_threshold))
            if eligible:
                exit_ids.update(
                    span.request_id
                    for (span, _), reached in zip(
                        eligible, torch.cat([cond for _, cond in eligible]).tolist(), strict=True
                    )
                    if reached
                )

        backfill_rows = []
        continuing = []
        for span, state, (row_start, row_end) in zip(spans, states, ranges, strict=True):
            if span.last_core or span.request_id in exit_ids:
                if span.check_exit:
                    step.exit_depths[span.request_id] = span.depth
                if not span.prefill and depth + 1 < self.config.total_ut_steps:
                    backfill_rows.extend(range(row_start, row_end))
            else:
                continuing.append((span, state, row_start, row_end))

        if continuing:
            # Copy once so subsequent graph replays at this bucket cannot overwrite stashed states.
            saved = output[:num_real].clone() if use_graph else output[:num_real]
            for span, state, row_start, row_end in continuing:
                state.hidden_states = saved[row_start:row_end]
                step.states_by_request[span.request_id][span.token_start] = state

        if backfill_rows:
            ctx = get_forward_context()
            orig_slots = ctx.slot_mapping
            if (
                use_graph
                and hasattr(graphs, "replay_backfill")
                and graphs.has_backfill_graphs(depth, batch_size)
                and isinstance(orig_slots, dict)
                and orig_slots
                and (src_slots := next(iter(orig_slots.values()))[:batch_size]).shape[0]
                == batch_size
            ):
                if len(backfill_rows) == num_real:
                    graphs.replay_backfill(depth, batch_size, src_slots, active=None)
                else:
                    active = torch.zeros(batch_size, dtype=torch.bool, device=output.device)
                    active.index_fill_(
                        0,
                        torch.as_tensor(backfill_rows, dtype=torch.long, device=output.device),
                        True,
                    )
                    graphs.replay_backfill(depth, batch_size, src_slots, active=active)
            else:
                need_mask = len(backfill_rows) < num_real and isinstance(orig_slots, dict)
                try:
                    if need_mask:
                        active = torch.zeros(
                            output.shape[0], dtype=torch.bool, device=output.device
                        )
                        active.index_fill_(
                            0,
                            torch.as_tensor(backfill_rows, dtype=torch.long, device=output.device),
                            True,
                        )
                        ctx.slot_mapping = _mask_slot_mapping(orig_slots, active)
                    for target_depth in range(depth + 1, self.config.total_ut_steps):
                        cache_idx = target_depth - 1
                        for layer, (key, value) in zip(self.model.layers, kv_layers, strict=True):
                            _backfill_kv(layer.pass_caches[cache_idx], key, value)
                finally:
                    if need_mask:
                        ctx.slot_mapping = orig_slots

        return output

    def _forward_adaptive_fused(
        self, step, input_ids, positions, fused_loops: int, num_real: int, batch_size: int
    ):
        spans = step.ordered_spans
        graphs = step.cudagraph_manager
        total_ut_steps = self.config.total_ut_steps
        device = positions.device
        use_graph = (
            graphs is not None
            and step.cudagraph_mode_override is CUDAGraphMode.FULL
            and hasattr(graphs, "has_graph")
            and hasattr(graphs, "replay_depth0")
            and all(graphs.has_graph(d, batch_size) for d in range(fused_loops))
            and self.rlt_can_replay_decode_graph(step)
        )

        thresholds_vals = [float(span.exit_threshold) for span in spans]
        min_loops_vals = [int(span.min_loops) for span in spans]
        min_min_loops = min(min_loops_vals)
        uniform_thresh = all(t == thresholds_vals[0] for t in thresholds_vals)
        uniform_min_loops = all(m == min_min_loops for m in min_loops_vals)
        thresholds: float | torch.Tensor = (
            thresholds_vals[0]
            if uniform_thresh
            else torch.tensor(thresholds_vals, dtype=torch.float32, device=device)
        )
        min_loops_t = (
            None
            if uniform_min_loops
            else torch.tensor(min_loops_vals, dtype=torch.long, device=device)
        )

        ctx = get_forward_context()
        orig_slots = ctx.slot_mapping
        has_slot_dict = isinstance(orig_slots, dict) and bool(orig_slots)
        orig_backfill_slots = None
        orig_slots_backup = None
        if has_slot_dict:
            if (
                use_graph
                and (first_slots := next(iter(orig_slots.values())))[:batch_size].shape[0]
                == batch_size
            ):
                orig_backfill_slots = first_slots[:batch_size].clone()
            all_backfill_graphs = (
                use_graph
                and orig_backfill_slots is not None
                and hasattr(graphs, "replay_backfill")
                and all(
                    graphs.has_backfill_graphs(d, batch_size)
                    for d in range(min(fused_loops, total_ut_steps - 1))
                )
            )
            if not all_backfill_graphs:
                orig_slots_backup = _clone_slot_mapping_dict(orig_slots)

        def _do_backfill(
            d: int,
            exited_mask: torch.Tensor,
            all_real_exited: bool,
            kv_layers,
            k_out: tuple[torch.Tensor, ...] | torch.Tensor | None = None,
            v_out: tuple[torch.Tensor, ...] | torch.Tensor | None = None,
        ) -> None:
            if d + 1 >= total_ut_steps:
                return
            if (
                use_graph
                and orig_backfill_slots is not None
                and hasattr(graphs, "replay_backfill")
                and graphs.has_backfill_graphs(d, batch_size)
            ):
                if all_real_exited:
                    graphs.replay_backfill(d, batch_size, orig_backfill_slots, active=None)
                else:
                    active_full = torch.zeros(batch_size, dtype=torch.bool, device=device)
                    active_full[:num_real] = exited_mask
                    graphs.replay_backfill(d, batch_size, orig_backfill_slots, active=active_full)
                return
            if orig_slots_backup is None:
                return
            if use_graph:
                # Forward used a graph, but this backfill must run eagerly.
                if k_out is None or v_out is None:
                    return
                kv_layers = tuple(zip(k_out, v_out, strict=True))
            if not kv_layers:
                return
            saved_ctx_slots = ctx.slot_mapping
            try:
                if all_real_exited and all(
                    t.shape[0] == num_real for t in orig_slots_backup.values()
                ):
                    ctx.slot_mapping = orig_slots_backup
                else:
                    ctx.slot_mapping = _mask_slot_mapping(orig_slots_backup, exited_mask)
                for target_depth in range(d + 1, total_ut_steps):
                    cache_idx = target_depth - 1
                    for layer, (key, value) in zip(self.model.layers, kv_layers, strict=True):
                        _backfill_kv(layer.pass_caches[cache_idx], key, value)
            finally:
                ctx.slot_mapping = saved_ctx_slots

        surviving = torch.ones(num_real, dtype=torch.bool, device=device)
        survival = None
        final_output = None
        hidden_states = None
        num_alive = num_real
        ever_exited = False
        saved_slots = None
        cur_resolved = None

        try:
            for d in range(fused_loops):
                if ever_exited:
                    if saved_slots is None:
                        saved_slots = _snapshot_unique_slot_tensors(ctx, num_real)
                    inactive = ~surviving
                    for slot_tensor, _ in saved_slots:
                        slot_tensor[:num_real].masked_fill_(inactive, -1)

                gate_out = None
                kv_layers = ()
                k_out = v_out = None
                if use_graph:
                    if d == 0:
                        output, k_out, v_out, gate_out = graphs.replay_depth0(
                            batch_size, ctx.attn_metadata
                        )
                    else:
                        assert hidden_states is not None
                        if cur_resolved is not None:
                            output, k_out, v_out, gate_out = graphs.replay(
                                d,
                                batch_size,
                                hidden_states,
                                ctx.attn_metadata,
                                resolved_tasks=cur_resolved,
                            )
                        else:
                            output, k_out, v_out, gate_out = graphs.replay(
                                d, batch_size, hidden_states, ctx.attn_metadata
                            )
                    cur_resolved = (
                        graphs.resolve_tasks(d + 1, batch_size, ctx.attn_metadata)
                        if d + 1 < fused_loops and hasattr(graphs, "resolve_tasks")
                        else None
                    )
                else:
                    if d == 0:
                        hidden_states = self.model.embed_input_ids(input_ids[:num_real])
                    assert hidden_states is not None
                    needs_kv = (
                        d == fused_loops - 1 or d + 1 >= min_min_loops
                    ) and d + 1 < total_ut_steps
                    output, kv_layers = self._run_pass(
                        positions[:num_real], hidden_states, d, capture_kv=needs_kv
                    )

                if d == fused_loops - 1:
                    for span in spans:
                        if span.request_id not in step.exit_depths:
                            step.exit_depths[span.request_id] = d
                    if final_output is None:
                        final_output = output
                    else:
                        final_output[:num_real] = torch.where(
                            surviving.unsqueeze(-1), output[:num_real], final_output[:num_real]
                        )
                    _do_backfill(d, surviving, not ever_exited, kv_layers, k_out, v_out)
                    break

                if gate_out is not None:
                    hazards = gate_out[:num_real]
                else:
                    hazards = (
                        self.model.early_exit_gate(output[:num_real]).float().sigmoid().squeeze(-1)
                    )
                    if hazards.ndim == 0:
                        hazards = hazards.unsqueeze(0)
                pass_survival = 1.0 - hazards
                survival = pass_survival if survival is None else survival * pass_survival
                if d + 1 < min_min_loops:
                    hidden_states = output[:num_real]
                    continue

                reached = (1.0 - survival) >= thresholds
                if min_loops_t is not None:
                    reached = reached & ((d + 1) >= min_loops_t)
                newly_exited = surviving & reached

                exited_flags = newly_exited.tolist()
                exited_count = 0
                for idx, flag in enumerate(exited_flags):
                    if flag:
                        step.exit_depths[spans[idx].request_id] = d
                        exited_count += 1

                if exited_count:
                    num_alive -= exited_count
                    all_real_exited = (not ever_exited) and num_alive == 0
                    ever_exited = True
                    _do_backfill(d, newly_exited, all_real_exited, kv_layers, k_out, v_out)
                    if all_real_exited:
                        final_output = output
                        break
                    if final_output is None:
                        final_output = output.clone()
                    else:
                        final_output[:num_real] = torch.where(
                            newly_exited.unsqueeze(-1),
                            output[:num_real],
                            final_output[:num_real],
                        )
                    if num_alive == 0:
                        break
                    surviving = surviving & ~newly_exited

                hidden_states = output[:num_real]
        finally:
            if saved_slots is not None:
                for slot_tensor, backup in saved_slots:
                    slot_tensor[:num_real].copy_(backup)

        assert final_output is not None
        return final_output

    def _forward_mixed(self, step, input_ids, positions):
        ctx = get_forward_context()
        slots = ctx.slot_mapping
        assert isinstance(slots, dict)
        size = positions.numel()
        embedded = self.model.embed_input_ids(input_ids)
        states, ranges, by_depth = [], [], defaultdict(list)
        start = 0
        for span in step.ordered_spans:
            end = start + span.token_count
            stash = step.states_by_request.setdefault(span.request_id, {})
            state = stash.pop(span.token_start, None) or _OuroState(embedded[start:end])
            states.append(state)
            ranges.append((start, end))
            by_depth[span.depth].extend(range(start, end))
            start = end

        meta_originals = _collect_attn_metadata_slots(ctx.attn_metadata)

        def build_slots(row_ids):
            rows = torch.as_tensor(row_ids, device=positions.device)
            active = torch.zeros(size, dtype=torch.bool, device=positions.device)
            active.index_fill_(0, rows, True)
            return (
                rows,
                _mask_slot_mapping(slots, active),
                _mask_attn_metadata_slots(meta_originals, active),
            )

        groups = [(depth, *build_slots(rows)) for depth, rows in by_depth.items()]
        hidden_states = torch.cat([state.hidden_states for state in states])
        residual = None
        kv = []
        for layer in self.model.layers:
            hidden_states, residual, key, value = layer.forward_mixed(
                positions, hidden_states, residual, groups, meta_originals
            )
            kv.append((key, value))
        hidden_states, _ = self.model.norm(hidden_states, residual)

        checked = [
            (span, state, start)
            for span, state, (start, _) in zip(step.ordered_spans, states, ranges, strict=True)
            if span.check_exit and not span.last_core
        ]
        exit_ids = set()
        if checked:
            hazards = self.model.early_exit_gate(hidden_states).float().sigmoid().squeeze(-1)
            results = []
            for span, state, start in checked:
                pass_survival_probability = 1.0 - hazards[start : start + 1]
                state.survival_probability = (
                    pass_survival_probability
                    if state.survival_probability is None
                    else state.survival_probability * pass_survival_probability
                )
                results.append(
                    (1.0 - state.survival_probability >= span.exit_threshold)
                    & (span.depth + 1 >= span.min_loops)
                )
            exit_ids.update(
                span.request_id
                for (span, _, _), reached in zip(checked, torch.cat(results).tolist(), strict=True)
                if reached
            )

        backfill = defaultdict(list)
        for span, state, (start, end) in zip(step.ordered_spans, states, ranges, strict=True):
            if span.last_core or span.request_id in exit_ids:
                if span.check_exit:
                    step.exit_depths[span.request_id] = span.depth
                if not span.prefill:
                    for depth in range(span.depth + 1, self.config.total_ut_steps):
                        backfill[depth].extend(range(start, end))
            else:
                state.hidden_states = hidden_states[start:end].clone()
                step.states_by_request[span.request_id][span.token_start] = state
        try:
            for depth, row_ids in backfill.items():
                _, ctx.slot_mapping, _ = build_slots(row_ids)
                for layer, (key, value) in zip(self.model.layers, kv, strict=True):
                    _backfill_kv(layer._get_attention_for_depth(depth), key, value)
        finally:
            ctx.slot_mapping = slots
        return hidden_states
