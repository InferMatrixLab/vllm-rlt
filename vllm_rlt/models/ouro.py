"""Ouro's recurrent layer execution on vLLM's dense model components."""

from dataclasses import dataclass

import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import unified_kv_cache_update
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.llama import LlamaDecoderLayer, LlamaForCausalLM

from vllm_rlt.worker.loop_execution import loop_execution


def _backfill_kv(layer, key, value):
    key = key.view(-1, layer.num_kv_heads, layer.head_size)
    value = value.view(-1, layer.num_kv_heads, layer.head_size_v)
    unified_kv_cache_update(key, value, layer.layer_name)


def _mask_slot_mapping(slot_mapping, active):
    """Share masked tensors across layer names attached to the same KV group."""
    by_tensor = {}
    result = {}
    for name, slots in slot_mapping.items():
        if id(slots) not in by_tensor:
            by_tensor[id(slots)] = slots.masked_fill(~active, -1)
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

    def forward(self, positions, hidden_states, residual, depth):
        query, key, value, residual = self._project_qkv(positions, hidden_states, residual)
        hidden_states, residual = self._apply_attention_output_and_mlp(
            self._get_attention_for_depth(depth)(query, key, value), residual
        )
        return hidden_states, residual, key, value


@dataclass(slots=True)
class _OuroState:
    hidden_states: torch.Tensor
    survival_probability: torch.Tensor | None = None


class LoopOuroForCausalLM(LlamaForCausalLM):
    rlt_loop_ops = True
    rlt_core_samples = True
    rlt_core_fast_path = True

    def __init__(self, *, vllm_config, prefix=""):
        config = vllm_config.model_config.hf_config
        if getattr(config, "rope_parameters", None) is None:
            config.rope_parameters = {"rope_type": "default", "rope_theta": config.rope_theta}
        super().__init__(vllm_config=vllm_config, prefix=prefix, layer_type=_OuroDecoderLayer)
        self.model.early_exit_gate = nn.Linear(config.hidden_size, 1)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        step = loop_execution.get()
        if step is None:
            hidden_states = (
                self.model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
            )
            for depth in range(self.config.total_ut_steps):
                hidden_states, _ = self._run_pass(positions, hidden_states, depth, capture_kv=False)
            return hidden_states

        spans = step.ordered_spans
        first = spans[0]
        depth = first.depth
        needs_exit_check = any(span.check_exit for span in spans)
        states = None
        # Only adaptive decode can later visit a depth skipped for this token.
        # The scheduler publishes only the full-depth prompt to the prefix cache.
        adaptive_kv = needs_exit_check and depth + 1 < self.config.total_ut_steps
        if depth == 0:
            hidden_states = self.model.embed_input_ids(input_ids)
        else:
            states = [
                step.states_by_request[span.request_id].pop(span.token_start) for span in spans
            ]
            hidden_states = (
                states[0].hidden_states
                if len(states) == 1
                else torch.cat([state.hidden_states for state in states])
            )
        hidden_states, kv = self._run_pass(positions, hidden_states, depth, capture_kv=adaptive_kv)
        if not needs_exit_check and all(span.last_core for span in spans):
            return hidden_states

        counts = [span.token_count for span in spans]
        hidden_rows = hidden_states.split(counts)
        if states is None:
            states = [_OuroState(rows) for rows in hidden_rows]
        adaptive_exits = (
            self._adaptive_exits(spans, states, hidden_rows) if needs_exit_check else ()
        )
        finished = [span.last_core or span.request_id in adaptive_exits for span in spans]
        for span, state, rows, terminal in zip(spans, states, hidden_rows, finished, strict=True):
            if terminal:
                if span.check_exit:
                    step.exit_depths[span.request_id] = depth
            else:
                state.hidden_states = rows
                step.states_by_request.setdefault(span.request_id, {})[span.token_start] = state
        if kv and adaptive_kv:
            backfill = [
                terminal and span.check_exit for span, terminal in zip(spans, finished, strict=True)
            ]
            if any(backfill):
                self._backfill(depth, kv, backfill, counts)
        return hidden_states

    def _adaptive_exits(self, spans, states, hidden_rows):
        checked = [
            (span, state, rows)
            for span, state, rows in zip(spans, states, hidden_rows, strict=True)
            if span.check_exit and not span.last_core
        ]
        if not checked:
            return set()
        gate_input = (
            checked[0][2] if len(checked) == 1 else torch.cat([row for _, _, row in checked])
        )
        hazards = self.model.early_exit_gate(gate_input).float().sigmoid().squeeze(-1)
        reached = []
        for (span, state, _), hazard in zip(checked, hazards, strict=True):
            survival = 1.0 - hazard
            if state.survival_probability is not None:
                survival = state.survival_probability * survival
            state.survival_probability = survival
            reached.append(
                (1.0 - survival >= span.exit_threshold) & (span.depth + 1 >= span.min_loops)
            )
        return {
            span.request_id
            for (span, _, _), done in zip(checked, torch.stack(reached).tolist(), strict=True)
            if done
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
                active = torch.as_tensor(rows, device=key.device)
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
