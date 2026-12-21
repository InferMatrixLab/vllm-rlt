# SPDX-License-Identifier: Apache-2.0
"""Nanbeige fixed-loop recurrent execution on vLLM's dense model components.

Nanbeige runs a fixed number of recurrent passes over one physical stack of
decoder layers. The checkpoint keeps a single set of projections per layer
that every pass shares, while each pass maintains its own KV history: pass 0
uses the layer's primary attention and deeper passes use the per-depth
``pass_caches`` attention modules, so vLLM's name-keyed KV binding gives each
depth a distinct cache group. The final norm runs at the end of every pass
unless the checkpoint sets ``skip_loop_final_norm``.
"""

from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.models.llama import LlamaDecoderLayer, LlamaForCausalLM

from vllm_rlt.worker.loop_execution import loop_execution


def _mask_slot_mapping(slot_mapping, active):
    """Share masked tensors across layer names attached to the same KV group."""
    by_tensor = {}
    result = {}
    for name, slots in slot_mapping.items():
        if id(slots) not in by_tensor:
            by_tensor[id(slots)] = slots.masked_fill(~active, -1)
        result[name] = by_tensor[id(slots)]
    return result


class _NanbeigeDecoderLayer(LlamaDecoderLayer):
    """One physical Nanbeige layer; weights are shared across loop passes."""

    def __init__(self, vllm_config, prefix):
        super().__init__(vllm_config, prefix)
        config = vllm_config.model_config.hf_config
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
            for depth in range(1, max(config.num_loops, 1))
        )

    def _project_qkv(self, positions, hidden_states):
        attention = self.self_attn
        normalized = self.input_layernorm(hidden_states)
        qkv, _ = attention.qkv_proj(normalized)
        query, key, value = qkv.split(
            [attention.q_size, attention.kv_size, attention.kv_size], dim=-1
        )
        query, key = attention.rotary_emb(positions, query, key)
        return query, key, value

    def _apply_attention_output_and_mlp(self, hidden_states, attention_output):
        projected, _ = self.self_attn.o_proj(attention_output)
        hidden_states = hidden_states + projected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        return residual + self.mlp(hidden_states)

    def _get_attention_for_depth(self, depth):
        return self.pass_caches[depth - 1] if depth else self.self_attn.attn

    def forward(self, positions, hidden_states, depth):
        query, key, value = self._project_qkv(positions, hidden_states)
        attention_output = self._get_attention_for_depth(depth)(query, key, value)
        return self._apply_attention_output_and_mlp(hidden_states, attention_output)

    def forward_mixed(self, positions, hidden_states, groups):
        query, key, value = self._project_qkv(positions, hidden_states)
        attention = torch.empty_like(query)
        context = get_forward_context()
        original = context.slot_mapping
        try:
            for depth, rows, slots in groups:
                context.slot_mapping = slots
                output = self._get_attention_for_depth(depth)(query, key, value)
                attention.index_copy_(0, rows, output.index_select(0, rows))
        finally:
            context.slot_mapping = original
        return self._apply_attention_output_and_mlp(hidden_states, attention)


@dataclass(slots=True)
class _NanbeigeState:
    hidden_states: torch.Tensor


class LoopNanbeigeForCausalLM(LlamaForCausalLM):
    """Fixed-loop Nanbeige matching the vllm-rlt execution contract."""

    rlt_loop_ops = True
    rlt_core_samples = True

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix, layer_type=_NanbeigeDecoderLayer)
        self.num_loops = max(
            getattr(vllm_config.model_config.hf_config, "num_loops", 1), 1
        )
        self.skip_loop_final_norm = bool(
            getattr(vllm_config.model_config.hf_config, "skip_loop_final_norm", False)
        )

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        step = loop_execution.get()
        if step is None:
            # Plain engine path (warmup, profiling, or a stock scheduler): run
            # every pass for the whole batch, exactly like the checkpoint.
            hidden_states = (
                self.model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
            )
            for depth in range(self.num_loops):
                hidden_states = self._run_pass(positions, hidden_states, depth)
            return hidden_states

        if len(step.ordered_spans) > 1:
            return self._forward_mixed(step, input_ids, positions)

        (span,) = step.ordered_spans
        states = step.states_by_request.setdefault(span.request_id, {})
        state = states.pop(span.token_start, None)
        if state is None:
            state = _NanbeigeState(self.model.embed_input_ids(input_ids))
        hidden_states = self._run_pass(positions, state.hidden_states, span.depth)
        if not span.last_core:
            # Hand the pass output to the next depth of the same request.
            state.hidden_states = hidden_states
            states[span.token_start] = state
        return hidden_states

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
            state = stash.pop(span.token_start, None) or _NanbeigeState(embedded[start:end])
            states.append(state)
            ranges.append((start, end))
            by_depth[span.depth].extend(range(start, end))
            start = end

        def build_slots(row_ids):
            rows = torch.as_tensor(row_ids, device=positions.device)
            active = torch.zeros(size, dtype=torch.bool, device=positions.device)
            active.index_fill_(0, rows, True)
            return rows, _mask_slot_mapping(slots, active)

        groups = [(depth, *build_slots(rows)) for depth, rows in by_depth.items()]
        hidden_states = torch.cat([state.hidden_states for state in states])
        for layer in self.model.layers:
            hidden_states = layer.forward_mixed(positions, hidden_states, groups)
        hidden_states = self._finish_pass(hidden_states)

        for span, state, (start, end) in zip(step.ordered_spans, states, ranges, strict=True):
            if not span.last_core:
                state.hidden_states = hidden_states[start:end].clone()
                step.states_by_request[span.request_id][span.token_start] = state
        return hidden_states

    def _run_pass(self, positions, hidden_states, depth):
        for layer in self.model.layers:
            hidden_states = layer(positions, hidden_states, depth)
        return self._finish_pass(hidden_states)

    def _finish_pass(self, hidden_states):
        return hidden_states if self.skip_loop_final_norm else self.model.norm(hidden_states)
