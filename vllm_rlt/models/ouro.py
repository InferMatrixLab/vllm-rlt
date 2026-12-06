"""Ouro's recurrent layer execution on vLLM's dense model components."""

from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import unified_kv_cache_update
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.llama import LlamaDecoderLayer, LlamaForCausalLM
from vllm.model_executor.models.utils import extract_layer_index
from vllm.platforms import current_platform

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.ops._extension import try_load_extension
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
        if (
            vllm_config.quant_config is None
            and current_platform.is_cuda()
            and vllm_config.device_config.device_type == "cuda"
            and vllm_config.model_config.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and try_load_extension()
        ):
            from vllm_rlt.ops.silu_and_mul import RltSiluAndMul

            self.mlp.act_fn = RltSiluAndMul()
        self.input_layernorm_2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm_2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        owner = self.self_attn.attn
        if LoopRuntimeConfig.from_additional_config(vllm_config.additional_config).packed_kv:
            from vllm_rlt.models.ouro_kv import PackedOuroAttention

            del vllm_config.compilation_config.static_forward_context[owner.layer_name]
            self.self_attn.attn = PackedOuroAttention(
                owner, vllm_config.cache_config, extract_layer_index(prefix)
            )
            self.pass_caches = nn.ModuleList()
            return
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
        hidden_states = hidden_states + self.input_layernorm_2(projected)
        return hidden_states + self.post_attention_layernorm_2(
            self.mlp(self.post_attention_layernorm(hidden_states))
        )

    def _get_attention_for_depth(self, depth):
        return (
            self.pass_caches[depth - 1] if depth and len(self.pass_caches) else self.self_attn.attn
        )

    def forward(self, positions, hidden_states, depth):
        query, key, value = self._project_qkv(positions, hidden_states)
        hidden_states = self._apply_attention_output_and_mlp(
            hidden_states, self._get_attention_for_depth(depth)(query, key, value)
        )
        return hidden_states, key, value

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
        return self._apply_attention_output_and_mlp(hidden_states, attention), key, value


@dataclass(slots=True)
class _OuroState:
    hidden_states: torch.Tensor
    survival_probability: torch.Tensor | None = None


class LoopOuroForCausalLM(LlamaForCausalLM):
    rlt_loop_ops = True
    rlt_core_samples = True

    def __init__(self, *, vllm_config, prefix=""):
        options = LoopRuntimeConfig.from_additional_config(vllm_config.additional_config)
        self._packed_kv_enabled = options.packed_kv
        self._packed_kv = None
        # Packed attention reads one depth for every span in a forward.
        self.rlt_core_depth_groups = options.packed_kv
        if options.packed_kv:
            from vllm_rlt.models.ouro_kv import validate_packed_kv

            validate_packed_kv(vllm_config, options)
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

        if step.packed_kv_batch is not None:
            return self._forward_packed(step, input_ids, positions)
        if len(step.ordered_spans) > 1:
            return self._forward_mixed(step, input_ids, positions)

        (span,) = step.ordered_spans
        states = step.states_by_request.setdefault(span.request_id, {})
        state = states.pop(span.token_start, None)
        if state is None:
            state = _OuroState(self.model.embed_input_ids(input_ids))
        hidden_states, kv = self._run_pass(
            positions,
            state.hidden_states,
            span.depth,
            capture_kv=not span.prefill and span.depth + 1 < self.config.total_ut_steps,
        )
        adaptive_exit = False
        if span.exit_threshold is not None and not span.last_core:
            hazard = self.model.early_exit_gate(hidden_states).float().sigmoid().squeeze(-1)
            survival_probability = state.survival_probability
            state.survival_probability = (
                (1.0 - hazard)
                if survival_probability is None
                else survival_probability * (1.0 - hazard)
            )
            adaptive_exit = span.depth + 1 >= span.min_loops and bool(
                (1.0 - state.survival_probability >= span.exit_threshold).item()
            )
        if adaptive_exit or span.last_core:
            if span.check_exit:
                step.exit_depths[span.request_id] = span.depth
            for layer, (key, value) in zip(self.model.layers, kv):
                for cache in layer.pass_caches[span.depth :]:
                    _backfill_kv(cache, key, value)
        else:
            state.hidden_states = hidden_states
            states[span.token_start] = state
        return hidden_states

    def rlt_reserve_kv_memory(self, available: int, max_num_reqs: int, max_model_len: int) -> int:
        if not self._packed_kv_enabled:
            return available
        from vllm_rlt.models.ouro_kv import available_packed_kv_bytes

        return available_packed_kv_bytes(
            available, len(self.model.layers), max_num_reqs, max_model_len
        )

    def rlt_bind_kv_cache(self, kernel_block_sizes, max_num_reqs, max_model_len, device) -> None:
        if not self._packed_kv_enabled:
            return
        from vllm_rlt.models.ouro_kv import TILE, PackedOuroKV

        if tuple(kernel_block_sizes) != (TILE,):
            raise RuntimeError("Ouro packed KV requires an unsplit 64-token block table")
        for decoder in self.model.layers:
            decoder.self_attn.attn.bind_packed_pages()
        self._packed_kv = PackedOuroKV(len(self.model.layers), max_num_reqs, max_model_len, device)

    def rlt_prepare_spans(self, step) -> None:
        if self._packed_kv is not None:
            step.packed_kv_batch = self._packed_kv.prepare(step.ordered_spans)

    def rlt_release_kv_generations(self, released: dict[str, int]) -> None:
        if self._packed_kv is not None:
            for request_id, generation in released.items():
                self._packed_kv.release(request_id, generation)

    def _forward_packed(self, step, input_ids, positions):
        spans = step.ordered_spans
        depth = spans[0].depth
        if depth == 0:
            hidden_states = self.model.embed_input_ids(input_ids)
        else:
            rows = [
                step.states_by_request[span.request_id].pop(span.token_start).hidden_states
                for span in spans
            ]
            hidden_states = rows[0] if len(rows) == 1 else torch.cat(rows)
        hidden_states, _ = self._run_pass(positions, hidden_states, depth, capture_kv=False)
        if depth + 1 < self.config.total_ut_steps:
            rows = hidden_states.split([span.token_count for span in spans])
            for span, hidden in zip(spans, rows, strict=True):
                step.states_by_request.setdefault(span.request_id, {})[span.token_start] = (
                    _OuroState(hidden)
                )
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
            state = stash.pop(span.token_start, None) or _OuroState(embedded[start:end])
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
        kv = []
        for layer in self.model.layers:
            hidden_states, key, value = layer.forward_mixed(positions, hidden_states, groups)
            kv.append((key, value))
        hidden_states = self.model.norm(hidden_states)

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
                _, ctx.slot_mapping = build_slots(row_ids)
                for layer, (key, value) in zip(self.model.layers, kv, strict=True):
                    _backfill_kv(layer._get_attention_for_depth(depth), key, value)
        finally:
            ctx.slot_mapping = slots
        return hidden_states

    def _run_pass(self, positions, hidden_states, depth, *, capture_kv):
        kv = []
        for layer in self.model.layers:
            hidden_states, key, value = layer(positions, hidden_states, depth)
            if capture_kv:
                kv.append((key, value))
        return self.model.norm(hidden_states), kv
