"""Ouro's recurrent layer execution on vLLM's dense model components."""

from dataclasses import dataclass

import torch
from torch import nn
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import unified_kv_cache_update
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.llama import LlamaDecoderLayer, LlamaForCausalLM
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from vllm_rlt.config import kv_cache_dtype_supports_packed_ouro
from vllm_rlt.worker.cuda_graph import LoopGraphCapture
from vllm_rlt.worker.kv_cache_view import _PagedView, backfill_kv_pages
from vllm_rlt.worker.loop_execution import loop_execution


def _shared_triton_slot_mapping(layers, metadata):
    if not isinstance(metadata, dict) or not layers:
        return None
    first = metadata.get(layers[0][1][0])
    if first is None or type(first).__name__ != "TritonAttentionMetadata":
        return None
    base_slots = getattr(first, "slot_mapping", None)
    if base_slots is None or any(
        metadata.get(n) is not first for _, names in layers for n in names
    ):
        return None
    return base_slots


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


class _OuroModelState(DefaultModelState):
    def create_loop_graph_capture(self, runner, *, has_prefill_shapes):
        return LoopGraphCapture()

    def prepare_attn(self, input_batch, cudagraph_mode, *args, **kwargs):
        step = loop_execution.get()
        if step is not None and step.cudagraph_mode_override is not None:
            # The outer MRv2 forward still uses its original eager descriptor.
            cudagraph_mode = step.cudagraph_mode_override
        prepared = step.prepared_batch if step is not None else None
        if prepared is None:
            return super().prepare_attn(input_batch, cudagraph_mode, *args, **kwargs)
        if prepared.attn_metadata is None:
            prepared.attn_metadata = super().prepare_attn(
                input_batch, cudagraph_mode, *args, **kwargs
            )
        return prepared.attn_metadata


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
        self._kv_layers_cache: (
            tuple[int, tuple[tuple[_PagedView, tuple[str, ...]], ...], torch.Tensor | None] | None
        ) = None

    def _get_fused_kv_layers(self):
        layers = getattr(self.model, "layers", None)
        if not layers:
            return (), None
        first_cache = getattr(
            getattr(getattr(layers[0], "self_attn", None), "attn", None), "kv_cache", None
        )
        if not isinstance(first_cache, torch.Tensor) or not first_cache.numel():
            return (), None
        ptr = first_cache.untyped_storage().data_ptr()
        cache = getattr(self, "_kv_layers_cache", None)
        if cache is not None and cache[0] == ptr:
            return cache[1], cache[2]
        packed = []
        for layer in layers:
            owners = (layer.self_attn.attn, *layer.pass_caches)
            for owner in owners:
                impl = getattr(owner, "impl", None)
                if impl is not None and type(impl).__name__ != "TritonAttentionImpl":
                    self._kv_layers_cache = (ptr, (), None)
                    return (), None
                if getattr(owner, "query_quant", None) is not None:
                    self._kv_layers_cache = (ptr, (), None)
                    return (), None
                kv_dtype = str(getattr(owner, "kv_cache_dtype", "auto"))
                if not kv_cache_dtype_supports_packed_ouro(kv_dtype):
                    self._kv_layers_cache = (ptr, (), None)
                    return (), None
            caches = tuple(getattr(owner, "kv_cache", None) for owner in owners)
            if any(not isinstance(c, torch.Tensor) for c in caches):
                self._kv_layers_cache = (ptr, (), None)
                return (), None
            view = _PagedView.from_passes(caches)
            if view is None:
                self._kv_layers_cache = (ptr, (), None)
                return (), None
            packed.append((view, tuple(owner.layer_name for owner in owners)))
        result = tuple(packed)
        if not result:
            self._kv_layers_cache = (ptr, (), None)
            return (), None
        first_view = result[0][0]
        first = first_view.cache
        if not first.is_cuda:
            self._kv_layers_cache = (ptr, result, None)
            return result, None
        uniform_cuda = (
            first.stride(3) == 1
            and first.element_size() in (1, 2, 4)
            and all(
                v.first_pages == first_view.first_pages
                and v.cache.shape == first.shape
                and v.cache.stride() == first.stride()
                and v.cache.dtype == first.dtype
                for v, _ in result[1:]
            )
        )
        if not uniform_cuda:
            self._kv_layers_cache = (ptr, (), None)
            return (), None
        layer_ptrs = torch.tensor(
            [v.cache.data_ptr() for v, _ in result], dtype=torch.int64, device=first.device
        )
        self._kv_layers_cache = (ptr, result, layer_ptrs)
        return result, layer_ptrs

    def _try_fused_same_depth_backfill(self, depth: int, backfill, counts) -> bool:
        """Use the 1-launch multi-layer KV copy kernel on same-depth adaptive exits."""
        layers, layer_ptrs = self._get_fused_kv_layers()
        if layer_ptrs is None:
            return False
        base_slots = _shared_triton_slot_mapping(
            layers, getattr(get_forward_context(), "attn_metadata", None)
        )
        if base_slots is None:
            return False
        total_tokens = base_slots.numel()
        rows = [
            terminal for terminal, count in zip(backfill, counts, strict=True) for _ in range(count)
        ]
        device = base_slots.device
        exited = async_tensor_h2d(
            rows + [False] * (total_tokens - len(rows)), dtype=torch.bool, device=device
        )
        depths = torch.full((total_tokens,), depth, dtype=torch.long, device=device)
        backfill_kv_pages(layer_ptrs, layers[0][0], base_slots, depths, exited)
        return True

    @staticmethod
    def get_model_state_cls() -> type[_OuroModelState]:
        return _OuroModelState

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
        can_backfill = depth + 1 < self.config.total_ut_steps
        adaptive_kv = needs_exit_check and can_backfill
        if depth == 0:
            hidden_states = self.model.embed_input_ids(input_ids)
        else:
            states = [
                step.states_by_request[span.request_id].pop(span.token_start) for span in spans
            ]
            hidden_states = self._pack_hidden_states(states, positions.numel())
        (hidden_states, kv), used_graph = self._execute_pass(
            step,
            positions,
            hidden_states,
            depth,
            can_backfill=can_backfill,
            needs_kv_for_backfill=adaptive_kv,
        )
        if all(span.last_core for span in spans) and not adaptive_kv:
            if needs_exit_check:
                for span in spans:
                    if span.check_exit:
                        step.exit_depths[span.request_id] = depth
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
                step.states_by_request.setdefault(span.request_id, {})[span.token_start] = state
        if adaptive_kv:
            backfill = [
                terminal and span.check_exit for span, terminal in zip(spans, finished, strict=True)
            ]
            if any(backfill):
                if not self._try_fused_same_depth_backfill(depth, backfill, counts) and kv:
                    self._backfill(depth, kv, backfill, counts)
        return hidden_states

    @staticmethod
    def _pack_hidden_states(states: list[_OuroState], total_rows: int) -> torch.Tensor:
        first = states[0].hidden_states
        if len(states) == 1 and first.shape[0] == total_rows:
            return first
        hidden_states = first.new_empty((total_rows, *first.shape[1:]))
        if len(states) == 1:
            live_rows = first.shape[0]
            hidden_states[:live_rows].copy_(first)
        else:
            live_rows = sum(state.hidden_states.shape[0] for state in states)
            torch.cat([state.hidden_states for state in states], out=hidden_states[:live_rows])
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
        prev_values = [state.survival_probability for _, state, _ in checked]
        if any(p is not None for p in prev_values):
            one = torch.ones((), dtype=torch.float32, device=device)
            prev_surv = torch.stack(
                [one if p is None else p.reshape(()).to(torch.float32) for p in prev_values]
            )
            survival = prev_surv * survival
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
        for (_, state, _), surv in zip(checked, survival.unbind(0), strict=True):
            state.survival_probability = surv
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
