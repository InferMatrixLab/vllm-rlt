"""Fixed-depth text execution for SenseNova Loop on vLLM's Qwen3.5 layers."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

import torch
import vllm.envs as envs
from torch import nn
from torch.nn import functional as F
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid, SupportsMRoPE
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5ForCausalLMBase,
    Qwen3_5Model,
    Qwen3_5RMSNorm,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, maybe_prefix

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.models.sensenova import mhc_kernels
from vllm_rlt.models.sensenova.awq import awq_embedding_method
from vllm_rlt.models.sensenova.layout import supports_sensenova_cross_depth
from vllm_rlt.models.sensenova.model_state import SenseNovaModelState
from vllm_rlt.worker.loop_execution import LoopStateStore, loop_execution


class _MHCRouter(nn.Module):
    # Implements the checkpoint's FP32 routing and activation-dtype stream reductions.
    def __init__(self, hidden_size, settings):
        super().__init__()
        self.batch_invariant = envs.VLLM_BATCH_INVARIANT
        self.streams = settings["streams"]
        self.iterations = settings["iterations"]
        self.fixed_identity = settings["fixed_identity"]
        self.pre_scale = settings.get("pre_scale", 1.0)
        size = 2 * self.streams + (0 if self.fixed_identity else self.streams**2)
        self.weight = nn.Parameter(
            torch.empty(size, self.streams * hidden_size, dtype=torch.float32), requires_grad=False
        )
        self.bias = nn.Parameter(torch.empty(size, dtype=torch.float32), requires_grad=False)

    def forward(self, residual):
        if residual.is_cuda:
            norm = mhc_kernels.mhc_rmsnorm_triton(residual)
        else:
            flat = residual.flatten(-2).float()
            norm = flat * torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + 1e-6)
        streams = self.streams
        cuda_bf16 = residual.is_cuda and residual.dtype == torch.bfloat16
        if (
            cuda_bf16
            and self.batch_invariant
            and not self.fixed_identity
            and streams == 2
            and norm.shape[1] == 8192
        ):
            pre, post, mix = mhc_kernels.mhc_project_gates_triton(
                norm, self.weight, self.bias, self.iterations
            )
        else:
            if residual.is_cuda and (self.batch_invariant or residual.shape[0] <= 32):
                logits = mhc_kernels.mhc_project_triton(
                    norm, self.weight, self.bias, batch_invariant=self.batch_invariant
                )
            else:
                logits = F.linear(norm, self.weight, self.bias)
            if cuda_bf16 and not self.fixed_identity:
                pre, post, mix = mhc_kernels.mhc_gates_triton(logits, streams, self.iterations)
            else:
                pre = logits[..., :streams].sigmoid().to(residual.dtype)
                post = 2 * logits[..., streams : 2 * streams].sigmoid()
                mix = self._mix(logits)
        if cuda_bf16:
            from vllm.model_executor.kernels.mhc.triton import hc_collapse_triton

            branch = hc_collapse_triton(residual, pre.float())
        else:
            branch = (pre.unsqueeze(-2) @ residual).squeeze(-2)
        if self.pre_scale != 1.0:
            branch = branch * self.pre_scale
        return branch, post, mix

    def _mix(self, logits):
        streams = self.streams
        if self.fixed_identity:
            return torch.eye(streams, device=logits.device, dtype=torch.float32)
        mix = logits[..., 2 * streams :].unflatten(-1, (streams, streams))
        if logits.is_cuda:
            return mhc_kernels.mhc_log_sinkhorn_triton(mix, self.iterations)
        for _ in range(self.iterations):
            mix = mix - mix.logsumexp(-1, keepdim=True)
            mix = mix - mix.logsumexp(-2, keepdim=True)
        return mix.exp()

    @staticmethod
    def merge(residual, branch, post, mix):
        if residual.is_cuda and residual.dtype == torch.bfloat16:
            return mhc_kernels.mhc_merge_triton(residual, branch, post, mix)
        mixed = mix.to(residual.dtype) @ residual
        update = post.to(branch.dtype).unsqueeze(-1) * branch.unsqueeze(-2)
        return mixed + update


class _SenseNovaDecoderLayer(Qwen3_5DecoderLayer):
    cache_name: str

    def __init__(self, vllm_config, layer_type, prefix, physical_index):
        super().__init__(vllm_config, layer_type, prefix)
        self.cache_name = (
            self.linear_attn.prefix
            if layer_type == "linear_attention"
            else self.self_attn.attn.layer_name
        )
        config = vllm_config.model_config.hf_config
        mhc = config.mhc
        self.mhc_active = mhc is not None and mhc["start"] <= physical_index < mhc["end"]
        if self.mhc_active:
            self.mhc_enter = physical_index == mhc["start"]
            self.mhc_leave = physical_index == mhc["end"] - 1
            self.mhc_attn = _MHCRouter(config.text_config.hidden_size, mhc)
            self.mhc_ffn = _MHCRouter(config.text_config.hidden_size, mhc)

    def forward(self, hidden_states, residual, positions, attention_groups=(), **kwargs):
        if not self.mhc_active:
            return super().forward(hidden_states, residual, positions, **kwargs)
        if residual is not None:
            hidden_states = hidden_states + residual
        streams = self.mhc_attn.streams
        if self.mhc_enter:
            hidden_states = hidden_states.unsqueeze(-2).expand(-1, streams, -1)
        else:
            hidden_states = hidden_states.unflatten(-1, (streams, -1))

        branch, post, mix = self.mhc_attn(hidden_states)
        branch = self.input_layernorm(branch)
        if attention_groups:
            branch = torch.cat(
                [
                    layer._attention(branch[rows], positions[..., rows])
                    for layer, rows in attention_groups
                ]
            )
        else:
            branch = self._attention(branch, positions)
        hidden_states = self.mhc_attn.merge(hidden_states, branch, post, mix)

        hidden_states = self.feed_forward(hidden_states)
        if self.mhc_leave:
            return hidden_states.mean(dim=-2), None
        return hidden_states.flatten(-2), None

    def feed_forward(self, hidden_states):
        branch, post, mix = self.mhc_ffn(hidden_states)
        branch = self.mlp(self.post_attention_layernorm(branch))
        return self.mhc_ffn.merge(hidden_states, branch, post, mix)

    def _attention(self, branch, positions):
        if self.layer_type == "linear_attention":
            return self.linear_attn(hidden_states=branch)
        return self.self_attn(hidden_states=branch, positions=positions)


class _SenseNovaDecoder(nn.Module):
    def __init__(self, vllm_config, prefix):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_method=awq_embedding_method(
                quant_config, tie_word_embeddings=config.tie_word_embeddings
            ),
        )
        self.first_visits: dict[int, int] = {}
        self.layers = nn.ModuleList()
        for index, physical in enumerate(config.sensenova_layer_visits):
            layer = _SenseNovaDecoderLayer(
                vllm_config, config.layer_types[index], f"{prefix}.layers.{index}", physical
            )
            first = self.first_visits.setdefault(physical, index)
            if first != index:
                source = self.layers[first]
                if quant_config is not None:
                    # AWQ repacking replaces weights and creates kernel state on the
                    # linear module itself. Share each projection while keeping the
                    # surrounding attention and GDN modules per visit.
                    for name, module in source.named_modules():
                        if isinstance(module, LinearBase):
                            layer.set_submodule(name, module)
                for name, parameter in source.named_parameters():
                    parent, _, leaf = name.rpartition(".")
                    target = layer.get_submodule(parent)
                    if target is not source.get_submodule(parent):
                        setattr(target, leaf, parameter)
            self.layers.append(layer)
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def run_layers(self, start, end, hidden_states, residual, positions):
        for index in range(start, end):
            hidden_states, residual = self.layers[index](hidden_states, residual, positions)
        return hidden_states, residual

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def physical_to_first_visit():
            for name, weight in weights:
                if name.startswith("layers."):
                    _, physical, suffix = name.split(".", 2)
                    name = f"layers.{self.first_visits[int(physical)]}.{suffix}"
                yield name, weight

        return AutoWeightsLoader(self).load_weights(
            physical_to_first_visit(), mapper=Qwen3_5Model.hf_to_vllm_mapper
        )


@dataclass(slots=True)
class _SenseNovaBatchState:
    """Keep contiguous activations until MRv2 changes the prepared row layout."""

    hidden: torch.Tensor
    residual: torch.Tensor | None
    spans: tuple[LoopSpan, ...]
    states: LoopStateStore
    borrowed: bool = False

    def unpack(self) -> None:
        hidden, residual = self.hidden, self.residual
        if self.borrowed:
            hidden = hidden.clone()
            if residual is not None:
                residual = residual.clone()
        offset = 0
        for span in self.spans:
            stop = offset + span.token_count
            self.states.setdefault(span.request_id, {})[span.token_start] = (
                hidden[offset:stop],
                None if residual is None else residual[offset:stop],
            )
            offset = stop


class LoopSenseNovaForConditionalGeneration(nn.Module, HasInnerState, IsHybrid, SupportsMRoPE):
    rlt_loop_ops = True
    packed_modules_mapping = Qwen3_5ForCausalLMBase.packed_modules_mapping
    # vLLM's Qwen3.5 contracts for recurrent state and text M-RoPE positions.
    get_mamba_state_dtype_from_config = Qwen3_5ForCausalLMBase.get_mamba_state_dtype_from_config
    get_mamba_state_shape_from_config = Qwen3_5ForCausalLMBase.get_mamba_state_shape_from_config
    get_mamba_state_copy_func = Qwen3_5ForCausalLMBase.get_mamba_state_copy_func
    get_mrope_input_positions = Qwen3_5ForCausalLMBase.get_mrope_input_positions
    compute_logits = Qwen3_5ForCausalLMBase.compute_logits

    @staticmethod
    def get_model_state_cls() -> type[SenseNovaModelState]:
        return SenseNovaModelState

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        model_config = vllm_config.model_config
        self.rlt_partition_core_variants = supports_sensenova_cross_depth(model_config)
        config = model_config.hf_text_config
        loop = model_config.hf_config.loop_settings
        self.core_start = loop["start"]
        self.core_size = loop["end"] - self.core_start
        self.coda_start = self.core_start + self.core_size * loop["eval_count"]
        self.model = _SenseNovaDecoder(vllm_config, maybe_prefix(prefix, "model"))
        self.merge_prelude_residual = cast(
            _SenseNovaDecoderLayer, self.model.layers[self.core_start]
        ).mhc_active
        self.core_cache_names: list[tuple[str, ...]] = [
            tuple(
                cast(_SenseNovaDecoderLayer, layer).cache_name
                for layer in self.model.layers[start : start + self.core_size]
            )
            for start in range(self.core_start, self.coda_start, self.core_size)
        ]
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        step = loop_execution.get()
        if step is None:
            hidden = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
            return self._run_layers(0, len(self.model.layers), hidden, None, positions)[0]

        prepared = step.prepared_batch
        if prepared is not None and not prepared.keep_model_state:
            prepared = None
        pending = prepared.packed_state if prepared is not None else None
        embed = step.op is LoopOp.PRELUDE and inputs_embeds is None
        if step.op is LoopOp.PRELUDE:
            hidden = input_ids if embed else inputs_embeds
            residual = None
        elif isinstance(pending, _SenseNovaBatchState):
            # The runner checks request identity, order, token range and slots
            # before lending the same prepared batch to another operation.
            assert prepared is not None
            prepared.packed_state = None
            hidden, residual = pending.hidden, pending.residual
        else:
            states = [
                cast(
                    tuple[torch.Tensor, torch.Tensor | None],
                    step.states_by_request[span.request_id].pop(span.token_start),
                )
                for span in step.ordered_spans
            ]
            if len(states) == 1:
                ((hidden, residual),) = states
            else:
                hidden = torch.cat([state[0] for state in states])
                residual = (
                    None
                    if states[0][1] is None
                    else torch.cat([cast(torch.Tensor, state[1]) for state in states])
                )

        borrowed = False
        if step.packed_core:
            caches, slots = step.packed_core_metadata
            hidden, residual = self._run_packed_core(caches, slots, hidden, residual, positions)
        elif step.compact_core:
            hidden, residual = self._mixed_core(step, hidden, residual, positions)
        else:
            if step.op is LoopOp.CODA:
                start, end = self.coda_start, len(self.model.layers)
            elif step.op is LoopOp.PRELUDE:
                start, end = 0, self.core_start
            else:
                start = self.core_start + step.ordered_spans[0].depth * self.core_size
                end = start + self.core_size
            padding = positions.shape[-1] - hidden.shape[0]
            if padding > 0 and step.num_tokens_after_padding is not None:
                hidden = F.pad(hidden, (0, padding) if embed else (0, 0, 0, padding))
                if residual is not None:
                    residual = F.pad(residual, (0, 0, 0, padding))
            hidden, residual, borrowed = self._run_step(
                step, start, end, embed, hidden, residual, positions
            )
        if step.op is LoopOp.CODA:
            return hidden

        state = _SenseNovaBatchState(
            hidden, residual, step.ordered_spans, step.states_by_request, borrowed
        )
        if prepared is None:
            state.unpack()
        else:
            prepared.packed_state = state
        return hidden

    def _run_layers(self, start, end, hidden, residual, positions):
        hidden, residual = self.model.run_layers(start, end, hidden, residual, positions)
        if end == len(self.model.layers):
            if residual is None:
                return self.model.norm(hidden), None
            return self.model.norm(hidden, residual)[0], None
        if end == self.core_start and self.merge_prelude_residual and residual is not None:
            return hidden + residual, None
        return hidden, residual

    def _run_step(self, step, start, end, embed, hidden, residual, positions):
        graphs = step.cudagraph_manager
        if (
            graphs is not None
            and (graphs.warming_up or step.is_uniform_decode)
            and graphs.mode_for(step, tokens=hidden.shape[0]) is CUDAGraphMode.FULL
        ):

            def compute(stack, residual, _bank, positions):
                hidden = stack[0]
                if embed:
                    hidden = self.embed_input_ids(hidden)
                hidden, residual = self._run_layers(start, end, hidden, residual, positions)
                return (hidden,) if residual is None else (hidden, residual)

            outputs, replayed = graphs.run(
                (step.op, start, end, embed),
                step,
                compute,
                hidden.unsqueeze(0),
                residual,
                None,
                positions,
                mode=CUDAGraphMode.FULL,
                stack_input_blocks=1,
                stack_output_blocks=0,
                positions_index=3,
            )
            borrowed = False
            if replayed and step.op is not LoopOp.CODA:
                prepared = step.prepared_batch
                borrowed = prepared is not None and prepared.keep_model_state
                if not borrowed:
                    outputs = tuple(output.clone() for output in outputs)
            return outputs[0], outputs[1] if len(outputs) > 1 else None, borrowed

        if embed:
            hidden = self.embed_input_ids(hidden)
        hidden, residual = self._run_layers(start, end, hidden, residual, positions)
        return hidden, residual, False

    def _run_packed_core(self, caches, slots, hidden, residual, positions):
        context = get_forward_context()
        modules = context.no_compile_layers
        old_slots = context.slot_mapping
        if not isinstance(context.attn_metadata, dict):
            raise ValueError("Packed Core requires layer metadata")
        original = {name: modules[name].kv_cache for name in caches}
        context.slot_mapping = slots
        try:
            for name, cache in caches.items():
                modules[name].kv_cache = cache
            return self._run_layers(
                self.core_start, self.core_start + self.core_size, hidden, residual, positions
            )
        finally:
            for name, cache in original.items():
                modules[name].kv_cache = cache
            context.slot_mapping = old_slots

    def _mixed_core(self, step, hidden, residual, positions):
        context = get_forward_context()
        original_slots = context.slot_mapping
        assert step.sensenova_grouped_core is not None
        ranges, slots = step.sensenova_grouped_core
        groups = [(self.core_start + depth * self.core_size, rows) for depth, rows in ranges]
        context.slot_mapping = slots
        try:
            for index in range(self.core_size):
                layer = self.model.layers[self.core_start + index]
                attention_groups = tuple(
                    (self.model.layers[start + index], rows) for start, rows in groups
                )
                hidden, residual = layer(hidden, residual, positions, attention_groups)
            return hidden, residual
        finally:
            context.slot_mapping = original_slots

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = WeightsMapper(
            orig_to_new_prefix={
                "model.language_model.": "model.",
                "model.visual.": None,
                "visual.": None,
                "mtp.": None,
            },
        )
        weights = (
            (name, weight)
            for name, weight in weights
            if name not in ("model.language_model.loop_gate.logits", "model.loop_gate.logits")
        )
        return AutoWeightsLoader(self).load_weights(weights, mapper=mapper)
