"""Loop-level Prelude/Core/Coda execution for Looped Qwen3.8-27B in vLLM-RLT."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import safetensors.torch as st_torch
import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5ForCausalLMBase,
    Qwen3_5Model,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, maybe_prefix
from vllm.sequence import IntermediateTensors

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.models.looped_qwen35.config import (
    LoopedQwen3_5Config,
    resolve_looped_qwen_config,
)
from vllm_rlt.models.looped_qwen35.layers import (
    PreFoldedCrossPassMixer,
    PreFoldedWorkspaceEntry,
    SlicedLoRALinear,
    apply_loopcd_hidden,
    fold_lora_pair,
    riccati_damp_step,
)
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

logger = init_logger(__name__)

_KV_SCALE_ATTRS: tuple[str, ...] = (
    "k_scale",
    "v_scale",
    "q_scale",
    "_k_scale",
    "_v_scale",
    "_q_scale",
    "_k_scale_float",
    "_v_scale_float",
    "_q_scale_float",
)


@dataclass(slots=True)
class _LoopedQwenState:
    """Per-span recurrent state retained between Prelude, Core passes, and Coda."""

    anchor: torch.Tensor
    m0: torch.Tensor | None = None
    m_prev: torch.Tensor | None = None
    m_penult: torch.Tensor | None = None
    prev_m_before: torch.Tensor | None = None
    executed_passes: int = 0


def _share_layer_base_modules(
    dst_layer: Qwen3_5DecoderLayer, src_layer: Qwen3_5DecoderLayer
) -> None:
    """Share frozen weight-bearing submodules by reference across extra Core passes.

    Each extra pass retains its own ``Attention`` and ``QwenGatedDeltaNetAttention``
    cache/state instances (registered under distinct layer prefixes), while reusing
    pass-0 trunk weights for zero extra base-weight VRAM.
    """
    dst_layer.input_layernorm = src_layer.input_layernorm
    dst_layer.post_attention_layernorm = src_layer.post_attention_layernorm
    dst_layer.mlp.gate_up_proj = src_layer.mlp.gate_up_proj
    dst_layer.mlp.down_proj = src_layer.mlp.down_proj

    if dst_layer.layer_type == "linear_attention":
        dst_la = dst_layer.linear_attn
        src_la = src_layer.linear_attn
        dst_la.in_proj_qkvz = src_la.in_proj_qkvz
        dst_la.in_proj_ba = src_la.in_proj_ba
        dst_la.out_proj = src_la.out_proj
        dst_la.conv1d = src_la.conv1d
        dst_la.A_log = src_la.A_log
        dst_la.dt_bias = src_la.dt_bias
        dst_la.norm = src_la.norm
    else:
        dst_sa = dst_layer.self_attn
        src_sa = src_layer.self_attn
        dst_sa.qkv_proj = src_sa.qkv_proj
        dst_sa.o_proj = src_sa.o_proj
        dst_sa.q_norm = src_sa.q_norm
        dst_sa.k_norm = src_sa.k_norm
        dst_sa.rotary_emb = src_sa.rotary_emb


@torch.no_grad()
def propagate_loop_pass_kv_scales(
    base_layers: Sequence[nn.Module] | nn.ModuleList,
    loop_pass_layers: Sequence[Sequence[nn.Module]] | nn.ModuleList,
    core_start: int,
    core_end: int,
) -> int:
    """Copy calibrated KV-cache scales from pass-0 attention submodules to extra passes."""
    n_copied = 0
    for pass_layers_mod in loop_pass_layers:
        pass_layers = cast(nn.ModuleList, pass_layers_mod)
        for i in range(core_end - core_start):
            src_sa = getattr(base_layers[core_start + i], "self_attn", None)
            dst_sa = getattr(pass_layers[i], "self_attn", None)
            if src_sa is None or dst_sa is None:
                continue
            pairs = [(src_sa, dst_sa)]
            src_attn = getattr(src_sa, "attn", None)
            dst_attn = getattr(dst_sa, "attn", None)
            if src_attn is not None and dst_attn is not None:
                pairs.append((src_attn, dst_attn))
            for s_obj, d_obj in pairs:
                for attr in _KV_SCALE_ATTRS:
                    if not (hasattr(s_obj, attr) and hasattr(d_obj, attr)):
                        continue
                    s_val = getattr(s_obj, attr)
                    d_val = getattr(d_obj, attr)
                    if isinstance(s_val, torch.Tensor) and isinstance(d_val, torch.Tensor):
                        if s_val.shape == d_val.shape and not s_val.is_meta and not d_val.is_meta:
                            d_val.copy_(s_val.to(device=d_val.device, dtype=d_val.dtype))
                            n_copied += 1
                    elif isinstance(s_val, (int, float)):
                        setattr(d_obj, attr, s_val)
                        n_copied += 1
    return n_copied


def _attach_layer_loras(
    layer: Qwen3_5DecoderLayer,
    tensors: dict[str, torch.Tensor],
    *,
    key_prefix: str,
    lora_alpha: float,
    p_idx: int | None,
    rem_idx: int | None,
    per_pass: bool,
    fp32_eval: bool,
    dtype: torch.dtype,
    device: torch.device,
    config: Any,
    max_slot: int | None = None,
) -> int:
    """Wrap linear projections on ``layer`` with pre-folded ``SlicedLoRALinear``s."""
    n_attached = 0

    def _fold(sub_key: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        pair = fold_lora_pair(
            tensors,
            f"{key_prefix}.{sub_key}",
            lora_alpha=lora_alpha,
            p_idx=p_idx,
            rem_idx=rem_idx,
            per_pass=per_pass,
            dtype=dtype,
            max_slot=max_slot,
        )
        if pair is None:
            return None
        return pair[0].to(device=device), pair[1].to(device=device)

    def _wrap(
        owner: nn.Module,
        attr: str,
        slices: list[tuple[int, int, torch.Tensor, torch.Tensor]],
    ) -> None:
        mod = getattr(owner, attr)
        if isinstance(mod, SlicedLoRALinear):
            mod = mod.base
        setattr(owner, attr, SlicedLoRALinear(mod, slices, fp32_eval=fp32_eval))

    if layer.layer_type == "linear_attention":
        la = layer.linear_attn
        key_dim = config.linear_num_key_heads * config.linear_key_head_dim
        val_dim = config.linear_num_value_heads * config.linear_value_head_dim
        qkv_dim = key_dim + key_dim + val_dim
        num_v_heads = config.linear_num_value_heads

        pair = _fold("linear_attn.in_proj_qkv")
        if pair is not None:
            _wrap(la, "in_proj_qkvz", [(0, qkv_dim, pair[0], pair[1])])
            n_attached += 1

        ba_slices: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
        pb = _fold("linear_attn.in_proj_b")
        if pb is not None:
            ba_slices.append((0, num_v_heads, pb[0], pb[1]))
        pa = _fold("linear_attn.in_proj_a")
        if pa is not None:
            ba_slices.append((num_v_heads, 2 * num_v_heads, pa[0], pa[1]))
        if ba_slices:
            _wrap(la, "in_proj_ba", ba_slices)
            n_attached += len(ba_slices)

        po = _fold("linear_attn.out_proj")
        if po is not None:
            _wrap(la, "out_proj", [(0, config.hidden_size, po[0], po[1])])
            n_attached += 1
    else:
        sa = layer.self_attn
        q_mult = 2 if getattr(config, "attn_output_gate", True) else 1
        q_dim = config.num_attention_heads * config.head_dim * q_mult
        kv_dim = config.num_key_value_heads * config.head_dim

        qkv_slices: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
        pq = _fold("self_attn.q_proj")
        if pq is not None:
            qkv_slices.append((0, q_dim, pq[0], pq[1]))
        pk = _fold("self_attn.k_proj")
        if pk is not None:
            qkv_slices.append((q_dim, q_dim + kv_dim, pk[0], pk[1]))
        pv = _fold("self_attn.v_proj")
        if pv is not None:
            qkv_slices.append((q_dim + kv_dim, q_dim + 2 * kv_dim, pv[0], pv[1]))
        if qkv_slices:
            _wrap(sa, "qkv_proj", qkv_slices)
            n_attached += len(qkv_slices)

        po = _fold("self_attn.o_proj")
        if po is not None:
            _wrap(sa, "o_proj", [(0, config.hidden_size, po[0], po[1])])
            n_attached += 1

    inter = config.intermediate_size
    pu = _fold("mlp.up_proj")
    if pu is not None:
        _wrap(layer.mlp, "gate_up_proj", [(inter, 2 * inter, pu[0], pu[1])])
        n_attached += 1

    pd = _fold("mlp.down_proj")
    if pd is not None:
        _wrap(layer.mlp, "down_proj", [(0, config.hidden_size, pd[0], pd[1])])
        n_attached += 1

    return n_attached


def _pad_rows(tensor: torch.Tensor, target_rows: int) -> torch.Tensor:
    if tensor.shape[0] == target_rows:
        return tensor
    if tensor.shape[0] > target_rows:
        return tensor[:target_rows]
    pad = tensor.new_zeros((target_rows - tensor.shape[0], *tensor.shape[1:]))
    return torch.cat((tensor, pad), dim=0)


class LoopQwen3_5Model(Qwen3_5Model):
    """Frozen Qwen3.8-27B trunk wrapped with per-pass recurrent workspace adapters."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        loop_cfg: LoopedQwen3_5Config | None = None,
    ) -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError("LoopQwen3_5Model currently requires tensor_parallel_size == 1")
        if get_pp_group().world_size != 1:
            raise ValueError("LoopQwen3_5Model currently requires pipeline_parallel_size == 1")

        self.loop_cfg = loop_cfg or resolve_looped_qwen_config(vllm_config.model_config)
        num_passes = self.loop_cfg.num_passes
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        hidden = self.config.hidden_size

        self.loop_pass_layers = nn.ModuleList()
        self.workspace_entries = nn.ModuleList()
        self.cross_pass_mixers = nn.ModuleList()

        if num_passes > 1:
            layer_types = self.config.layer_types
            assert layer_types is not None
            for p in range(1, num_passes):
                # Avoid digits before `.layers.{lid}` so extract_layer_index returns lid.
                pass_tag = chr(ord("a") + p)
                pass_layers = nn.ModuleList()
                pass_mixers = nn.ModuleList()
                for i in range(ce - cs):
                    lid = cs + i
                    extra_prefix = f"{prefix}.loop_pass_{pass_tag}.layers.{lid}"
                    extra_layer = Qwen3_5DecoderLayer(
                        vllm_config,
                        layer_type=layer_types[lid],
                        prefix=extra_prefix,
                    )
                    _share_layer_base_modules(
                        extra_layer, cast(Qwen3_5DecoderLayer, self.layers[lid])
                    )
                    pass_layers.append(extra_layer)
                    pass_mixers.append(PreFoldedCrossPassMixer(hidden, self.loop_cfg.mixer_rank))
                self.loop_pass_layers.append(pass_layers)
                self.workspace_entries.append(
                    PreFoldedWorkspaceEntry(hidden, self.loop_cfg.entry_rank)
                )
                self.cross_pass_mixers.append(pass_mixers)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self._loop_adapters_loaded = False

    def load_loop_adapters(self) -> None:
        """Load the local adapter checkpoint and pre-fold per-pass gates and LoRAs."""
        if self._loop_adapters_loaded or self.loop_cfg.num_passes <= 1:
            return
        embed_weight = cast(torch.Tensor, self.embed_tokens.weight)
        dev = embed_weight.device
        dtype = embed_weight.dtype
        ckpt_path = self.loop_cfg.ckpt_path

        if not ckpt_path:
            for we in self.workspace_entries:
                we.to(dev)
            for pass_mixers_mod in self.cross_pass_mixers:
                for mx in cast(nn.ModuleList, pass_mixers_mod):
                    mx.to(dev)
            logger.warning(
                "LoopQwen3_5Model running with num_passes=%d and no adapter checkpoint; "
                "adapters stay zero-initialized (exact stock T=1 identity).",
                self.loop_cfg.num_passes,
            )
            self._loop_adapters_loaded = True
            return

        if not Path(ckpt_path).is_file():
            raise FileNotFoundError(f"Adapter checkpoint not found: {ckpt_path}")

        tensors = st_torch.load_file(ckpt_path, device="cpu")
        num_passes = self.loop_cfg.num_passes
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        max_slot = self.loop_cfg.effective_max_slot()
        total_loras = 0

        for p in range(1, num_passes):
            p_idx = p - 1
            rem_idx = num_passes - 1 - p
            we = cast(PreFoldedWorkspaceEntry, self.workspace_entries[p - 1])
            we.load_from_ckpt(
                tensors,
                p_idx=p_idx,
                rem_idx=rem_idx,
                per_pass=self.loop_cfg.per_pass_conditioning,
                dev=dev,
                max_slot=max_slot,
                delta_rms_match=self.loop_cfg.delta_rms_match,
            )
            pass_mixers = cast(nn.ModuleList, self.cross_pass_mixers[p - 1])
            pass_layers = cast(nn.ModuleList, self.loop_pass_layers[p - 1])
            for i in range(ce - cs):
                mx = cast(PreFoldedCrossPassMixer, pass_mixers[i])
                mx.load_from_ckpt(
                    tensors,
                    step_idx=i,
                    p_idx=p_idx,
                    rem_idx=rem_idx,
                    per_pass=self.loop_cfg.per_pass_conditioning,
                    dev=dev,
                    max_slot=max_slot,
                    delta_rms_match=self.loop_cfg.delta_rms_match,
                )
                total_loras += _attach_layer_loras(
                    cast(Qwen3_5DecoderLayer, pass_layers[i]),
                    tensors,
                    key_prefix=f"core_steps.{i}.layer",
                    lora_alpha=self.loop_cfg.lora_alpha,
                    p_idx=p_idx,
                    rem_idx=rem_idx,
                    per_pass=self.loop_cfg.per_pass_conditioning,
                    fp32_eval=self.loop_cfg.fp32_lora_eval,
                    dtype=dtype,
                    device=dev,
                    config=self.config,
                    max_slot=max_slot,
                )

        n_coda_lora = min(self.loop_cfg.coda_lora_layers, len(self.layers) - ce)
        for j in range(n_coda_lora):
            total_loras += _attach_layer_loras(
                cast(Qwen3_5DecoderLayer, self.layers[ce + j]),
                tensors,
                key_prefix=f"coda.{j}",
                lora_alpha=self.loop_cfg.lora_alpha,
                p_idx=None,
                rem_idx=None,
                per_pass=False,
                fp32_eval=self.loop_cfg.fp32_lora_eval,
                dtype=dtype,
                device=dev,
                config=self.config,
            )

        self._loop_adapters_loaded = True
        logger.info(
            "Loaded Looped Qwen3.8 adapters from %s (T=%d, %d LoRA wrappers, omega=%.3f)",
            ckpt_path,
            num_passes,
            total_loras,
            self.loop_cfg.loop_cd_omega,
        )

    def forward_prelude(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        residual: torch.Tensor | None = None
        for lid in range(0, self.loop_cfg.core_start):
            hidden_states, residual = self.layers[lid](
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
        return hidden_states if residual is None else hidden_states + residual

    def forward_core_pass(
        self,
        positions: torch.Tensor,
        depth: int,
        anchor: torch.Tensor,
        m_prev: torch.Tensor | None = None,
        prev_delta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        if depth == 0:
            hidden_states = anchor
            residual: torch.Tensor | None = None
            for lid in range(cs, ce):
                hidden_states, residual = self.layers[lid](
                    positions=positions,
                    hidden_states=hidden_states,
                    residual=residual,
                )
            return hidden_states if residual is None else hidden_states + residual

        assert m_prev is not None
        x = self.workspace_entries[depth - 1](anchor, m_prev)
        pass_layers = cast(nn.ModuleList, self.loop_pass_layers[depth - 1])
        pass_mixers = cast(nn.ModuleList, self.cross_pass_mixers[depth - 1])
        for i in range(ce - cs):
            x = pass_mixers[i](x, m_prev)
            h_out, res_out = pass_layers[i](
                positions=positions,
                hidden_states=x,
                residual=None,
            )
            x = h_out if res_out is None else h_out + res_out
        if self.loop_cfg.riccati_rho_guard > 0.0 and depth >= 3 and prev_delta is not None:
            x = riccati_damp_step(
                m_prev,
                x,
                prev_delta,
                pass_idx=depth,
                rho_guard=self.loop_cfg.riccati_rho_guard,
            )
        return x

    def forward_coda(
        self,
        positions: torch.Tensor,
        m_prev: torch.Tensor,
        m_ref: torch.Tensor | None = None,
        cd_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = m_prev
        omega = self.loop_cfg.loop_cd_omega if self.loop_cfg.loop_cd_thinking else 0.0
        if omega != 0.0 and m_ref is not None:
            hidden_states = apply_loopcd_hidden(
                hidden_states,
                m_ref,
                omega=omega,
                rms_match_enabled=self.loop_cfg.loop_cd_rms_match,
                outlier_rms_thresh=self.loop_cfg.loop_cd_outlier_thresh,
                token_mask=cd_mask,
            )

        residual: torch.Tensor | None = None
        for lid in range(self.loop_cfg.core_end, len(self.layers)):
            hidden_states, residual = self.layers[lid](
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def forward_full(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        num_passes = self.loop_cfg.num_passes
        if num_passes <= 1:
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)

        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            assert input_ids is not None
            hidden_states = self.embed_input_ids(input_ids)
        anchor = self.forward_prelude(positions, hidden_states)
        m0 = self.forward_core_pass(positions, 0, anchor)
        m_prev = m0
        m_penult = m0
        prev_m_before = m0
        for p in range(1, num_passes):
            m_penult = m_prev
            prev_delta = (m_prev - prev_m_before) if p >= 2 else None
            prev_m_before = m_prev
            m_prev = self.forward_core_pass(positions, p, anchor, m_prev, prev_delta)
        m_ref = m0 if self.loop_cfg.loop_cd_ref == "first" else m_penult
        return self.forward_coda(positions, m_prev, m_ref)


class LoopQwen3_5ForCausalLM(Qwen3_5ForCausalLMBase):
    """Text-only Looped Qwen3.8-27B integrated with the vLLM-RLT loop scheduler."""

    rlt_loop_ops = True
    model: LoopQwen3_5Model

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.": "model.",
            "model.visual.": None,
            "visual.": None,
            "mtp.": None,
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.scheduler_config = vllm_config.scheduler_config
        self.quant_config = vllm_config.quant_config
        self.config = config

        self.model = LoopQwen3_5Model(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        propagate_loop_pass_kv_scales(
            self.model.layers,
            self.model.loop_pass_layers,
            self.model.loop_cfg.core_start,
            self.model.loop_cfg.core_end,
        )
        self.model.load_loop_adapters()
        for name, _ in self.named_parameters():
            if name not in loaded:
                cand = name.replace(".base.", ".")
                cand = re.sub(r"\.loop_pass_[a-z]+\.layers\.", ".layers.", cand)
                if cand in loaded:
                    loaded.add(name)
        return loaded

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        step = loop_execution.get()
        if step is None:
            return self.model.forward_full(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )
        if step.op is LoopOp.PRELUDE:
            return self._forward_prelude(step, input_ids, positions, inputs_embeds)
        if step.op is LoopOp.CORE:
            return self._forward_core(step, positions)
        if step.op is LoopOp.CODA:
            return self._forward_coda(step, positions)
        raise ValueError(f"Unsupported loop operation {step.op!r}")

    def _forward_prelude(
        self,
        step: LoopExecution,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            assert input_ids is not None
            hidden_states = self.model.embed_input_ids(input_ids)
        anchor = self.model.forward_prelude(positions, hidden_states)
        offset = 0
        for span in step.ordered_spans:
            end = offset + span.token_count
            step.states_by_request.setdefault(span.request_id, {})[span.token_start] = (
                _LoopedQwenState(anchor=anchor[offset:end].clone())
            )
            offset = end
        return anchor

    def _forward_core(self, step: LoopExecution, positions: torch.Tensor) -> torch.Tensor:
        spans = step.ordered_spans
        depth = spans[0].depth
        if any(span.depth != depth for span in spans[1:]):
            raise RuntimeError("LoopQwen3_5ForCausalLM expects homogeneous depth per CORE group")

        num_tokens = int(positions.shape[-1])
        states: list[_LoopedQwenState] = []
        anchors: list[torch.Tensor] = []
        prevs: list[torch.Tensor] = []
        deltas: list[torch.Tensor] = []

        for span in spans:
            state = step.states_by_request[span.request_id][span.token_start]
            assert isinstance(state, _LoopedQwenState)
            states.append(state)
            anchors.append(state.anchor)
            if depth > 0:
                assert state.m_prev is not None
                prevs.append(state.m_prev)
                if depth >= 2 and state.prev_m_before is not None:
                    deltas.append(state.m_prev - state.prev_m_before)

        anchor_cat = _pad_rows(torch.cat(anchors, dim=0), num_tokens)
        m_prev_cat = _pad_rows(torch.cat(prevs, dim=0), num_tokens) if depth > 0 else None
        prev_delta_cat = (
            _pad_rows(torch.cat(deltas, dim=0), num_tokens)
            if (depth >= 2 and len(deltas) == len(spans))
            else None
        )

        m_next = self.model.forward_core_pass(
            positions, depth, anchor_cat, m_prev_cat, prev_delta_cat
        )

        offset = 0
        for span, state in zip(spans, states, strict=True):
            end = offset + span.token_count
            out_slice = m_next[offset:end].clone()
            if depth == 0:
                state.m0 = out_slice
                state.m_prev = out_slice
                state.m_penult = out_slice
                state.prev_m_before = out_slice
            else:
                state.m_penult = state.m_prev
                state.prev_m_before = state.m_prev
                state.m_prev = out_slice
            state.executed_passes = depth + 1
            offset = end
        return m_next

    def _forward_coda(self, step: LoopExecution, positions: torch.Tensor) -> torch.Tensor:
        spans = step.ordered_spans
        num_tokens = int(positions.shape[-1])
        prevs: list[torch.Tensor] = []
        refs: list[torch.Tensor] = []
        cd_flags: list[bool] = []
        min_cd_passes = 3 if self.model.loop_cfg.num_passes >= 3 else 2

        for span in spans:
            req_states = step.states_by_request[span.request_id]
            state = req_states.pop(span.token_start)
            if not req_states:
                step.states_by_request.pop(span.request_id, None)
            assert isinstance(state, _LoopedQwenState)
            assert state.m_prev is not None
            ref = state.m0 if self.model.loop_cfg.loop_cd_ref == "first" else state.m_penult
            if ref is None:
                ref = state.m_prev
            prevs.append(state.m_prev)
            refs.append(ref)
            cd_flags.extend([state.executed_passes >= min_cd_passes] * span.token_count)

        m_prev_cat = _pad_rows(torch.cat(prevs, dim=0), num_tokens)
        m_ref_cat: torch.Tensor | None = _pad_rows(torch.cat(refs, dim=0), num_tokens)

        cd_mask: torch.Tensor | None
        if all(cd_flags) and len(cd_flags) == num_tokens:
            cd_mask = None
        elif not any(cd_flags):
            m_ref_cat = None
            cd_mask = None
        else:
            padded_flags = cd_flags + [False] * max(0, num_tokens - len(cd_flags))
            cd_mask = torch.tensor(padded_flags, dtype=torch.bool, device=m_prev_cat.device)

        return self.model.forward_coda(positions, m_prev_cat, m_ref_cat, cd_mask)
