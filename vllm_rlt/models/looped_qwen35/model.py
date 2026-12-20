"""Loop-level Prelude/Core/Coda execution for Looped Qwen3.8-27B (v3.1) in vLLM-RLT."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import safetensors.torch as st_torch
import torch
from torch import nn
from vllm.compilation.decorators import ignore_torch_compile
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5ForCausalLMBase,
    Qwen3_5Model,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, maybe_prefix
from vllm.sequence import IntermediateTensors

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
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
    project_cross_pass_mids,
)
from vllm_rlt.worker.loop_execution import (
    LoopExecution,
    LoopStateStore,
    PreparedBatch,
    loop_execution,
)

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

    anchor: torch.Tensor | None
    m_prev: torch.Tensor | None = None
    m_penult: torch.Tensor | None = None
    executed_passes: int = 0


@dataclass(slots=True)
class _Qwen35BatchState:
    """Batch-resident ``(3, num_tokens, hidden)`` state for zero-copy same-batch steps."""

    stack: torch.Tensor
    executed_passes: int
    spans: tuple[LoopSpan, ...]
    states_by_request: LoopStateStore
    preserve_residual: bool = False
    has_prelude_residual: bool = False

    def unpack(self) -> None:
        ep = self.executed_passes
        offset = 0
        for span in self.spans:
            end = offset + span.token_count
            keep_m_prev = ep > 0 or (self.preserve_residual and self.has_prelude_residual)
            keep_m_penult = span.last_core and (ep > 1 or (self.preserve_residual and ep == 1))
            self.states_by_request.setdefault(span.request_id, {})[span.token_start] = (
                _LoopedQwenState(
                    anchor=None if span.last_core else self.stack[0, offset:end].clone(),
                    m_prev=self.stack[1, offset:end].clone() if keep_m_prev else None,
                    m_penult=self.stack[2, offset:end].clone() if keep_m_penult else None,
                    executed_passes=ep,
                )
            )
            offset = end


def _share_layer_base_modules(
    dst_layer: Qwen3_5DecoderLayer, src_layer: Qwen3_5DecoderLayer
) -> None:
    """Share frozen weight-bearing submodules by reference across extra Core passes.

    Each extra pass keeps its own ``Attention`` and ``QwenGatedDeltaNetAttention``
    cache/state instances under distinct layer prefixes while reusing pass-0 trunk weights.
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
    dtype: torch.dtype,
    device: torch.device,
    config: Any,
    max_slot: int | None = None,
) -> int:
    """Wrap linear projections on ``layer`` with pre-folded ``SlicedLoRALinear``s."""
    n_attached = 0

    def _fold_required(sub_key: str) -> tuple[torch.Tensor, torch.Tensor]:
        pair = fold_lora_pair(
            tensors,
            f"{key_prefix}.{sub_key}",
            lora_alpha=lora_alpha,
            p_idx=p_idx,
            rem_idx=rem_idx,
            dtype=dtype,
            max_slot=max_slot,
        )
        if pair is None:
            raise ValueError(f"Missing required v3.1 LoRA projection {key_prefix}.{sub_key!r}")
        return pair[0].to(device=device), pair[1].to(device=device)

    def _wrap(
        owner: nn.Module,
        attr: str,
        slices: list[tuple[int, int, torch.Tensor, torch.Tensor]],
    ) -> None:
        mod = getattr(owner, attr)
        if isinstance(mod, SlicedLoRALinear):
            mod = mod.base
        setattr(owner, attr, SlicedLoRALinear(mod, slices))

    if layer.layer_type == "linear_attention":
        la = layer.linear_attn
        key_dim = config.linear_num_key_heads * config.linear_key_head_dim
        val_dim = config.linear_num_value_heads * config.linear_value_head_dim
        qkv_dim = key_dim + key_dim + val_dim
        num_v_heads = config.linear_num_value_heads

        pqkv = _fold_required("linear_attn.in_proj_qkv")
        _wrap(la, "in_proj_qkvz", [(0, qkv_dim, pqkv[0], pqkv[1])])
        n_attached += 1

        pb = _fold_required("linear_attn.in_proj_b")
        pa = _fold_required("linear_attn.in_proj_a")
        _wrap(
            la,
            "in_proj_ba",
            [(0, num_v_heads, pb[0], pb[1]), (num_v_heads, 2 * num_v_heads, pa[0], pa[1])],
        )
        n_attached += 2

        po = _fold_required("linear_attn.out_proj")
        _wrap(la, "out_proj", [(0, config.hidden_size, po[0], po[1])])
        n_attached += 1
    else:
        sa = layer.self_attn
        q_mult = 2 if getattr(config, "attn_output_gate", True) else 1
        q_dim = config.num_attention_heads * config.head_dim * q_mult
        kv_dim = config.num_key_value_heads * config.head_dim

        pq = _fold_required("self_attn.q_proj")
        pk = _fold_required("self_attn.k_proj")
        pv = _fold_required("self_attn.v_proj")
        _wrap(
            sa,
            "qkv_proj",
            [
                (0, q_dim, pq[0], pq[1]),
                (q_dim, q_dim + kv_dim, pk[0], pk[1]),
                (q_dim + kv_dim, q_dim + 2 * kv_dim, pv[0], pv[1]),
            ],
        )
        n_attached += 3

        po = _fold_required("self_attn.o_proj")
        _wrap(sa, "o_proj", [(0, config.hidden_size, po[0], po[1])])
        n_attached += 1

    inter = config.intermediate_size
    pu = _fold_required("mlp.up_proj")
    _wrap(layer.mlp, "gate_up_proj", [(inter, 2 * inter, pu[0], pu[1])])
    n_attached += 1
    pd = _fold_required("mlp.down_proj")
    _wrap(layer.mlp, "down_proj", [(0, config.hidden_size, pd[0], pd[1])])
    n_attached += 1

    return n_attached


def _stage_bool_mask(flags: list[bool], device: torch.device) -> torch.Tensor:
    if device.type == "cuda":
        return torch.tensor(flags, dtype=torch.bool, pin_memory=True).to(device, non_blocking=True)
    return torch.tensor(flags, dtype=torch.bool, device=device)


def _validate_runtime_config(vllm_config: VllmConfig) -> None:
    text_cfg = vllm_config.model_config.hf_text_config
    model_type = getattr(text_cfg, "model_type", None)
    if model_type != "qwen3_5_text":
        raise ValueError(
            f"LoopQwen3_5Model requires dense text model_type == 'qwen3_5_text', got {model_type!r}"
        )
    if get_tensor_model_parallel_world_size() != 1:
        raise ValueError("LoopQwen3_5Model currently requires tensor_parallel_size == 1")
    if get_pp_group().world_size != 1:
        raise ValueError("LoopQwen3_5Model currently requires pipeline_parallel_size == 1")
    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    if getattr(parallel_cfg, "data_parallel_size", 1) != 1:
        raise ValueError("LoopQwen3_5Model currently requires data_parallel_size == 1")
    if getattr(parallel_cfg, "prefill_context_parallel_size", 1) != 1:
        raise ValueError("LoopQwen3_5Model requires prefill_context_parallel_size == 1")
    if getattr(parallel_cfg, "decode_context_parallel_size", 1) != 1:
        raise ValueError("LoopQwen3_5Model requires decode_context_parallel_size == 1")
    if getattr(parallel_cfg, "use_ubatching", False):
        raise ValueError("LoopQwen3_5Model does not support ubatching")
    if getattr(vllm_config, "lora_config", None) is not None:
        raise ValueError("LoopQwen3_5Model does not support runtime LoRA (--enable-lora)")
    if getattr(vllm_config, "speculative_config", None) is not None:
        raise ValueError("LoopQwen3_5Model does not support speculative decoding")
    if vllm_config.cache_config.use_replayssm:
        raise ValueError("LoopQwen3_5Model does not yet support ReplaySSM in vLLM-RLT")
    if vllm_config.cache_config.enable_prefix_caching:
        raise ValueError(
            "LoopQwen3_5Model does not yet support prefix caching in vLLM-RLT because "
            "MambaManager.cache_blocks_on_free() can publish shallow-decode GDN blocks "
            "that contaminate subsequent full-depth prefix hits; pass --no-enable-prefix-caching."
        )


@ignore_torch_compile
class LoopQwen3_5Model(Qwen3_5Model):
    """Frozen Qwen3.8-27B trunk wrapped with v3.1 per-pass recurrent workspace adapters."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        loop_cfg: LoopedQwen3_5Config | None = None,
    ) -> None:
        _validate_runtime_config(vllm_config)
        resolved_cfg = loop_cfg or resolve_looped_qwen_config(vllm_config.model_config)

        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.loop_cfg = resolved_cfg
        num_passes = self.loop_cfg.num_passes
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        hidden = self.config.hidden_size

        self.loop_pass_layers = nn.ModuleList()
        self.workspace_entries = nn.ModuleList()
        self.cross_pass_mixers = nn.ModuleList()
        self._pass_mix_a_eff: list[torch.Tensor | None] = []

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
                    extra_layer = Qwen3_5DecoderLayer(
                        vllm_config,
                        layer_type=layer_types[lid],
                        prefix=f"{prefix}.loop_pass_{pass_tag}.layers.{lid}",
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
        """Load the local v3.1 adapter checkpoint and pre-fold per-pass gates and LoRAs."""
        if self._loop_adapters_loaded or self.loop_cfg.num_passes <= 1:
            return
        embed_weight = cast(torch.Tensor, self.embed_tokens.weight)
        dev, dtype = embed_weight.device, embed_weight.dtype
        ckpt_path = self.loop_cfg.ckpt_path

        if not ckpt_path:
            if not self.loop_cfg.allow_zero_init:
                raise ValueError(
                    "LoopQwen3_5Model with num_passes > 1 requires an adapter checkpoint; "
                    'pass ckpt_path="zero" explicitly only for zero-initialized testing.'
                )
            for we in self.workspace_entries:
                we.to(dev)
            for pass_mixers_mod in self.cross_pass_mixers:
                for mx in cast(nn.ModuleList, pass_mixers_mod):
                    mx.to(dev)
            logger.warning(
                "LoopQwen3_5Model running with num_passes=%d and explicit zero-init adapters "
                "(debug/ablation control only; extra Core passes still execute).",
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

        self._pass_mix_a_eff = []
        for p in range(1, num_passes):
            p_idx = p - 1
            rem_idx = num_passes - 1 - p
            we = cast(PreFoldedWorkspaceEntry, self.workspace_entries[p - 1])
            we.load_from_ckpt(
                tensors,
                p_idx=p_idx,
                rem_idx=rem_idx,
                dev=dev,
                dtype=dtype,
                max_slot=max_slot,
            )
            pass_mixers = cast(nn.ModuleList, self.cross_pass_mixers[p - 1])
            pass_layers = cast(nn.ModuleList, self.loop_pass_layers[p - 1])
            stacked_a_parts: list[torch.Tensor] = []
            for i in range(ce - cs):
                mx = cast(PreFoldedCrossPassMixer, pass_mixers[i])
                mx.load_from_ckpt(
                    tensors,
                    step_idx=i,
                    p_idx=p_idx,
                    rem_idx=rem_idx,
                    dev=dev,
                    dtype=dtype,
                    max_slot=max_slot,
                )
                stacked_a_parts.append(mx._mix_a_eff_t)
                total_loras += _attach_layer_loras(
                    cast(Qwen3_5DecoderLayer, pass_layers[i]),
                    tensors,
                    key_prefix=f"core_steps.{i}.layer",
                    lora_alpha=self.loop_cfg.lora_alpha,
                    p_idx=p_idx,
                    rem_idx=rem_idx,
                    dtype=dtype,
                    device=dev,
                    config=self.config,
                    max_slot=max_slot,
                )
            self._pass_mix_a_eff.append(
                torch.cat(stacked_a_parts, dim=1).contiguous() if stacked_a_parts else None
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
                dtype=dtype,
                device=dev,
                config=self.config,
            )

        if total_loras == 0:
            raise ValueError(
                f"No v3.1 LoRA projection weights matched in adapter checkpoint {ckpt_path!r}"
            )

        self._loop_adapters_loaded = True
        logger.info(
            "Loaded Looped Qwen3.8 v3.1 adapters from %s (T=%d, %d LoRA wrappers, omega=%.3f)",
            ckpt_path,
            num_passes,
            total_loras,
            self.loop_cfg.loop_cd_omega,
        )

    def _run_prelude_layers(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        residual: torch.Tensor | None = None
        for lid in range(0, self.loop_cfg.core_start):
            hidden_states, residual = self.layers[lid](
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
        return hidden_states, residual

    def forward_prelude(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states, residual = self._run_prelude_layers(positions, hidden_states)
        return hidden_states if residual is None else hidden_states + residual

    def _run_core0_layers(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        for lid in range(self.loop_cfg.core_start, self.loop_cfg.core_end):
            hidden_states, residual = self.layers[lid](
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
        return hidden_states, residual

    def forward_core_pass(
        self,
        positions: torch.Tensor,
        depth: int,
        anchor: torch.Tensor,
        m_prev: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        if depth == 0:
            hidden_states, residual = self._run_core0_layers(positions, anchor, None)
            return hidden_states if residual is None else hidden_states + residual

        assert m_prev is not None
        x = self.workspace_entries[depth - 1](anchor, m_prev)
        pass_layers = cast(nn.ModuleList, self.loop_pass_layers[depth - 1])
        pass_mixers = cast(nn.ModuleList, self.cross_pass_mixers[depth - 1])
        pass_mix_a_eff = getattr(self, "_pass_mix_a_eff", ())
        stacked_a_eff = pass_mix_a_eff[depth - 1] if depth - 1 < len(pass_mix_a_eff) else None
        mid_all: torch.Tensor | None = None
        rank = self.loop_cfg.mixer_rank
        if (
            stacked_a_eff is not None
            and m_prev.is_cuda
            and m_prev.numel() > 0
            and m_prev.dtype == stacked_a_eff.dtype
            and ce > cs
        ):
            first_mx = cast(PreFoldedCrossPassMixer, pass_mixers[0])
            mid_all = project_cross_pass_mids(m_prev, stacked_a_eff, eps=first_mx.norm.eps)

        res: torch.Tensor | None = None
        for i in range(ce - cs):
            mid_i = mid_all[:, i * rank : (i + 1) * rank] if mid_all is not None else None
            x = pass_mixers[i](x, m_prev, residual=res, precomputed_mid=mid_i)
            x, res = pass_layers[i](
                positions=positions,
                hidden_states=x,
                residual=None,
            )
        return x if res is None else x + res

    def forward_coda(
        self,
        positions: torch.Tensor,
        m_prev: torch.Tensor,
        m_ref: torch.Tensor | None = None,
        cd_mask: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = m_prev
        if residual is None and self.loop_cfg.loop_cd_omega != 0.0 and m_ref is not None:
            hidden_states = apply_loopcd_hidden(
                hidden_states,
                m_ref,
                omega=self.loop_cfg.loop_cd_omega,
                token_mask=cd_mask,
            )

        for lid in range(self.loop_cfg.core_end, len(self.layers)):
            hidden_states, residual = self.layers[lid](
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
        norm_out = self.norm(hidden_states, residual)
        return norm_out[0] if isinstance(norm_out, tuple) else norm_out

    def forward(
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
        m_prev = self.forward_core_pass(positions, 0, anchor)
        m_penult = m_prev
        for p in range(1, num_passes):
            m_penult = m_prev
            m_prev = self.forward_core_pass(positions, p, anchor, m_prev)
        return self.forward_coda(positions, m_prev, m_penult)

    forward_full = forward


class LoopQwen3_5ForCausalLM(Qwen3_5ForCausalLMBase, WeightReloadValidator):
    """Text-only Looped Qwen3.8-27B (v3.1) integrated with the vLLM-RLT loop scheduler."""

    rlt_loop_ops = True
    model: LoopQwen3_5Model

    @classmethod
    def get_model_state_cls(cls):
        from vllm_rlt.models.looped_qwen35.model_state import LoopQwen3_5ModelState

        return LoopQwen3_5ModelState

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
        self._cd_true_buf: torch.Tensor | None = None
        self._cd_false_buf: torch.Tensor | None = None

    def validate_weight_reload(self) -> None:
        if self.model.loop_cfg.num_passes > 1:
            raise NotImplementedError(
                "LoopedQwen3_5ForCausalLM does not support live weight reloading when "
                "num_passes > 1 because extra passes share base trunk weights and wrap "
                "projections in pre-folded SlicedLoRALinear modules."
            )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if self.model._loop_adapters_loaded:
            self.validate_weight_reload()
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

    def _preserve_residual(self) -> bool:
        return self.model.loop_cfg.num_passes == 1

    def _const_cd_mask(self, num_tokens: int, value: bool, device: torch.device) -> torch.Tensor:
        attr = "_cd_true_buf" if value else "_cd_false_buf"
        buf: torch.Tensor | None = getattr(self, attr, None)
        if buf is None or buf.device != device or buf.shape[0] < num_tokens:
            buf = torch.full((max(num_tokens, 64),), value, dtype=torch.bool, device=device)
            setattr(self, attr, buf)
        return buf[:num_tokens]

    @staticmethod
    def _pack_state_stack(
        slot_parts: Sequence[tuple[int, list[torch.Tensor]]],
        num_tokens: int,
    ) -> torch.Tensor:
        first = slot_parts[0][1][0]
        live_rows = sum(part.shape[0] for part in slot_parts[0][1])
        if live_rows > num_tokens:
            raise ValueError(
                f"Unexpected row count {live_rows} exceeding target {num_tokens} in loop state"
            )
        stack = first.new_empty((3, num_tokens, first.shape[-1]))
        for slot, parts in slot_parts:
            if len(parts) == 1:
                stack[slot, :live_rows].copy_(parts[0])
            else:
                torch.cat(parts, dim=0, out=stack[slot, :live_rows])
            if live_rows < num_tokens:
                stack[slot, live_rows:].zero_()
        return stack

    @staticmethod
    def _will_use_full_graph(step: LoopExecution, num_tokens: int) -> bool:
        graphs = step.cudagraph_manager
        if graphs is None or graphs.mode_for(step) is not CUDAGraphMode.FULL:
            return False
        sizes = getattr(graphs, "sizes", None)
        return sizes is None or num_tokens in sizes

    def _run_op(
        self,
        step: LoopExecution,
        variant: tuple[Any, ...],
        fn: Any,
        stack: torch.Tensor,
        positions: torch.Tensor,
        *extra_inputs: torch.Tensor | None,
        stack_input_blocks: int,
        stack_output_blocks: int,
    ) -> torch.Tensor:
        graphs = step.cudagraph_manager
        if graphs is not None and self._will_use_full_graph(step, int(positions.shape[-1])):
            output, _ = graphs.run(
                variant,
                step,
                fn,
                stack,
                positions,
                *extra_inputs,
                mode=CUDAGraphMode.FULL,
                stack_input_blocks=stack_input_blocks,
                stack_output_blocks=stack_output_blocks,
                positions_index=1,
            )
            return output
        return fn(stack, positions, *extra_inputs)

    def _exec_prelude_ids(
        self,
        stack: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.model.embed_input_ids(input_ids)
        return self._exec_prelude_embeds(stack, positions, hidden_states)

    def _exec_prelude_embeds(
        self,
        stack: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor,
    ) -> torch.Tensor:
        if self._preserve_residual():
            h_pre, r_pre = self.model._run_prelude_layers(positions, inputs_embeds)
            stack[0].copy_(h_pre)
            if r_pre is not None:
                stack[1].copy_(r_pre)
            return stack[0]
        anchor = self.model.forward_prelude(positions, inputs_embeds)
        stack[0].copy_(anchor)
        return stack[0]

    def _exec_core_pass(
        self,
        depth: int,
        stack: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        if depth == 0 and self._preserve_residual():
            r_in = stack[1] if self.model.loop_cfg.core_start > 0 else None
            h_core, r_core = self.model._run_core0_layers(positions, stack[0], r_in)
            if r_core is not None:
                stack[2].copy_(r_core)
            stack[1].copy_(h_core)
            return stack[1]
        if depth == 0:
            m0 = self.model.forward_core_pass(positions, 0, stack[0])
            stack[1].copy_(m0)
            stack[2].copy_(m0)
            return stack[1]
        m_next = self.model.forward_core_pass(positions, depth, stack[0], stack[1])
        stack[2].copy_(stack[1])
        stack[1].copy_(m_next)
        return stack[1]

    def _exec_coda(
        self,
        stack: torch.Tensor,
        positions: torch.Tensor,
        cd_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._preserve_residual():
            return self.model.forward_coda(positions, stack[1], None, None, residual=stack[2])
        m_ref = stack[2] if cd_mask is not None else None
        return self.model.forward_coda(positions, stack[1], m_ref, cd_mask)

    def _exec_coda_skip_eager(
        self,
        stack: torch.Tensor,
        positions: torch.Tensor,
        cd_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not torch.cuda.is_current_stream_capturing():
            cd_mask = None
        return self._exec_coda(stack, positions, cd_mask)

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
            return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
        prepared = step.prepared_batch
        if prepared is not None and not prepared.keep_model_state:
            prepared = None
        if step.op is LoopOp.PRELUDE:
            return self._forward_prelude(step, input_ids, positions, inputs_embeds, prepared)
        if step.op is LoopOp.CORE:
            return self._forward_core(step, positions, prepared)
        if step.op is LoopOp.CODA:
            return self._forward_coda(step, positions, prepared)
        raise ValueError(f"Unsupported loop operation {step.op!r}")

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
        num_tokens = int(positions.shape[-1])
        if inputs_embeds is not None:
            dtype, device, hidden = (
                inputs_embeds.dtype,
                inputs_embeds.device,
                inputs_embeds.shape[-1],
            )
            fn: Any = self._exec_prelude_embeds
            arg1: torch.Tensor = inputs_embeds
            variant: tuple[Any, ...] = ("prelude", "embeds")
        else:
            assert input_ids is not None
            emb_w = cast(torch.Tensor, self.model.embed_tokens.weight)
            dtype, device, hidden = emb_w.dtype, emb_w.device, emb_w.shape[-1]
            fn = self._exec_prelude_ids
            arg1 = input_ids
            variant = ("prelude", "ids")

        preserve_res = self._preserve_residual()
        has_pre_res = preserve_res and self.model.loop_cfg.core_start > 0
        stack = torch.empty((3, num_tokens, hidden), dtype=dtype, device=device)
        out = self._run_op(
            step,
            variant,
            fn,
            stack,
            positions,
            arg1,
            stack_input_blocks=0,
            stack_output_blocks=2 if has_pre_res else 1,
        )
        if step.graph_stack is not None:
            stack = step.graph_stack

        spans = step.ordered_spans
        batch_state = _Qwen35BatchState(
            stack,
            0,
            spans,
            step.states_by_request,
            preserve_residual=preserve_res,
            has_prelude_residual=has_pre_res,
        )
        if prepared is not None:
            prepared.packed_state = batch_state
        else:
            batch_state.unpack()
        return out

    def _forward_core(
        self,
        step: LoopExecution,
        positions: torch.Tensor,
        prepared: PreparedBatch | None,
    ) -> torch.Tensor:
        spans = step.ordered_spans
        depth = spans[0].depth
        if any(span.depth != depth for span in spans[1:]):
            raise RuntimeError("LoopQwen3_5ForCausalLM expects homogeneous depth per CORE group")

        preserve_res = self._preserve_residual()
        has_pre_res = preserve_res and self.model.loop_cfg.core_start > 0
        needs_slot1 = depth > 0 or has_pre_res
        num_tokens = int(positions.shape[-1])
        pending = prepared.packed_state if prepared is not None else None
        if isinstance(pending, _Qwen35BatchState):
            assert prepared is not None
            prepared.packed_state = None
            stack = pending.stack
        else:
            anchors: list[torch.Tensor] = []
            prevs: list[torch.Tensor] = []
            for span in spans:
                req_states = step.states_by_request[span.request_id]
                state = req_states.pop(span.token_start)
                if not req_states:
                    step.states_by_request.pop(span.request_id, None)
                assert isinstance(state, _LoopedQwenState)
                assert state.anchor is not None
                anchors.append(state.anchor)
                if needs_slot1:
                    assert state.m_prev is not None
                    prevs.append(state.m_prev)
            slot_parts: list[tuple[int, list[torch.Tensor]]] = [(0, anchors)]
            if needs_slot1:
                slot_parts.append((1, prevs))
            stack = self._pack_state_stack(slot_parts, num_tokens)

        def _core_fn(s: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
            return self._exec_core_pass(depth, s, pos)

        out = self._run_op(
            step,
            ("core", depth),
            _core_fn,
            stack,
            positions,
            stack_input_blocks=2 if needs_slot1 else 1,
            stack_output_blocks=3,
        )
        if step.graph_stack is not None:
            stack = step.graph_stack

        batch_state = _Qwen35BatchState(
            stack,
            depth + 1,
            spans,
            step.states_by_request,
            preserve_residual=preserve_res,
            has_prelude_residual=has_pre_res,
        )
        if prepared is not None:
            prepared.packed_state = batch_state
        else:
            batch_state.unpack()
        return out

    def _forward_coda(
        self,
        step: LoopExecution,
        positions: torch.Tensor,
        prepared: PreparedBatch | None,
    ) -> torch.Tensor:
        spans = step.ordered_spans
        num_tokens = int(positions.shape[-1])
        preserve_res = self._preserve_residual()
        min_cd_passes = 3 if self.model.loop_cfg.num_passes >= 3 else 2

        use_full_graph = self._will_use_full_graph(step, num_tokens)
        cd_enabled = not preserve_res and self.model.loop_cfg.loop_cd_omega != 0.0

        pending = prepared.packed_state if prepared is not None else None
        ep_uniform: int | None = None
        ep_list: list[int] | None = None
        if isinstance(pending, _Qwen35BatchState):
            assert prepared is not None
            prepared.packed_state = None
            stack = pending.stack
            ep_uniform = pending.executed_passes
        else:
            prevs: list[torch.Tensor] = []
            refs: list[torch.Tensor] = []
            ep_list = []
            for span in spans:
                req_states = step.states_by_request[span.request_id]
                state = req_states.pop(span.token_start)
                assert isinstance(state, _LoopedQwenState)
                assert state.m_prev is not None
                m_prev = state.m_prev
                m_penult = state.m_penult
                if span.coda_remainder:
                    end = span.token_count + span.coda_remainder
                    assert m_prev.shape[0] == end
                    req_states[span.token_end] = _LoopedQwenState(
                        anchor=None,
                        m_prev=m_prev[span.token_count : end],
                        m_penult=m_penult[span.token_count : end] if m_penult is not None else None,
                        executed_passes=state.executed_passes,
                    )
                    m_prev = m_prev[: span.token_count]
                    m_penult = m_penult[: span.token_count] if m_penult is not None else None
                if not req_states:
                    step.states_by_request.pop(span.request_id, None)
                prevs.append(m_prev)
                if preserve_res:
                    assert m_penult is not None
                    refs.append(m_penult)
                else:
                    refs.append(m_penult if m_penult is not None else m_prev)
                ep_list.append(state.executed_passes)
            needs_slot2 = preserve_res or (
                cd_enabled and (use_full_graph or any(ep >= min_cd_passes for ep in ep_list))
            )
            slot_parts: list[tuple[int, list[torch.Tensor]]] = [(1, prevs)]
            if needs_slot2:
                slot_parts.append((2, refs))
            stack = self._pack_state_stack(slot_parts, num_tokens)

        cd_mask: torch.Tensor | None = None
        all_below_cd = False
        if cd_enabled:
            if ep_uniform is not None:
                if ep_uniform >= min_cd_passes:
                    cd_mask = self._const_cd_mask(num_tokens, True, stack.device)
                else:
                    all_below_cd = True
                    if use_full_graph:
                        cd_mask = self._const_cd_mask(num_tokens, False, stack.device)
            else:
                assert ep_list is not None
                if all(ep >= min_cd_passes for ep in ep_list):
                    cd_mask = self._const_cd_mask(num_tokens, True, stack.device)
                elif all(ep < min_cd_passes for ep in ep_list):
                    all_below_cd = True
                    if use_full_graph:
                        cd_mask = self._const_cd_mask(num_tokens, False, stack.device)
                else:
                    cd_flags: list[bool] = []
                    for span, ep in zip(spans, ep_list, strict=True):
                        cd_flags.extend([ep >= min_cd_passes] * span.token_count)
                    padded_flags = cd_flags + [False] * max(0, num_tokens - len(cd_flags))
                    cd_mask = _stage_bool_mask(padded_flags, stack.device)

        coda_fn = (
            self._exec_coda_skip_eager
            if (all_below_cd and cd_mask is not None)
            else self._exec_coda
        )
        extra_inputs: tuple[torch.Tensor, ...] = (cd_mask,) if cd_mask is not None else ()
        return self._run_op(
            step,
            ("coda",),
            coda_fn,
            stack,
            positions,
            *extra_inputs,
            stack_input_blocks=3,
            stack_output_blocks=0,
        )
