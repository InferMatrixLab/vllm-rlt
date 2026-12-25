"""Looped Qwen4-35B-A3B / Qwen3.8-Flash-Next model adapter for vllm-rlt."""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.utils import WeightsMapper, maybe_prefix
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.models.loop_kv_scales import propagate_loop_pass_kv_scales
from vllm_rlt.models.looped_qwen4.config import (
    LoopedQwenConfig,
    load_ckpt_metadata_json,
    resolve_adapter_checkpoint,
    resolve_looped_qwen_config,
)
from vllm_rlt.models.looped_qwen4.layers import (
    HCPreFoldedCrossPassMixer,
    HCPreFoldedWorkspaceEntry,
    LoopedCodaState,
    LoopedCoreState,
    ResidualGate,
    SlicedLoRALinear,
    _clamp_slot,
    fold_lora_pair,
    outlier_guarded_loopcd_hidden,
    riccati_damp_step,
    zero_loop_modules,
)
from vllm_rlt.worker.loop_execution import (
    LoopExecution,
    LoopStateStore,
    PreparedBatch,
    loop_execution,
)

_StateT = TypeVar("_StateT")


def _resolve_vq4_impl_module() -> Any:
    """Resolve active upstream ``vllm.models.qwen4_exp`` backend module (nvidia or amd)."""
    if current_platform.is_xpu() or current_platform.is_tpu():
        raise NotImplementedError("Qwen4Exp currently supports CUDA and ROCm platforms")
    if current_platform.is_rocm():
        return importlib.import_module("vllm.models.qwen4_exp.amd.model")
    return importlib.import_module("vllm.models.qwen4_exp.nvidia.model")


_vq4_impl = _resolve_vq4_impl_module()

if TYPE_CHECKING:
    from vllm.models.qwen4_exp.nvidia.model import (
        Qwen4ExpDecoderLayer,
        Qwen4ExpModel,
    )
    from vllm.models.qwen4_exp.nvidia.model import (
        Qwen4ExpForCausalLM as Qwen4ExpForCausalLMBase,
    )
    from vllm.models.qwen4_exp.nvidia.model import (
        Qwen4ExpForConditionalGeneration as Qwen4ExpForConditionalGenerationBase,
    )
else:
    Qwen4ExpDecoderLayer = _vq4_impl.Qwen4ExpDecoderLayer
    Qwen4ExpModel = _vq4_impl.Qwen4ExpModel
    Qwen4ExpForCausalLMBase = _vq4_impl.Qwen4ExpForCausalLM
    Qwen4ExpForConditionalGenerationBase = _vq4_impl.Qwen4ExpForConditionalGeneration


def _share_qwen4_layer_base_modules(dst_layer: Any, src_layer: Any) -> None:
    """Share all frozen weight-bearing submodules from ``src_layer`` into ``dst_layer``.

    Keeps stateful per-pass owners distinct (``linear_attn``, ``self_attn``,
    ``self_attn.indexer``, and ``mlp.experts`` MoE runner shell) while sharing
    routed expert weights, hyper-connections, and attention projections by reference.
    """
    dst_layer.attn_hyper_connection = src_layer.attn_hyper_connection
    dst_layer.mlp_hyper_connection = src_layer.mlp_hyper_connection

    src_mlp = src_layer.mlp
    dst_mlp = dst_layer.mlp
    dst_mlp.gate = src_mlp.gate
    dst_mlp.shared_expert_gate = src_mlp.shared_expert_gate
    if hasattr(src_mlp.experts, "routed_experts"):
        dst_mlp.experts.routed_experts = src_mlp.experts.routed_experts
        dst_mlp.experts.gate = dst_mlp.gate
    else:
        dst_mlp.experts = src_mlp.experts

    if src_mlp.shared_expert is not None:
        src_se = src_mlp.shared_expert
        dst_se = dst_mlp.shared_expert
        dst_se.gate_up_proj = src_se.gate_up_proj
        dst_se.down_proj = src_se.down_proj
        dst_se.expert_gate = src_se.expert_gate
        dst_se.act_fn = src_se.act_fn

    if src_layer.layer_type == "linear_attention":
        src_la = src_layer.linear_attn
        dst_la = dst_layer.linear_attn
        dst_la.in_proj_qkvz = src_la.in_proj_qkvz
        dst_la.in_proj_ba = src_la.in_proj_ba
        dst_la.out_proj = src_la.out_proj
        dst_la.conv1d = src_la.conv1d
        dst_la.A_log = src_la.A_log
        dst_la.dt_bias = src_la.dt_bias
        dst_la.norm = src_la.norm
    else:
        src_sa = src_layer.self_attn
        dst_sa = dst_layer.self_attn
        dst_sa.qkv_proj = src_sa.qkv_proj
        dst_sa.o_proj = src_sa.o_proj
        dst_sa.q_norm = src_sa.q_norm
        dst_sa.k_norm = src_sa.k_norm
        dst_sa.rotary_emb = src_sa.rotary_emb
        src_idx = getattr(src_sa, "indexer", None)
        if src_idx is not None:
            dst_idx = dst_sa.indexer
            dst_idx.q_layernorm = src_idx.q_layernorm
            dst_idx.k_layernorm = src_idx.k_layernorm
            dst_idx.rotary_emb = src_idx.rotary_emb
            if hasattr(src_idx, "index_qk_proj"):
                dst_idx.index_qk_proj = src_idx.index_qk_proj


def _plan_qwen4_layer_loras(
    layer: Any,
    tensors: dict[str, torch.Tensor],
    *,
    key_prefix: str,
    lora_alpha: float,
    pass_indices: tuple[int, int] | None,
    fp32_eval: bool,
    dtype: torch.dtype,
    device: torch.device,
    config: Any,
    max_slot: int | None = None,
    allow_new_wrappers: bool = True,
) -> list[Callable[[], None]]:
    """Validate and stage pre-folded ``SlicedLoRALinear`` updates for one Qwen4 layer."""
    commits: list[Callable[[], None]] = []

    def _fold(sub_key: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        pair = fold_lora_pair(
            tensors,
            f"{key_prefix}.{sub_key}",
            lora_alpha=lora_alpha,
            pass_indices=pass_indices,
            dtype=dtype,
            max_slot=max_slot,
        )
        return (pair[0].to(device=device), pair[1].to(device=device)) if pair is not None else None

    def _stage(
        owner: Any,
        attr: str,
        slices: list[tuple[int, int, torch.Tensor, torch.Tensor]],
    ) -> None:
        mod = getattr(owner, attr)
        if isinstance(mod, SlicedLoRALinear):
            mod.validate_slices(slices, allow_partial=True)

            def _update(
                m: SlicedLoRALinear = mod,
                s: list[tuple[int, int, torch.Tensor, torch.Tensor]] = slices,
            ) -> None:
                m.copy_validated_slices_(s)

            commits.append(_update)
            return
        if not allow_new_wrappers:
            raise RuntimeError(
                "Cannot attach new SlicedLoRALinear topology during adapter hot-reload."
            )
        wrapped = SlicedLoRALinear(mod, slices, fp32_eval=fp32_eval)

        def _attach(
            o: Any = owner,
            a: str = attr,
            w: SlicedLoRALinear = wrapped,
        ) -> None:
            setattr(o, a, w)

        commits.append(_attach)

    hidden = int(config.hidden_size)
    targets: list[tuple[Any, str, list[tuple[str, int, int]]]] = []
    if layer.layer_type == "linear_attention":
        key_dim = int(config.linear_num_key_heads) * int(config.linear_key_head_dim)
        val_dim = int(config.linear_num_value_heads) * int(config.linear_value_head_dim)
        qkv_dim = 2 * key_dim + val_dim
        num_v = int(config.linear_num_value_heads)
        targets.extend(
            [
                (
                    layer.linear_attn,
                    "in_proj_qkvz",
                    [
                        ("linear_attn.in_proj_qkv", 0, qkv_dim),
                        ("linear_attn.in_proj_z", qkv_dim, qkv_dim + val_dim),
                    ],
                ),
                (
                    layer.linear_attn,
                    "in_proj_ba",
                    [
                        ("linear_attn.in_proj_b", 0, num_v),
                        ("linear_attn.in_proj_a", num_v, 2 * num_v),
                    ],
                ),
                (layer.linear_attn, "out_proj", [("linear_attn.out_proj", 0, hidden)]),
            ]
        )
    else:
        q_dim, k_dim, v_dim = (int(x) for x in layer.self_attn.qkv_proj.output_sizes[:3])
        targets.extend(
            [
                (
                    layer.self_attn,
                    "qkv_proj",
                    [
                        ("self_attn.q_proj", 0, q_dim),
                        ("self_attn.k_proj", q_dim, q_dim + k_dim),
                        ("self_attn.v_proj", q_dim + k_dim, q_dim + k_dim + v_dim),
                    ],
                ),
                (layer.self_attn, "o_proj", [("self_attn.o_proj", 0, hidden)]),
            ]
        )
    mlp = layer.mlp
    targets.append((mlp, "gate", [("mlp.gate", 0, int(config.num_experts))]))
    se = mlp.shared_expert
    if se is None and any(k.startswith(f"{key_prefix}.mlp.shared_expert.") for k in tensors):
        raise ValueError("Adapter requires unfused shared experts; disable shared-expert fusion")
    if se is not None:
        inter = int(config.shared_expert_intermediate_size)
        targets.extend(
            [
                (
                    se,
                    "gate_up_proj",
                    [
                        ("mlp.shared_expert.gate_proj", 0, inter),
                        ("mlp.shared_expert.up_proj", inter, 2 * inter),
                    ],
                ),
                (se, "down_proj", [("mlp.shared_expert.down_proj", 0, hidden)]),
            ]
        )
    for owner, attr, parts in targets:
        slices = []
        for name, start, end in parts:
            pair = _fold(name)
            if pair is not None:
                slices.append((start, end, *pair))
        if slices:
            _stage(owner, attr, slices)
    # MoERunner routes through its own reference to the router projection.
    commits.append(lambda: setattr(mlp.experts, "gate", mlp.gate))

    return commits


def _slice_span_tensors(tensor: torch.Tensor, spans: Sequence[Any]) -> list[torch.Tensor]:
    if len(spans) == 1 and tensor.shape[0] == spans[0].token_count:
        return [tensor]
    parts: list[torch.Tensor] = []
    offset = 0
    for span in spans:
        end = offset + span.token_count
        parts.append(tensor[offset:end].clone())
        offset = end
    return parts


def _cat_span_tensors(parts: list[torch.Tensor]) -> torch.Tensor:
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


def _pop_span_states(
    step: LoopExecution, spans: Sequence[Any], state_type: type[_StateT]
) -> list[_StateT]:
    return [
        cast(_StateT, step.states_by_request[span.request_id].pop(span.token_start))
        for span in spans
    ]


@dataclass(slots=True)
class _Qwen4BatchState:
    """Batch-resident tensors reused across stages while a PreparedBatch stays live."""

    anchor: torch.Tensor
    m0: torch.Tensor | None
    m_prev: torch.Tensor | None
    m_penult: torch.Tensor | None
    spans: tuple[LoopSpan, ...]
    states_by_request: LoopStateStore

    def unpack(self) -> None:
        if self.m_prev is None:
            for span, part in zip(
                self.spans, _slice_span_tensors(self.anchor, self.spans), strict=True
            ):
                self.states_by_request.setdefault(span.request_id, {})[span.token_start] = part
            return
        assert self.m0 is not None and self.m_penult is not None
        m_prev_parts = _slice_span_tensors(self.m_prev, self.spans)
        m0_parts = (
            m_prev_parts if self.m0 is self.m_prev else _slice_span_tensors(self.m0, self.spans)
        )
        if self.m_penult is self.m_prev:
            m_penult_parts = m_prev_parts
        elif self.m_penult is self.m0:
            m_penult_parts = m0_parts
        else:
            m_penult_parts = _slice_span_tensors(self.m_penult, self.spans)
        anchor_parts = (
            _slice_span_tensors(self.anchor, self.spans)
            if any(not span.last_core for span in self.spans)
            else ()
        )
        for idx, span in enumerate(self.spans):
            state: LoopedCodaState = (
                LoopedCodaState(
                    m0=m0_parts[idx],
                    m_prev=m_prev_parts[idx],
                    m_penult=m_penult_parts[idx],
                )
                if span.last_core
                else LoopedCoreState(
                    anchor=anchor_parts[idx],
                    m0=m0_parts[idx],
                    m_prev=m_prev_parts[idx],
                    m_penult=m_penult_parts[idx],
                )
            )
            self.states_by_request.setdefault(span.request_id, {})[span.token_start] = state


class LoopedQwen4ExpModel(Qwen4ExpModel):
    """Recurrent Qwen4Exp backbone supporting eager full passes and RLT step execution."""

    loop_cfg: LoopedQwenConfig
    cd_omega_buf: torch.Tensor
    loop_pass_layers: nn.ModuleList
    workspace_entries: nn.ModuleList
    cross_pass_mixers: nn.ModuleList
    residual_gates: nn.ModuleList

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError("LoopedQwen4ExpModel currently requires tensor_parallel_size == 1")
        if get_pp_group().world_size != 1:
            raise ValueError("LoopedQwen4ExpModel currently requires pipeline_parallel_size == 1")
        cfg = resolve_looped_qwen_config(vllm_config.model_config)
        config = vllm_config.model_config.hf_text_config
        n_layers = config.num_hidden_layers
        if not (0 <= cfg.core_start < cfg.core_end < n_layers):
            raise ValueError(
                f"Invalid core slice [{cfg.core_start}, {cfg.core_end}) for {n_layers} layers"
            )
        if cfg.num_passes < 1:
            raise ValueError("num_passes must be positive")
        if cfg.mode not in ("gated_workspace", "anchor_reset", "residual_refine"):
            raise ValueError(f"Unsupported loop mode: {cfg.mode!r}")
        for pid in config.ple_layer_ids:
            if not (0 <= int(pid) - 1 < cfg.core_start):
                raise ValueError(f"PLE layer {pid} must precede core_start={cfg.core_start}")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.loop_cfg = cfg
        self._init_loop_cfg = replace(cfg)
        cs, ce = cfg.core_start, cfg.core_end

        T = self.loop_cfg.num_passes
        hidden = int(self.config.hidden_size)
        hc_count = int(self.config.hc_count)
        hc_hidden = hidden * hc_count
        eps = float(self.config.rms_norm_eps)

        self.loop_pass_layers = nn.ModuleList()
        self.workspace_entries = nn.ModuleList()
        self.cross_pass_mixers = nn.ModuleList()
        self.residual_gates = nn.ModuleList()
        self.register_buffer(
            "cd_omega_buf",
            torch.tensor([float(self.loop_cfg.loop_cd_omega)], dtype=torch.float32),
            persistent=False,
        )

        if T > 1:
            # Source: Qwen4ExpTextConfig.__post_init__ fills an absent layer_types list.
            layer_types = cast(list[str], self.config.layer_types)
            for p in range(1, T):
                # Alphabetic tag avoids digits before `.layers.{lid}` for extract_layer_index.
                pass_tag = chr(ord("a") + p)
                pass_layers = nn.ModuleList()
                pass_mixers = nn.ModuleList()
                for i in range(ce - cs):
                    lid = cs + i
                    extra_prefix = maybe_prefix(prefix, f"loop_pass_{pass_tag}.layers.{lid}")
                    extra_layer = Qwen4ExpDecoderLayer(
                        vllm_config,
                        layer_type=layer_types[lid],
                        prefix=extra_prefix,
                        topk_indices_buffer=self.topk_indices_buffer,
                    )
                    _share_qwen4_layer_base_modules(extra_layer, self.layers[lid])
                    pass_layers.append(extra_layer)
                    pass_mixers.append(
                        HCPreFoldedCrossPassMixer(
                            hidden, hc_count, self.loop_cfg.mixer_rank, eps=eps
                        )
                    )
                self.loop_pass_layers.append(pass_layers)
                if self.loop_cfg.mode == "gated_workspace":
                    self.workspace_entries.append(
                        HCPreFoldedWorkspaceEntry(
                            hidden, hc_count, self.loop_cfg.entry_rank, eps=eps
                        )
                    )
                elif self.loop_cfg.mode == "residual_refine":
                    self.residual_gates.append(ResidualGate(hc_hidden))
                self.cross_pass_mixers.append(pass_mixers)

        self._loop_adapters_loaded = False

    def _sync_cd_buffers(self, dev: torch.device) -> None:
        self.cd_omega_buf.data.fill_(float(self.loop_cfg.loop_cd_omega))
        self.cd_omega_buf.data = self.cd_omega_buf.data.to(device=dev)

    @torch.no_grad()
    def _zero_all_adapters(self) -> None:
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        n_coda = min(self.loop_cfg.coda_lora_layers, len(self.layers) - ce)
        base_lora_start = cs if self.loop_cfg.control_t1 else ce
        zero_loop_modules(
            cast(Sequence[HCPreFoldedWorkspaceEntry], self.workspace_entries),
            cast(Sequence[Sequence[HCPreFoldedCrossPassMixer]], self.cross_pass_mixers),
            cast(Sequence[Sequence[nn.Module]], self.loop_pass_layers),
            cast(Sequence[nn.Module], self.layers[base_lora_start : ce + n_coda]),
            residual_gates=cast(Sequence[ResidualGate], self.residual_gates),
        )

    def load_loop_adapters(self, ckpt_override: str | None = None) -> None:
        """Load safetensors adapter checkpoint or initialize all adapters to zero-identity."""
        if self.loop_cfg.num_passes <= 1 and not self.loop_cfg.control_t1:
            return
        if self._loop_adapters_loaded and ckpt_override is None:
            return
        target_ckpt = (
            resolve_adapter_checkpoint(ckpt_override)
            if ckpt_override is not None
            else self.loop_cfg.ckpt_path
        )
        embed_weight = cast(torch.Tensor, cast(Any, self.embed_tokens).weight)
        dev = embed_weight.device
        dtype = embed_weight.dtype

        if not target_ckpt:
            if ckpt_override is None:
                if self.loop_cfg.num_passes > 1 and not self.loop_cfg.allow_zero_init:
                    raise ValueError(
                        "LoopedQwen4ExpModel with num_passes > 1 requires an adapter checkpoint; "
                        'pass ckpt_path="zero" explicitly only for zero-initialized testing.'
                    )
            elif ckpt_override.strip().lower() != "zero":
                raise ValueError(
                    'Pass ckpt_override="zero" explicitly to zero-initialize adapters.'
                )
            self._zero_all_adapters()
            if ckpt_override is not None:
                self.loop_cfg = replace(
                    self._init_loop_cfg,
                    ckpt_path=None,
                    t_max=None,
                    loop_cd_omega=0.0,
                    allow_zero_init=True,
                )
            self._sync_cd_buffers(dev)
            self._loop_adapters_loaded = True
            return

        if not Path(target_ckpt).is_file():
            raise FileNotFoundError(f"Adapter checkpoint not found: {target_ckpt}")

        import safetensors.torch as st_torch

        staged_cfg = replace(self.loop_cfg, ckpt_path=target_ckpt, allow_zero_init=False)
        if ckpt_override is not None:
            meta = load_ckpt_metadata_json(target_ckpt)
            for key in ("num_passes", "core_start", "core_end", "coda_lora_layers", "lora_alpha"):
                if key in meta:
                    value = type(getattr(staged_cfg, key))(meta[key])
                    if key != "lora_alpha" and value != getattr(staged_cfg, key):
                        raise ValueError(f"Adapter reload cannot change {key}")
                    setattr(staged_cfg, key, value)

        max_slot = staged_cfg.effective_max_slot()
        allow_new = not self._loop_adapters_loaded
        tensors = st_torch.load_file(target_ckpt, device="cpu")
        T = staged_cfg.num_passes
        cs, ce = staged_cfg.core_start, staged_cfg.core_end

        staged_we: list[
            tuple[HCPreFoldedWorkspaceEntry, tuple[list[tuple[torch.Tensor, torch.Tensor]], bool]]
        ] = []
        staged_rg: list[tuple[torch.Tensor, torch.Tensor]] = []
        staged_mx: list[
            tuple[
                HCPreFoldedCrossPassMixer,
                tuple[list[tuple[torch.Tensor, torch.Tensor]], bool] | None,
            ]
        ] = []
        lora_commits: list[Callable[[], None]] = []
        n_rg_slots: int | None = None

        def stage_loras(
            layer: nn.Module, prefix: str, pass_indices: tuple[int, int] | None = None
        ) -> None:
            lora_commits.extend(
                _plan_qwen4_layer_loras(
                    layer,
                    tensors,
                    key_prefix=prefix,
                    lora_alpha=staged_cfg.lora_alpha,
                    pass_indices=pass_indices if staged_cfg.per_pass_conditioning else None,
                    fp32_eval=staged_cfg.fp32_lora_eval,
                    dtype=dtype,
                    device=dev,
                    config=self.config,
                    max_slot=max_slot,
                    allow_new_wrappers=allow_new,
                )
            )

        if staged_cfg.control_t1:
            for i in range(ce - cs):
                stage_loras(self.layers[cs + i], f"core_steps.{i}.layer", (0, 0))

        for p in range(1, T):
            p_idx = p - 1
            rem_idx = T - 1 - p
            if staged_cfg.mode == "gated_workspace":
                we = cast(HCPreFoldedWorkspaceEntry, self.workspace_entries[p - 1])
                staged_we.append(
                    (
                        we,
                        we.stage_from_ckpt(
                            tensors,
                            p_idx=p_idx,
                            rem_idx=rem_idx,
                            per_pass=staged_cfg.per_pass_conditioning,
                            max_slot=max_slot,
                            delta_rms_match=staged_cfg.delta_rms_match,
                        ),
                    )
                )
            elif staged_cfg.mode == "residual_refine":
                gate_buf = cast(ResidualGate, self.residual_gates[p - 1]).gate
                if n_rg_slots is None:
                    n_rg_slots = max(
                        (
                            int(k.split(".", 1)[1]) + 1
                            for k in tensors
                            if k.startswith("residual_gates.") and k.split(".", 1)[1].isdigit()
                        ),
                        default=0,
                    )
                if n_rg_slots == 0:
                    raise KeyError("Missing residual_gates in adapter checkpoint")
                rg_slot = _clamp_slot(p_idx, n_rg_slots, max_slot)
                rk = f"residual_gates.{rg_slot}"
                g_val = tensors[rk].float()
                if tuple(g_val.shape) != tuple(gate_buf.shape):
                    raise ValueError(
                        f"Residual gate shape mismatch for {rk}: "
                        f"expected {tuple(gate_buf.shape)}, got {tuple(g_val.shape)}"
                    )
                staged_rg.append((gate_buf, g_val))

            pass_mixers_p = cast(Sequence[HCPreFoldedCrossPassMixer], self.cross_pass_mixers[p - 1])
            pass_layers_p = cast(Sequence[nn.Module], self.loop_pass_layers[p - 1])
            for i in range(ce - cs):
                mx = pass_mixers_p[i]
                staged_mx.append(
                    (
                        mx,
                        mx.stage_from_ckpt(
                            tensors,
                            step_idx=i,
                            p_idx=p_idx,
                            rem_idx=rem_idx,
                            per_pass=staged_cfg.per_pass_conditioning,
                            max_slot=max_slot,
                            delta_rms_match=staged_cfg.delta_rms_match,
                        ),
                    )
                )
                stage_loras(pass_layers_p[i], f"core_steps.{i}.layer", (p_idx, rem_idx))

        n_coda = min(staged_cfg.coda_lora_layers, len(self.layers) - ce)
        for j in range(n_coda):
            stage_loras(self.layers[ce + j], f"coda.{j}")

        self._zero_all_adapters()
        for we, staged_w in staged_we:
            we.commit_staged(staged_w, dev=dev)
        for gate_buf, g_val in staged_rg:
            gate_buf.copy_(g_val.to(device=gate_buf.device, dtype=gate_buf.dtype))
        for mx, staged_m in staged_mx:
            mx.commit_staged(staged_m, dev=dev)
        for commit in lora_commits:
            commit()

        self.loop_cfg = staged_cfg
        self._sync_cd_buffers(dev)
        self._loop_adapters_loaded = True

    def _prepare_prelude_streams(
        self,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            if input_ids is None:
                raise ValueError("input_ids or inputs_embeds is required")
            hidden_states = self.embed_input_ids(input_ids)
        return torch.cat([hidden_states] * int(self.config.hc_count), dim=-1)

    def _run_prelude(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ple_toks: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
        deepstack_input_embeds: IntermediateTensors | None,
    ) -> torch.Tensor:
        cs = self.loop_cfg.core_start
        hc_count = int(self.config.hc_count)
        use_ple_prefetch = current_platform.is_cuda()
        block_output: torch.Tensor | None = None
        injection: torch.Tensor | None = None
        if use_ple_prefetch and cs > 0:
            self._start_layer_ple_prefetch(self.layers[0], ple_toks, query_start_loc, ngram_context)
        for lid in range(0, cs):
            if use_ple_prefetch and lid + 1 < cs:
                self._start_layer_ple_prefetch(
                    self.layers[lid + 1], ple_toks, query_start_loc, ngram_context
                )
            hidden_states, block_output, injection = self.layers[lid](
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=ple_toks,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )
            if deepstack_input_embeds is not None and lid < len(deepstack_input_embeds):
                ds_emb = deepstack_input_embeds[f"deepstack_input_embeds_{lid}"]
                ds_emb = (
                    ds_emb.unsqueeze(-2)
                    .expand(*ds_emb.shape[:-1], hc_count, int(self.config.hidden_size))
                    .flatten(-2)
                )
                hidden_states = cast(Any, self.layers[lid]).mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
                block_output = None
                injection = None
                hidden_states = hidden_states + ds_emb
        if block_output is not None:
            hidden_states = cast(Any, self.layers[cs - 1]).mlp_hyper_connection.combine(
                hidden_states, block_output, injection
            )
        return hidden_states

    def _run_core_pass0(self, positions: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        hidden_states = anchor
        block_output: Any = None
        injection: Any = None
        for lid in range(cs, ce):
            hidden_states, block_output, injection = self.layers[lid](
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=None,
                query_start_loc=None,
                ngram_context=None,
            )
        return cast(Any, self.layers[ce - 1]).mlp_hyper_connection.combine(
            hidden_states, block_output, injection
        )

    def _run_extra_pass(
        self,
        pass_idx: int,
        positions: torch.Tensor,
        anchor: torch.Tensor,
        m_prev: torch.Tensor,
        prev_m_before: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        mode = self.loop_cfg.mode
        if mode == "gated_workspace":
            x = self.workspace_entries[pass_idx - 1](anchor, m_prev)
        elif mode == "anchor_reset":
            x = anchor
        else:
            x = m_prev

        pass_layers = cast(Sequence[Any], self.loop_pass_layers[pass_idx - 1])
        pass_mixers = cast(
            Sequence[HCPreFoldedCrossPassMixer], self.cross_pass_mixers[pass_idx - 1]
        )
        bo: Any = None
        inj: Any = None
        for i in range(ce - cs):
            if pass_mixers[i].has_mixer_slot:
                if bo is not None:
                    x = pass_layers[i - 1].mlp_hyper_connection.combine(x, bo, inj)
                    bo = None
                    inj = None
                x = pass_mixers[i](x, m_prev)
            x, bo, inj = pass_layers[i](
                hidden_states=x,
                prev_block_output=bo,
                prev_injection=inj,
                positions=positions,
                input_ids=None,
                query_start_loc=None,
                ngram_context=None,
            )
        x = pass_layers[-1].mlp_hyper_connection.combine(x, bo, inj)

        if mode == "residual_refine":
            g = cast(ResidualGate, self.residual_gates[pass_idx - 1]).gate
            xf = m_prev.float()
            x = (xf + g * (x.float() - xf)).to(x.dtype)
        if prev_m_before is not None:
            x = riccati_damp_step(
                m_prev,
                x,
                m_prev - prev_m_before,
                rho_guard=self.loop_cfg.riccati_rho_guard,
            )
        return x

    def _loopcd_enabled(self, thinking_mask: torch.Tensor | None) -> bool:
        return self.loop_cfg.loop_cd_omega != 0.0 and (
            thinking_mask is not None or self.loop_cfg.loop_cd_thinking
        )

    def _apply_loopcd(
        self,
        m_prev: torch.Tensor,
        m_ref: torch.Tensor,
        thinking_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return outlier_guarded_loopcd_hidden(
            m_prev,
            m_ref,
            omega=self.cd_omega_buf,
            rms_match_enabled=self.loop_cfg.loop_cd_rms_match,
            outlier_rms_thresh=self.loop_cfg.loop_cd_outlier_thresh,
            thinking_mask=thinking_mask,
        )

    def _run_coda(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        ce = self.loop_cfg.core_end
        block_output: Any = None
        injection: Any = None
        for lid in range(ce, len(self.layers)):
            hidden_states, block_output, injection = self.layers[lid](
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=None,
                query_start_loc=None,
                ngram_context=None,
            )
        multi_hidden, sample_hidden_states, _ = cast(
            Any, self.hyper_connection_mixer
        ).combine_and_mix(hidden_states, block_output, injection)
        if self._mtp_hidden_buffer is not None:
            self._mtp_hidden_buffer[: multi_hidden.shape[0]].copy_(multi_hidden)
        return sample_hidden_states

    def _run_step(
        self,
        step: LoopExecution,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        thinking_mask: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
        deepstack_input_embeds: IntermediateTensors | None,
    ) -> torch.Tensor:
        spans = step.ordered_spans or step.spans
        prepared: PreparedBatch | None = step.prepared_batch
        if prepared is not None and not prepared.keep_model_state:
            prepared = None

        if step.op is LoopOp.PRELUDE:
            if prepared is not None:
                prepared.unpack_state()
            streams = self._prepare_prelude_streams(input_ids, inputs_embeds)
            anchor = self._run_prelude(
                positions,
                streams,
                input_ids,
                query_start_loc,
                ngram_context,
                deepstack_input_embeds,
            )
            batch_state = _Qwen4BatchState(anchor, None, None, None, spans, step.states_by_request)
            if prepared is not None:
                prepared.packed_state = batch_state
            else:
                batch_state.unpack()
            return anchor

        pending = prepared.packed_state if prepared is not None else None
        if isinstance(pending, _Qwen4BatchState):
            assert prepared is not None
            prepared.packed_state = None
        else:
            pending = None

        if step.op is LoopOp.CORE:
            depth = spans[0].depth
            if depth == 0:
                anchors: list[torch.Tensor] | None = None
                if pending is not None:
                    anchor = pending.anchor
                else:
                    anchors = _pop_span_states(step, spans, torch.Tensor)
                    anchor = _cat_span_tensors(anchors)
                m0 = self._run_core_pass0(positions, anchor)
                if prepared is not None:
                    prepared.packed_state = _Qwen4BatchState(
                        anchor, m0, m0, m0, spans, step.states_by_request
                    )
                else:
                    assert anchors is not None
                    for span, anchor_part, part in zip(
                        spans, anchors, _slice_span_tensors(m0, spans), strict=True
                    ):
                        next_state: LoopedCodaState = (
                            LoopedCodaState(m0=part, m_prev=part, m_penult=part)
                            if span.last_core
                            else LoopedCoreState(
                                anchor=anchor_part, m0=part, m_prev=part, m_penult=part
                            )
                        )
                        step.states_by_request[span.request_id][span.token_start] = next_state
                return m0

            use_riccati = self.loop_cfg.riccati_rho_guard > 0.0 and depth >= 3
            states: list[LoopedCoreState] | None = None
            if pending is not None:
                assert (
                    pending.m0 is not None
                    and pending.m_prev is not None
                    and pending.m_penult is not None
                )
                anchor = pending.anchor
                m0 = pending.m0
                m_prev_in = pending.m_prev
                prev_m_before = pending.m_penult if use_riccati else None
            else:
                states = _pop_span_states(step, spans, LoopedCoreState)
                anchor = _cat_span_tensors([st.anchor for st in states])
                m_prev_in = _cat_span_tensors([st.m_prev for st in states])
                prev_m_before = (
                    _cat_span_tensors([st.m_penult for st in states]) if use_riccati else None
                )
                m0 = (
                    _cat_span_tensors([st.m0 for st in states])
                    if prepared is not None
                    else m_prev_in
                )
            m_prev_out = self._run_extra_pass(
                depth,
                positions,
                anchor,
                m_prev_in,
                prev_m_before=prev_m_before,
            )
            if prepared is not None:
                prepared.packed_state = _Qwen4BatchState(
                    anchor, m0, m_prev_out, m_prev_in, spans, step.states_by_request
                )
            else:
                assert states is not None
                for span, st, new_p in zip(
                    spans, states, _slice_span_tensors(m_prev_out, spans), strict=True
                ):
                    next_state = (
                        LoopedCodaState(m0=st.m0, m_prev=new_p, m_penult=st.m_prev)
                        if span.last_core
                        else LoopedCoreState(
                            anchor=st.anchor, m0=st.m0, m_prev=new_p, m_penult=st.m_prev
                        )
                    )
                    step.states_by_request[span.request_id][span.token_start] = next_state
            return m_prev_out

        if step.op is LoopOp.CODA:
            cd_enabled = self._loopcd_enabled(thinking_mask)
            if pending is not None:
                assert (
                    pending.m0 is not None
                    and pending.m_prev is not None
                    and pending.m_penult is not None
                )
                m_prev = pending.m_prev
                m_ref = (
                    (pending.m0 if self.loop_cfg.loop_cd_ref == "first" else pending.m_penult)
                    if cd_enabled
                    else None
                )
            else:
                coda_states = _pop_span_states(step, spans, LoopedCodaState)
                m_prev = _cat_span_tensors([st.m_prev for st in coda_states])
                m_ref = (
                    _cat_span_tensors(
                        [
                            st.m0 if self.loop_cfg.loop_cd_ref == "first" else st.m_penult
                            for st in coda_states
                        ]
                    )
                    if cd_enabled
                    else None
                )
            hidden_states = (
                self._apply_loopcd(m_prev, m_ref, thinking_mask=thinking_mask)
                if m_ref is not None
                else m_prev
            )
            return self._run_coda(positions, hidden_states)

        raise ValueError(f"Unsupported loop op: {step.op!r}")

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
        thinking_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        step = loop_execution.get()
        if step is not None:
            return self._run_step(
                step,
                input_ids,
                positions,
                inputs_embeds,
                thinking_mask,
                query_start_loc,
                ngram_context,
                deepstack_input_embeds,
            )

        T = self.loop_cfg.num_passes
        if T <= 1:
            return super().forward(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                deepstack_input_embeds=deepstack_input_embeds,
            )

        streams = self._prepare_prelude_streams(input_ids, inputs_embeds)
        anchor = self._run_prelude(
            positions,
            streams,
            input_ids,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds,
        )
        m0 = self._run_core_pass0(positions, anchor)
        m_prev = m0
        m_penult = m0
        for p in range(1, T):
            prev_m_before = m_penult if (self.loop_cfg.riccati_rho_guard > 0.0 and p >= 3) else None
            m_penult = m_prev
            m_prev = self._run_extra_pass(p, positions, anchor, m_prev, prev_m_before=prev_m_before)

        if self._loopcd_enabled(thinking_mask):
            m_ref = m0 if self.loop_cfg.loop_cd_ref == "first" else m_penult
            hidden_states = self._apply_loopcd(m_prev, m_ref, thinking_mask=thinking_mask)
        else:
            hidden_states = m_prev
        return self._run_coda(positions, hidden_states)


class LoopedQwen4ExpForCausalLM(Qwen4ExpForCausalLMBase):
    """Text CausalLM wrapper exposing RLT Prelude/Core/Coda loop steps for Qwen4Exp."""

    rlt_loop_ops = True
    model: LoopedQwen4ExpModel
    # Source: reference Looped Qwen4 text loader accepts full multimodal checkpoints.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.": "model.",
            "visual.": None,
            "model.visual.": None,
        },
        orig_to_new_substr={"mtp.": None},
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config: Any = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.quant_config = vllm_config.quant_config
        self.config = config
        self.scheduler_config = vllm_config.scheduler_config
        self.model = LoopedQwen4ExpModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors
        self.set_moe_parameters(self.model.layers)
        _vq4_impl.enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype)
        if self.model_config.dtype == torch.bfloat16 and not current_platform.is_rocm():
            _vq4_impl.request_hc_down_silu_warmup(
                vllm_config.compilation_config.cudagraph_capture_sizes or (),
                config.hc_lowrank,
                config.hc_count,
                config.hidden_size * config.hc_count,
            )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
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

    @property
    def loop_cfg(self) -> LoopedQwenConfig:
        return self.model.loop_cfg


class LoopedQwen4ExpForConditionalGeneration(Qwen4ExpForConditionalGenerationBase):
    """Multimodal VLM wrapper delegating text backbone to LoopedQwen4ExpForCausalLM."""

    rlt_loop_ops = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        orig_causal = _vq4_impl.Qwen4ExpForCausalLM
        _vq4_impl.Qwen4ExpForCausalLM = LoopedQwen4ExpForCausalLM
        try:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        finally:
            _vq4_impl.Qwen4ExpForCausalLM = orig_causal

        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

    @property
    def loop_cfg(self) -> LoopedQwenConfig:
        lm = cast(LoopedQwen4ExpForCausalLM, self.language_model)
        return lm.model.loop_cfg

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | IntermediateTensors:
        step = loop_execution.get()
        if step is not None and step.op in (LoopOp.CORE, LoopOp.CODA):
            return self.language_model(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
            )
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
