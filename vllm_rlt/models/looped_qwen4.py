"""Looped Qwen4-35B-A3B / Qwen3.8-Flash-Next model adapter for vllm-rlt."""

from __future__ import annotations

import gc
import importlib
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    WeightsMapper,
    maybe_prefix,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.models.looped_qwen_layers import (
    HCPreFoldedCrossPassMixer,
    HCPreFoldedWorkspaceEntry,
    LoopedCoreState,
    LoopedQwenConfig,
    SlicedLoRALinear,
    _clamp_slot,
    fold_lora_pair,
    load_ckpt_metadata_json,
    outlier_guarded_loopcd_hidden,
    resolve_adapter_checkpoint,
    resolve_looped_qwen_config,
    riccati_damp_step,
    zero_loop_modules,
)
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

# Source: Qwen4-35B-A3B 40-layer geometry from jasontitus/loopedqwen.
_QWEN4_35B_LAYERS = 40
_QWEN4_35B_GEOMETRY = (12, 28, 8)
# Source: Qwen3.8-Flash-Next 48-layer geometry from jasontitus/loopedqwen.
_QWEN4_48L_LAYERS = 48
_QWEN4_48L_GEOMETRY = (16, 32, 8)
# Source: Qwen4Exp GQA output gate multiplier when attention output gate is enabled.
_ATTN_OUTPUT_GATE_MULT = 2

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


def _resolve_vq4_impl_module() -> Any:
    """Resolve active upstream ``vllm.models.qwen4_exp`` backend module (nvidia or amd)."""
    if current_platform.is_xpu() or current_platform.is_tpu():
        raise NotImplementedError("Qwen4Exp currently supports CUDA and ROCm platforms")
    if current_platform.is_rocm():
        return importlib.import_module("vllm.models.qwen4_exp.amd.model")
    return importlib.import_module("vllm.models.qwen4_exp.nvidia.model")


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
    _vq4_impl = _resolve_vq4_impl_module()
    Qwen4ExpDecoderLayer = _vq4_impl.Qwen4ExpDecoderLayer
    Qwen4ExpModel = _vq4_impl.Qwen4ExpModel
    Qwen4ExpForCausalLMBase = _vq4_impl.Qwen4ExpForCausalLM
    Qwen4ExpForConditionalGenerationBase = _vq4_impl.Qwen4ExpForConditionalGeneration


def _default_qwen4_geometry_for_layers(num_layers: int) -> tuple[int, int, int]:
    """Return ``(core_start, core_end, coda_lora_layers)`` for Qwen4 architectures."""
    n = int(num_layers)
    if n == _QWEN4_35B_LAYERS:
        return _QWEN4_35B_GEOMETRY
    if n == _QWEN4_48L_LAYERS:
        return _QWEN4_48L_GEOMETRY
    if n < 12:
        cs = max(1, n // 4)
        ce = min(n - 1, max(cs + 1, (3 * n) // 4))
        coda_l = max(1, n - ce)
        return (cs, ce, coda_l)
    blocks = max(3, n // 4)
    pre_blocks = max(1, (blocks - max(1, round(blocks * 0.4))) // 2)
    core_blocks = max(1, blocks - 2 * pre_blocks)
    cs = pre_blocks * 4
    ce = min(n - 4, (pre_blocks + core_blocks) * 4)
    coda_l = max(4, ((n - ce) * 2 // 3 // 4) * 4 or min(8, n - ce))
    return (cs, ce, coda_l)


def _resolve_qwen4_loop_config(vllm_config: VllmConfig) -> LoopedQwenConfig:
    hf_text = getattr(vllm_config.model_config, "hf_text_config", None)
    num_layers = int(getattr(hf_text, "num_hidden_layers", _QWEN4_35B_LAYERS) or _QWEN4_35B_LAYERS)
    cs, ce, coda_l = _default_qwen4_geometry_for_layers(num_layers)
    return resolve_looped_qwen_config(
        vllm_config,
        default_core_start=cs,
        default_core_end=ce,
        default_coda_lora_layers=coda_l,
    )


def _share_attr_list(dst: Any, src: Any, attrs: Sequence[str]) -> None:
    for attr in attrs:
        if hasattr(src, attr):
            setattr(dst, attr, getattr(src, attr))


def _share_qwen4_layer_base_modules(dst_layer: nn.Module, src_layer: nn.Module) -> None:
    """Share all frozen weight-bearing submodules from ``src_layer`` into ``dst_layer``.

    Keeps stateful per-pass owners distinct (``linear_attn``, ``self_attn``,
    ``self_attn.indexer``, and ``mlp.experts`` MoE runner shell) while sharing
    routed expert weights, hyper-connections, and attention projections by reference.
    """
    _share_attr_list(dst_layer, src_layer, ("attn_hyper_connection", "mlp_hyper_connection"))

    src_mlp = getattr(src_layer, "mlp", None)
    dst_mlp = getattr(dst_layer, "mlp", None)
    if src_mlp is not None and dst_mlp is not None:
        if hasattr(src_mlp, "gate"):
            dst_mlp.gate = src_mlp.gate
        if hasattr(src_mlp, "experts"):
            src_exp = src_mlp.experts
            dst_exp = getattr(dst_mlp, "experts", None)
            if (
                dst_exp is not None
                and hasattr(src_exp, "routed_experts")
                and hasattr(dst_exp, "routed_experts")
            ):
                dst_exp.routed_experts = src_exp.routed_experts
                if hasattr(dst_exp, "gate") and hasattr(dst_mlp, "gate"):
                    dst_exp.gate = dst_mlp.gate
            else:
                dst_mlp.experts = src_exp
        if hasattr(src_mlp, "shared_expert_gate"):
            dst_mlp.shared_expert_gate = src_mlp.shared_expert_gate
        src_se = getattr(src_mlp, "shared_expert", None)
        dst_se = getattr(dst_mlp, "shared_expert", None)
        if src_se is not None and dst_se is not None:
            _share_attr_list(
                dst_se,
                src_se,
                ("gate_up_proj", "gate_proj", "up_proj", "down_proj", "expert_gate", "act_fn"),
            )

    if getattr(src_layer, "layer_type", "") == "linear_attention" or hasattr(
        src_layer, "linear_attn"
    ):
        _share_attr_list(
            dst_layer.linear_attn,
            src_layer.linear_attn,
            (
                "in_proj_qkvz",
                "in_proj_ba",
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_b",
                "in_proj_a",
                "out_proj",
                "conv1d",
                "A_log",
                "dt_bias",
                "norm",
            ),
        )
    elif hasattr(src_layer, "self_attn") and hasattr(dst_layer, "self_attn"):
        dst_sa = dst_layer.self_attn
        src_sa = src_layer.self_attn
        _share_attr_list(
            dst_sa,
            src_sa,
            ("qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm", "rotary_emb"),
        )
        src_idx = getattr(src_sa, "indexer", None)
        dst_idx = getattr(dst_sa, "indexer", None)
        if src_idx is not None and dst_idx is not None:
            _share_attr_list(
                dst_idx, src_idx, ("index_qk_proj", "q_layernorm", "k_layernorm", "rotary_emb")
            )


@torch.no_grad()
def _propagate_loop_pass_kv_scales(
    base_layers: nn.ModuleList,
    loop_pass_layers: nn.ModuleList,
    core_start: int,
    core_end: int,
) -> None:
    """Copy calibrated KV/Q scale scalars from pass-0 attention owners into extra passes."""
    for pass_mod in loop_pass_layers:
        pass_layers = cast(Sequence[nn.Module], pass_mod)
        for i in range(core_end - core_start):
            src_layer = base_layers[core_start + i]
            dst_layer = pass_layers[i]
            if not (hasattr(src_layer, "self_attn") and hasattr(dst_layer, "self_attn")):
                continue
            for owner_getter in (
                lambda sa: getattr(sa, "attn", None),
                lambda sa: sa,
            ):
                src_owner = owner_getter(src_layer.self_attn)
                dst_owner = owner_getter(dst_layer.self_attn)
                if src_owner is None or dst_owner is None:
                    continue
                for attr in _KV_SCALE_ATTRS:
                    src_val = getattr(src_owner, attr, None)
                    dst_val = getattr(dst_owner, attr, None)
                    if src_val is None:
                        continue
                    if isinstance(src_val, torch.Tensor) and isinstance(dst_val, torch.Tensor):
                        dst_val.copy_(src_val)
                    elif isinstance(src_val, (int, float)) and isinstance(dst_val, (int, float)):
                        setattr(dst_owner, attr, src_val)


def _plan_qwen4_layer_loras(
    layer: nn.Module,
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
    allow_new_wrappers: bool = True,
) -> list[Callable[[], None]]:
    """Validate and stage pre-folded ``SlicedLoRALinear`` updates for one Qwen4 layer."""
    commits: list[Callable[[], None]] = []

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
                m.update_slices_(s, allow_partial=True)

            commits.append(_update)
            return
        if not allow_new_wrappers:
            raise RuntimeError(
                "Cannot attach new SlicedLoRALinear topology during adapter hot-reload."
            )
        SlicedLoRALinear.validate_base_slices(mod, slices)

        def _wrap(
            o: Any = owner,
            a: str = attr,
            m: nn.Module = mod,
            s: list[tuple[int, int, torch.Tensor, torch.Tensor]] = slices,
        ) -> None:
            setattr(o, a, SlicedLoRALinear(m, s, fp32_eval=fp32_eval))

        commits.append(_wrap)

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
        # Source: Qwen3NextAttention treats an absent/None output-gate option as enabled.
        output_gate = getattr(config, "attn_output_gate", True)
        q_mult = _ATTN_OUTPUT_GATE_MULT if output_gate is None or output_gate else 1
        q_dim = int(config.num_attention_heads) * int(config.head_dim) * q_mult
        kv_dim = int(config.num_key_value_heads) * int(config.head_dim)
        targets.extend(
            [
                (
                    layer.self_attn,
                    "qkv_proj",
                    [
                        ("self_attn.q_proj", 0, q_dim),
                        ("self_attn.k_proj", q_dim, q_dim + kv_dim),
                        ("self_attn.v_proj", q_dim + kv_dim, q_dim + 2 * kv_dim),
                    ],
                ),
                (layer.self_attn, "o_proj", [("self_attn.o_proj", 0, hidden)]),
            ]
        )
    mlp = cast(Any, layer.mlp)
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


def _pop_span_states(step: LoopExecution, spans: Sequence[Any]) -> list[LoopedCoreState]:
    popped: list[LoopedCoreState] = []
    for span in spans:
        state = step.states_by_request[span.request_id].pop(span.token_start)
        assert isinstance(state, LoopedCoreState)
        popped.append(state)
    return popped


class LoopedQwen4ExpModel(Qwen4ExpModel):
    """Recurrent Qwen4Exp backbone supporting eager full passes and RLT step execution."""

    loop_cfg: LoopedQwenConfig
    cd_omega_buf: torch.Tensor
    cd_thinking_buf: torch.Tensor
    loop_pass_layers: nn.ModuleList
    workspace_entries: nn.ModuleList
    cross_pass_mixers: nn.ModuleList
    residual_gates: nn.ModuleList

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError("LoopedQwen4ExpModel currently requires tensor_parallel_size == 1")
        if get_pp_group().world_size != 1:
            raise ValueError("LoopedQwen4ExpModel currently requires pipeline_parallel_size == 1")
        cfg = _resolve_qwen4_loop_config(vllm_config)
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
        hc_count = int(getattr(self.config, "hc_count", 4))
        hc_hidden = hidden * hc_count
        eps = float(getattr(self.config, "rms_norm_eps", 1e-6))

        self.loop_pass_layers = nn.ModuleList()
        self.workspace_entries = nn.ModuleList()
        self.cross_pass_mixers = nn.ModuleList()
        self.residual_gates = nn.ModuleList()
        self.register_buffer("cd_omega_buf", torch.zeros(1, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "cd_thinking_buf",
            torch.tensor([1.0 if self.loop_cfg.loop_cd_thinking else 0.0], dtype=torch.float32),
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
                    gc.collect()
                self.loop_pass_layers.append(pass_layers)
                if self.loop_cfg.mode == "gated_workspace":
                    self.workspace_entries.append(
                        HCPreFoldedWorkspaceEntry(
                            hidden, hc_count, self.loop_cfg.entry_rank, eps=eps
                        )
                    )
                elif self.loop_cfg.mode == "residual_refine":
                    gate_mod = nn.Module()
                    gate_mod.register_buffer("gate", torch.zeros(hc_hidden, dtype=torch.float32))
                    self.residual_gates.append(gate_mod)
                self.cross_pass_mixers.append(pass_mixers)

            comp_cfg = getattr(vllm_config, "compilation_config", None)
            moe_list = getattr(comp_cfg, "static_all_moe_layers", None)
            if isinstance(moe_list, list) and moe_list:
                self._reorder_static_moe_layers(moe_list, ce)

        self._loop_adapters_loaded = False
        self._loras_topology_frozen = False

    def _reorder_static_moe_layers(self, moe_list: list[str], ce: int) -> None:
        ordered_moe: list[str] = []
        seen_moe: set[str] = set()

        def _collect(lyr: nn.Module) -> None:
            exp = getattr(getattr(lyr, "mlp", None), "experts", None)
            ln = getattr(exp, "layer_name", None)
            if isinstance(ln, str) and ln in moe_list and ln not in seen_moe:
                ordered_moe.append(ln)
                seen_moe.add(ln)

        for lid in range(0, ce):
            _collect(self.layers[lid])
        for pass_layers_mod in self.loop_pass_layers:
            for lyr in cast(Sequence[nn.Module], pass_layers_mod):
                _collect(lyr)
        for lid in range(ce, len(self.layers)):
            _collect(self.layers[lid])
        for ln in moe_list:
            if ln not in seen_moe:
                ordered_moe.append(ln)
        moe_list[:] = ordered_moe

    def _sync_cd_buffers(self, dev: torch.device) -> None:
        self.cd_omega_buf.data.fill_(float(self.loop_cfg.loop_cd_omega))
        self.cd_thinking_buf.data.fill_(1.0 if self.loop_cfg.loop_cd_thinking else 0.0)
        self.cd_omega_buf.data = self.cd_omega_buf.data.to(device=dev)
        self.cd_thinking_buf.data = self.cd_thinking_buf.data.to(device=dev)

    @torch.no_grad()
    def _zero_all_adapters(self) -> None:
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        n_coda = min(self.loop_cfg.coda_lora_layers, len(self.layers) - ce)
        base_lora_start = cs if self.loop_cfg.control_t1 else ce
        zero_loop_modules(
            list(self.workspace_entries),
            [list(cast(Sequence[nn.Module], pm)) for pm in self.cross_pass_mixers],
            [list(cast(Sequence[nn.Module], pl)) for pl in self.loop_pass_layers],
            list(self.layers[base_lora_start : ce + n_coda]),
            residual_gates=list(self.residual_gates),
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
        embed_weight = getattr(self.embed_tokens, "weight", None)
        if not isinstance(embed_weight, torch.Tensor):
            raise RuntimeError("embed_tokens must own a weight tensor on rank 0")
        dev = embed_weight.device
        dtype = embed_weight.dtype

        if not target_ckpt:
            self._zero_all_adapters()
            if ckpt_override is not None:
                self.loop_cfg = replace(
                    self._init_loop_cfg,
                    ckpt_path=None,
                    t_max=None,
                    loop_cd_omega=0.0,
                    control_t1=self.loop_cfg.control_t1,
                    num_passes=1 if self.loop_cfg.control_t1 else self._init_loop_cfg.num_passes,
                )
            self._sync_cd_buffers(dev)
            self._loras_topology_frozen = True
            self._loop_adapters_loaded = True
            return

        if not Path(target_ckpt).is_file():
            raise FileNotFoundError(f"Adapter checkpoint not found: {target_ckpt}")

        import safetensors.torch as st_torch

        staged_cfg = replace(self.loop_cfg, ckpt_path=target_ckpt)
        if ckpt_override is not None:
            meta = load_ckpt_metadata_json(target_ckpt)
            for key in ("num_passes", "core_start", "core_end", "coda_lora_layers", "lora_alpha"):
                if key in meta:
                    value = type(getattr(staged_cfg, key))(meta[key])
                    if key != "lora_alpha" and value != getattr(staged_cfg, key):
                        raise ValueError(f"Adapter reload cannot change {key}")
                    setattr(staged_cfg, key, value)

        max_slot = staged_cfg.effective_max_slot()
        allow_new = not self._loras_topology_frozen
        tensors = st_torch.load_file(target_ckpt, device="cpu")
        T = staged_cfg.num_passes
        cs, ce = staged_cfg.core_start, staged_cfg.core_end

        staged_we: list[tuple[HCPreFoldedWorkspaceEntry, dict[str, torch.Tensor]]] = []
        staged_rg: list[tuple[nn.Module, torch.Tensor]] = []
        staged_mx: list[tuple[HCPreFoldedCrossPassMixer, dict[str, torch.Tensor]]] = []
        lora_commits: list[Callable[[], None]] = []

        rg_indices = sorted(
            int(k.split(".", 1)[1])
            for k in tensors
            if k.startswith("residual_gates.") and k.split(".", 1)[1].isdigit()
        )
        n_rg_slots = (max(rg_indices) + 1) if rg_indices else 0

        def stage_loras(
            layer: nn.Module, prefix: str, p_idx: int | None = None, rem_idx: int | None = None
        ) -> None:
            lora_commits.extend(
                _plan_qwen4_layer_loras(
                    layer,
                    tensors,
                    key_prefix=prefix,
                    lora_alpha=staged_cfg.lora_alpha,
                    p_idx=p_idx,
                    rem_idx=rem_idx,
                    per_pass=staged_cfg.per_pass_conditioning and p_idx is not None,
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
                stage_loras(self.layers[cs + i], f"core_steps.{i}.layer", 0, 0)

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
                gm = self.residual_gates[p - 1]
                gate_buf = getattr(gm, "gate", None)
                if not isinstance(gate_buf, torch.Tensor):
                    raise RuntimeError("Residual gate module must own a gate tensor")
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
                staged_rg.append((gm, g_val))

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
                stage_loras(pass_layers_p[i], f"core_steps.{i}.layer", p_idx, rem_idx)

        n_coda = min(staged_cfg.coda_lora_layers, len(self.layers) - ce)
        for j in range(n_coda):
            stage_loras(self.layers[ce + j], f"coda.{j}")

        self._zero_all_adapters()
        for we, staged in staged_we:
            we.commit_staged(staged, dev=dev)
        for gm, g_val in staged_rg:
            gate_buf = getattr(gm, "gate", None)
            if isinstance(gate_buf, torch.Tensor):
                gate_buf.copy_(g_val.to(device=gate_buf.device, dtype=gate_buf.dtype))
        for mx, staged in staged_mx:
            mx.commit_staged(staged, dev=dev)
        for commit in lora_commits:
            commit()

        self.loop_cfg = staged_cfg
        self._sync_cd_buffers(dev)
        self._loras_topology_frozen = True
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
        hc_count = int(getattr(self.config, "hc_count", 4))
        if hidden_states.shape[-1] == int(self.config.hidden_size):
            hidden_states = torch.cat([hidden_states] * hc_count, dim=-1)
        return hidden_states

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
        hc_count = int(getattr(self.config, "hc_count", 4))
        block_output: torch.Tensor | None = None
        injection: torch.Tensor | None = None
        if cs > 0 and getattr(self.layers[0], "ple", None) is not None:
            self._start_layer_ple_prefetch(self.layers[0], ple_toks, query_start_loc, ngram_context)
        for lid in range(0, cs):
            if lid + 1 < cs and getattr(self.layers[lid + 1], "ple", None) is not None:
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
        if block_output is not None and cs > 0:
            hidden_states = cast(Any, self.layers[cs - 1]).mlp_hyper_connection.combine(
                hidden_states, block_output, injection
            )
        return hidden_states

    def _run_core_pass0(self, positions: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end

        hidden_states = anchor
        block_output: torch.Tensor | None = None
        injection: torch.Tensor | None = None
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
        if block_output is not None and ce > cs:
            hidden_states = cast(Any, self.layers[ce - 1]).mlp_hyper_connection.combine(
                hidden_states, block_output, injection
            )
        return hidden_states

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
        bo: torch.Tensor | None = None
        inj: torch.Tensor | None = None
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
        if bo is not None and ce > cs:
            x = pass_layers[-1].mlp_hyper_connection.combine(x, bo, inj)

        max_slot = self.loop_cfg.effective_max_slot()
        if mode == "residual_refine" and self.residual_gates:
            rg_idx = _clamp_slot(pass_idx - 1, len(self.residual_gates), max_slot)
            g = self.residual_gates[rg_idx].gate
            xf = m_prev.float()
            x = (xf + g * (x.float() - xf)).to(x.dtype)
        if self.loop_cfg.riccati_rho_guard > 0.0 and pass_idx >= 3 and prev_m_before is not None:
            x = riccati_damp_step(
                m_prev,
                x,
                m_prev - prev_m_before,
                pass_idx=pass_idx,
                rho_guard=self.loop_cfg.riccati_rho_guard,
            )
        return x

    def _apply_loopcd(
        self,
        m_prev: torch.Tensor,
        m0: torch.Tensor,
        m_penult: torch.Tensor,
        thinking_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        m_ref = m0 if self.loop_cfg.loop_cd_ref == "first" else m_penult
        omega_eff = (
            self.cd_omega_buf
            if thinking_mask is not None
            else (self.cd_omega_buf * self.cd_thinking_buf)
        )
        out, _ = outlier_guarded_loopcd_hidden(
            m_prev,
            m_ref,
            omega=omega_eff,
            rms_match_enabled=self.loop_cfg.loop_cd_rms_match,
            outlier_rms_thresh=self.loop_cfg.loop_cd_outlier_thresh,
            thinking=thinking_mask if thinking_mask is not None else True,
        )
        return out

    def _run_coda(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        ce = self.loop_cfg.core_end
        block_output: torch.Tensor | None = None
        injection: torch.Tensor | None = None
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
        final_mixer = self.hyper_connection_mixer
        if final_mixer is None:
            raise RuntimeError("hyper_connection_mixer must not be None on Qwen4ExpModel")
        if block_output is None or injection is None:
            raise RuntimeError("Coda layers did not produce pending HC outputs")
        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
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
        if step.op is LoopOp.PRELUDE:
            streams = self._prepare_prelude_streams(input_ids, inputs_embeds)
            anchor = self._run_prelude(
                positions,
                streams,
                input_ids,
                query_start_loc,
                ngram_context,
                deepstack_input_embeds,
            )
            for span, part in zip(spans, _slice_span_tensors(anchor, spans), strict=True):
                step.states_by_request.setdefault(span.request_id, {})[span.token_start] = (
                    LoopedCoreState(anchor=part)
                )
            return anchor

        if step.op is LoopOp.CORE:
            if not spans:
                raise ValueError("CORE step requires at least one LoopSpan")
            depth = spans[0].depth
            if any(span.depth != depth for span in spans):
                raise ValueError("Mixed-depth CORE spans are not supported in fixed-depth mode")

            states = _pop_span_states(step, spans)
            anchors: list[torch.Tensor] = []
            if depth == 0:
                for st in states:
                    assert st.anchor is not None
                    anchors.append(st.anchor)
                m0 = self._run_core_pass0(positions, _cat_span_tensors(anchors))
                for span, st, part in zip(
                    spans, states, _slice_span_tensors(m0, spans), strict=True
                ):
                    step.states_by_request[span.request_id][span.token_start] = LoopedCoreState(
                        anchor=None if span.last_core else st.anchor,
                        m0=part,
                        m_prev=part,
                        m_penult=part,
                    )
                return m0

            m_prev_parts: list[torch.Tensor] = []
            prev_before_parts: list[torch.Tensor] = []
            for st in states:
                if st.anchor is None or st.m_prev is None or st.m0 is None or st.m_penult is None:
                    raise RuntimeError("Missing pass-0 core tensors prior to depth > 0")
                anchors.append(st.anchor)
                m_prev_parts.append(st.m_prev)
                if depth >= 3:
                    prev_before_parts.append(st.m_penult)
            m_prev_out = self._run_extra_pass(
                depth,
                positions,
                _cat_span_tensors(anchors),
                _cat_span_tensors(m_prev_parts),
                prev_m_before=_cat_span_tensors(prev_before_parts) if depth >= 3 else None,
            )
            for span, st, new_p in zip(
                spans, states, _slice_span_tensors(m_prev_out, spans), strict=True
            ):
                step.states_by_request[span.request_id][span.token_start] = LoopedCoreState(
                    anchor=None if span.last_core else st.anchor,
                    m0=st.m0,
                    m_prev=new_p,
                    m_penult=st.m_prev,
                )
            return m_prev_out

        if step.op is LoopOp.CODA:
            states = _pop_span_states(step, spans)
            coda_prev: list[torch.Tensor] = []
            coda_m0: list[torch.Tensor] = []
            coda_penult: list[torch.Tensor] = []
            for st in states:
                if st.m_prev is None or st.m0 is None or st.m_penult is None:
                    raise RuntimeError("Missing core tensors prior to CODA")
                coda_prev.append(st.m_prev)
                coda_m0.append(st.m0)
                coda_penult.append(st.m_penult)
            m_prev = _cat_span_tensors(coda_prev)
            m0 = (
                m_prev
                if all(a is b for a, b in zip(coda_m0, coda_prev, strict=True))
                else _cat_span_tensors(coda_m0)
            )
            if all(a is b for a, b in zip(coda_penult, coda_prev, strict=True)):
                m_penult = m_prev
            elif all(a is b for a, b in zip(coda_penult, coda_m0, strict=True)):
                m_penult = m0
            else:
                m_penult = _cat_span_tensors(coda_penult)
            hidden_states = self._apply_loopcd(m_prev, m0, m_penult, thinking_mask=thinking_mask)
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
            prev_m_before = m_penult
            m_penult = m_prev
            m_prev = self._run_extra_pass(p, positions, anchor, m_prev, prev_m_before=prev_m_before)

        hidden_states = self._apply_loopcd(m_prev, m0, m_penult, thinking_mask=thinking_mask)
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
        self.lm_head: ParallelLMHead | PPMissingLayer
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors
        self.set_moe_parameters(self.model.layers)
        vq4 = _resolve_vq4_impl_module()
        vq4.enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype)
        if self.model_config.dtype == torch.bfloat16 and not current_platform.is_rocm():
            vq4.request_hc_down_silu_warmup(
                vllm_config.compilation_config.cudagraph_capture_sizes or (),
                config.hc_lowrank,
                config.hc_count,
                config.hidden_size * config.hc_count,
            )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        _propagate_loop_pass_kv_scales(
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
        vq4 = _resolve_vq4_impl_module()
        orig_causal = vq4.Qwen4ExpForCausalLM
        vq4.Qwen4ExpForCausalLM = LoopedQwen4ExpForCausalLM
        try:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        finally:
            vq4.Qwen4ExpForCausalLM = orig_causal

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
