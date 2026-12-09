"""Reusable adapter layers, config resolution, and LoopCD guards for looped Qwen models."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

# Source: jasontitus/loopedqwen LoopedRuntimeConfig defaults.
DEFAULT_NUM_PASSES = 3
# Source: jasontitus/loopedqwen Qwen3.8-27B 64-layer prelude/core boundary (layers 0..23).
DEFAULT_CORE_START = 24
# Source: jasontitus/loopedqwen Qwen3.8-27B 64-layer core/coda boundary (layers 24..39).
DEFAULT_CORE_END = 40
# Source: jasontitus/loopedqwen LoopedRuntimeConfig default coda LoRA layer count.
DEFAULT_CODA_LORA_LAYERS = 12
# Source: jasontitus/loopedqwen LoopedRuntimeConfig default low-rank mixer dim.
DEFAULT_MIXER_RANK = 128
# Source: jasontitus/loopedqwen LoopedRuntimeConfig default low-rank workspace entry dim.
DEFAULT_ENTRY_RANK = 128
# Source: jasontitus/loopedqwen LoopedRuntimeConfig default LoRA alpha.
DEFAULT_LORA_ALPHA = 32.0
# Source: jasontitus/loopedqwen LoopCD-Hidden default extrapolation coefficient.
DEFAULT_LOOP_CD_OMEGA = 0.15
# Source: jasontitus/loopedqwen SlicedLoRALinear max zero-padding overhead per fused projection.
_MAX_FUSED_ZERO_PAD_BYTES = 4 * 1024 * 1024
# Source: Standard FP32 stabilization epsilon for rms_match and LoopCD-Hidden.
_MATCH_EPS = 1e-6


@dataclass
class LoopedQwenConfig:
    """Resolved runtime configuration for a looped Qwen backbone."""

    ckpt_path: str | None = None
    num_passes: int = DEFAULT_NUM_PASSES
    core_start: int = DEFAULT_CORE_START
    core_end: int = DEFAULT_CORE_END
    coda_lora_layers: int = DEFAULT_CODA_LORA_LAYERS
    mixer_rank: int = DEFAULT_MIXER_RANK
    entry_rank: int = DEFAULT_ENTRY_RANK
    lora_alpha: float = DEFAULT_LORA_ALPHA
    mode: str = "gated_workspace"
    per_pass_conditioning: bool = True
    fp32_lora_eval: bool = False
    t_max: int | None = None
    clamp_pass_idx: int | None = None
    loop_cd_omega: float = 0.0
    loop_cd_ref: str = "prev"
    loop_cd_rms_match: bool = True
    loop_cd_thinking: bool = True
    loop_cd_outlier_thresh: float = 0.0
    riccati_rho_guard: float = 0.0
    delta_rms_match: bool = False
    control_t1: bool = False

    def effective_max_slot(self) -> int | None:
        """Compute upper bound on conditioning table slot indices."""
        max_slot: int | None = (
            max(0, int(self.t_max) - 2)
            if (self.t_max is not None and int(self.t_max) >= 2)
            else None
        )
        if self.clamp_pass_idx is not None:
            clamp_cap = max(0, int(self.clamp_pass_idx))
            max_slot = clamp_cap if max_slot is None else min(max_slot, clamp_cap)
        return max_slot


@dataclass(slots=True)
class LoopedCoreState:
    """Per-span state threaded across PRELUDE -> CORE passes -> CODA."""

    anchor: torch.Tensor | None
    m0: torch.Tensor | None = None
    m_prev: torch.Tensor | None = None
    m_penult: torch.Tensor | None = None


def _read_mapping_or_attr(obj: object, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _as_dict(raw: object) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    if hasattr(raw, "__dict__"):
        return dict(vars(raw))
    return {}


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _parse_optional_int_env(name: str, fallback: int | None) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else fallback


def resolve_adapter_checkpoint(ckpt_spec: str | None) -> str | None:
    """Resolve local adapter checkpoint path without implicit network fetches."""
    raw = (ckpt_spec or "").strip()
    if not raw or raw.lower() in ("none", "zero", "off", "false", "0"):
        return None
    cand = Path(raw).expanduser()
    if cand.is_file():
        return str(cand.resolve())
    return raw


def _load_ckpt_metadata_raw(ckpt_path: str | None) -> dict[str, Any]:
    if not ckpt_path:
        return {}
    meta_path = Path(ckpt_path).with_suffix(".json")
    if not meta_path.is_file():
        return {}
    with meta_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return dict(data) if isinstance(data, Mapping) else {}


def load_ckpt_metadata_json(ckpt_path: str | None) -> dict[str, Any]:
    """Load the sibling `.json` metadata file next to an adapter checkpoint."""
    data = _load_ckpt_metadata_raw(ckpt_path)
    if not data:
        return {}
    loop_cfg = data.get("loop_config", data)
    return dict(loop_cfg) if isinstance(loop_cfg, Mapping) else {}


def resolve_looped_qwen_config(
    vllm_config: Any,
    *,
    default_core_start: int = DEFAULT_CORE_START,
    default_core_end: int = DEFAULT_CORE_END,
    default_coda_lora_layers: int = DEFAULT_CODA_LORA_LAYERS,
) -> LoopedQwenConfig:
    """Merge `hf_config`/`hf_text_config.looped_qwen`, sibling `.json`, and env overrides."""
    model_cfg = getattr(vllm_config, "model_config", None)
    hf_cfg = getattr(model_cfg, "hf_config", None)
    text_cfg = getattr(model_cfg, "hf_text_config", hf_cfg)

    raw_cfg = _read_mapping_or_attr(text_cfg, "looped_qwen")
    if raw_cfg is None and hf_cfg is not None:
        raw_cfg = _read_mapping_or_attr(hf_cfg, "looped_qwen")
    raw = _as_dict(raw_cfg)

    raw_ckpt = os.environ.get("VLLM_LOOPED_CKPT") or raw.get("ckpt_path")
    ckpt_path = resolve_adapter_checkpoint(str(raw_ckpt)) if raw_ckpt else None

    meta = _load_ckpt_metadata_raw(ckpt_path)
    loop_cfg = meta.get("loop_config", meta)
    merged = dict(loop_cfg) if isinstance(loop_cfg, Mapping) else {}
    merged.update({k: v for k, v in raw.items() if k != "ckpt_path"})

    control_t1 = _parse_bool_env("VLLM_LOOPED_CONTROL_T1", bool(merged.get("control_t1", False)))
    env_passes = _parse_optional_int_env("VLLM_LOOPED_NUM_PASSES", None)
    num_passes = (
        1
        if control_t1
        else int(
            env_passes if env_passes is not None else merged.get("num_passes", DEFAULT_NUM_PASSES)
        )
    )
    core_start = int(merged.get("core_start", default_core_start))
    core_end = int(merged.get("core_end", default_core_end))
    coda_lora_layers = int(merged.get("coda_lora_layers", default_coda_lora_layers))

    default_omega = DEFAULT_LOOP_CD_OMEGA if ckpt_path else 0.0
    env_omega = os.environ.get("VLLM_LOOPED_CD_OMEGA", "").strip()
    loop_cd_omega = (
        float(env_omega) if env_omega else float(merged.get("loop_cd_omega", default_omega))
    )
    if control_t1 or num_passes <= 1:
        loop_cd_omega = 0.0

    loop_cd_ref = (
        os.environ.get("VLLM_LOOPED_CD_REF", "").strip() or str(merged.get("loop_cd_ref", "prev"))
    ).lower()

    raw_tmax = meta.get("T_max")
    if raw_tmax is None:
        raw_tmax = merged.get("T_max")
    if raw_tmax is None:
        raw_tmax = merged.get("t_max")
    t_max = _parse_optional_int_env(
        "VLLM_LOOPED_T_MAX", int(raw_tmax) if raw_tmax is not None else None
    )

    return LoopedQwenConfig(
        ckpt_path=ckpt_path,
        num_passes=num_passes,
        core_start=core_start,
        core_end=core_end,
        coda_lora_layers=coda_lora_layers,
        mixer_rank=int(merged.get("mixer_rank", DEFAULT_MIXER_RANK)),
        entry_rank=int(merged.get("entry_rank", DEFAULT_ENTRY_RANK)),
        lora_alpha=float(merged.get("lora_alpha", DEFAULT_LORA_ALPHA)),
        mode=str(merged.get("mode", "gated_workspace")),
        per_pass_conditioning=bool(merged.get("per_pass_conditioning", True)),
        fp32_lora_eval=_parse_bool_env(
            "VLLM_LOOPED_FP32_LORA", bool(merged.get("fp32_lora_eval", False))
        ),
        t_max=t_max,
        clamp_pass_idx=_parse_optional_int_env(
            "VLLM_LOOPED_CLAMP_PASS_IDX", merged.get("clamp_pass_idx")
        ),
        loop_cd_omega=loop_cd_omega,
        loop_cd_ref=loop_cd_ref,
        loop_cd_rms_match=_parse_bool_env(
            "VLLM_LOOPED_CD_RMS_MATCH", bool(merged.get("loop_cd_rms_match", True))
        ),
        loop_cd_thinking=_parse_bool_env(
            "VLLM_LOOPED_CD_THINKING", bool(merged.get("loop_cd_thinking", True))
        ),
        loop_cd_outlier_thresh=float(merged.get("loop_cd_outlier_thresh", 0.0)),
        riccati_rho_guard=float(merged.get("riccati_rho_guard", 0.0)),
        delta_rms_match=bool(merged.get("delta_rms_match", False)),
        control_t1=control_t1,
    )


def _clamp_slot(idx: int, n_slots: int, max_slot: int | None = None) -> int:
    limit = n_slots - 1
    if max_slot is not None:
        limit = min(limit, max_slot)
    return min(max(0, int(idx)), max(0, limit))


def _resolve_buf(mod: nn.Module, dotted: str) -> torch.Tensor:
    cur: nn.Module = mod
    parts = dotted.split(".")
    for part in parts[:-1]:
        cur = getattr(cur, part)
    buf = getattr(cur, parts[-1])
    if not isinstance(buf, torch.Tensor):
        raise TypeError(f"Expected Tensor at {dotted}, got {type(buf)}")
    return buf


def _validate_staged_shapes(
    mod: nn.Module, staged: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    for name, val in staged.items():
        live = _resolve_buf(mod, name)
        if tuple(live.shape) != tuple(val.shape):
            raise ValueError(
                f"Adapter buffer shape mismatch for {name}: "
                f"expected {tuple(live.shape)}, got {tuple(val.shape)}"
            )
    return staged


def _commit_staged_buffers(
    mod: nn.Module, staged: dict[str, torch.Tensor], *, dev: torch.device
) -> None:
    for name, val in staged.items():
        live = _resolve_buf(mod, name)
        live.copy_(val.to(device=dev, dtype=live.dtype))


def rms_match_fp32(src: torch.Tensor, ref: torch.Tensor, eps: float = _MATCH_EPS) -> torch.Tensor:
    """Rescale ``src`` in FP32 so its per-token RMS matches ``ref``."""
    sf = src.float()
    rf = ref.float()
    src_ms = torch.mean(sf * sf, dim=-1, keepdim=True)
    ref_ms = torch.mean(rf * rf, dim=-1, keepdim=True)
    scale = torch.sqrt(ref_ms + float(eps)) / torch.sqrt(src_ms + float(eps))
    return sf * scale


def outlier_guarded_loopcd_hidden(
    m_prev: torch.Tensor,
    m_ref: torch.Tensor,
    *,
    omega: float | torch.Tensor,
    rms_match_enabled: bool = True,
    outlier_rms_thresh: float = 0.0,
    thinking: bool | torch.Tensor = True,
    eps: float = _MATCH_EPS,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply LoopCD-Hidden extrapolation with optional outlier masking and thinking gate."""
    if m_prev.shape != m_ref.shape:
        raise ValueError(
            f"Shape mismatch: m_prev={tuple(m_prev.shape)}, m_ref={tuple(m_ref.shape)}"
        )

    if isinstance(omega, torch.Tensor):
        omega_t = omega.to(device=m_prev.device, dtype=torch.float32)
        omega_nonzero: torch.Tensor | None = omega_t != 0.0
        omega_f: float | torch.Tensor = omega_t
    else:
        if not math.isfinite(float(omega)):
            raise ValueError(f"omega must be finite, got {omega!r}")
        if float(omega) == 0.0:
            return m_prev, {"applied": False, "outlier_count": 0}
        omega_f = float(omega)
        omega_nonzero = None

    if isinstance(thinking, bool) and not thinking:
        return m_prev, {"applied": False, "outlier_count": 0}

    mf = m_prev.float()
    rf = m_ref.float()

    if float(outlier_rms_thresh) > 0.0:
        tok_rms = torch.sqrt(torch.mean(mf * mf, dim=-1, keepdim=True) + float(eps))
        keep_mask = torch.abs(mf) <= float(outlier_rms_thresh) * tok_rms
    else:
        keep_mask = torch.ones_like(mf, dtype=torch.bool)

    if isinstance(thinking, torch.Tensor):
        t_mask = thinking.to(device=mf.device, dtype=torch.bool)
        while t_mask.ndim < mf.ndim:
            t_mask = t_mask.unsqueeze(-1)
        active_mask = keep_mask & t_mask
    else:
        t_mask = None
        active_mask = keep_mask

    delta = torch.where(active_mask, mf - rf, torch.zeros_like(mf))
    h_cd = mf + omega_f * delta
    if rms_match_enabled:
        if float(outlier_rms_thresh) == 0.0 and t_mask is None:
            h_cd = rms_match_fp32(h_cd, mf, eps=eps)
        else:
            km = keep_mask.to(dtype=mf.dtype)
            cnt = km.sum(dim=-1, keepdim=True)
            cnt_safe = cnt.clamp_min(1.0)
            src_ms = torch.sum((h_cd * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            ref_ms = torch.sum((mf * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            scale = torch.sqrt(ref_ms + float(eps)) / torch.sqrt(src_ms + float(eps))
            h_scaled = torch.where(cnt > 0.0, h_cd * scale, h_cd)
            h_cd = torch.where(active_mask, h_scaled, mf)

    h_out = h_cd.to(m_prev.dtype)
    if omega_nonzero is not None:
        h_out = torch.where(omega_nonzero, h_out, m_prev)
    return h_out, {"applied": True, "outlier_count": None}


def rms_per_stream(x: torch.Tensor, hc_count: int, eps: float = _MATCH_EPS) -> torch.Tensor:
    """Compute per-(token, HC stream) RMS in FP32 and broadcast across each stream."""
    d = x.shape[-1] // hc_count
    grouped = x.reshape(*x.shape[:-1], hc_count, d)
    rms = torch.sqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + eps)
    return rms.expand_as(grouped).reshape(x.shape)


def rms_match_per_stream(
    src: torch.Tensor, ref: torch.Tensor, hc_count: int, eps: float = _MATCH_EPS
) -> torch.Tensor:
    """Scale each HC stream of ``src`` in FP32 to match the per-stream RMS of ``ref``."""
    d = src.shape[-1] // hc_count
    sg = src.float().reshape(*src.shape[:-1], hc_count, d)
    rg = ref.float().reshape(*ref.shape[:-1], hc_count, d)
    s_rms = torch.sqrt(torch.mean(sg * sg, dim=-1, keepdim=True) + eps)
    r_rms = torch.sqrt(torch.mean(rg * rg, dim=-1, keepdim=True) + eps)
    return (sg * (r_rms / s_rms)).reshape(src.shape)


class GroupedStandardRMSNorm(nn.Module):
    """Per-stream FP32 RMSNorm for ``hc_count * hidden`` hyper-connection states."""

    weight: torch.Tensor

    def __init__(self, dims: int, group_size: int, eps: float = _MATCH_EPS) -> None:
        super().__init__()
        self.dims = int(dims)
        self.group_size = int(group_size)
        self.eps = float(eps)
        self.register_buffer("weight", torch.ones(self.dims, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        grouped = x.reshape(*orig_shape[:-1], -1, self.group_size)
        normed = grouped * torch.rsqrt(
            torch.mean(grouped * grouped, dim=-1, keepdim=True) + self.eps
        )
        return normed.reshape(orig_shape) * self.weight


# Source: Golden ratio contraction limit (phi - 1) in loop_guards.riccati_damp_step.
_RICCATI_RHO_MAX = 0.6180339887498949
# Source: Zero-velocity norm threshold in loop_guards.riccati_damp_step.
_RICCATI_ZERO_NORM_EPS = 1e-12


def riccati_damp_step(
    h_prev: torch.Tensor,
    h_cand: torch.Tensor,
    prev_delta: torch.Tensor | None = None,
    *,
    pass_idx: int = 3,
    min_pass_idx: int = 3,
    rho_guard: float = 0.58,
) -> torch.Tensor:
    """Bound pass contraction ``||h_next - h_prev|| / ||prev_delta|| <= rho_guard``."""
    if not (0.0 < float(rho_guard) < _RICCATI_RHO_MAX):
        raise ValueError(f"rho_guard must lie in (0, {_RICCATI_RHO_MAX}), got {rho_guard!r}")
    if int(pass_idx) < int(min_pass_idx) or prev_delta is None:
        return h_cand
    h_prev_f = h_prev.to(dtype=torch.float64)
    step = h_cand.to(dtype=torch.float64) - h_prev_f
    n_prev = torch.linalg.vector_norm(prev_delta.to(dtype=torch.float64), dim=-1, keepdim=True)
    n_step = torch.linalg.vector_norm(step, dim=-1, keepdim=True)
    max_step = float(rho_guard) * n_prev
    need_damp = n_step > max_step
    damp_scale = torch.where(
        n_prev > _RICCATI_ZERO_NORM_EPS,
        max_step / n_step.clamp_min(_RICCATI_ZERO_NORM_EPS),
        torch.zeros_like(n_step),
    )
    scale = torch.where(need_damp, damp_scale, torch.ones_like(n_step))
    return (h_prev_f + step * scale).to(h_cand.dtype)


class HCPreFoldedWorkspaceEntry(nn.Module):
    """Multi-stream Hyper-Connection workspace entry gate for Qwen4 pass ``p >= 1``."""

    entry_a_t: torch.Tensor
    entry_b_t: torch.Tensor
    gs_eff: torch.Tensor
    gm_eff: torch.Tensor
    rms_flag: torch.Tensor

    def __init__(self, hidden_size: int, hc_count: int, rank: int, eps: float = _MATCH_EPS) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        hc_hidden = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), hc_hidden)
        self.norm_s = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.norm_a = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.register_buffer("entry_a_t", torch.zeros(hc_hidden * 2, eff_rank, dtype=torch.float32))
        self.register_buffer("entry_b_t", torch.zeros(eff_rank, hc_hidden, dtype=torch.float32))
        self.register_buffer("gs_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self.register_buffer("gm_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self.register_buffer("rms_flag", torch.zeros(1, dtype=torch.float32))

    @torch.no_grad()
    def stage_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: int | None = None,
        delta_rms_match: bool = False,
    ) -> dict[str, torch.Tensor]:
        gs = tensors["workspace_entry.g_state_base"].float().clone()
        gm = tensors["workspace_entry.g_mix_base"].float().clone()
        if per_pass:
            ns = tensors["workspace_entry.g_state_pass"].shape[0]
            pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
            gs = (
                gs
                + tensors["workspace_entry.g_state_pass"][pi].float()
                + tensors["workspace_entry.g_state_rem"][ri].float()
            )
            gm = (
                gm
                + tensors["workspace_entry.g_mix_pass"][pi].float()
                + tensors["workspace_entry.g_mix_rem"][ri].float()
            )
        staged = {
            "norm_s.weight": tensors["workspace_entry.norm_s.weight"].float(),
            "norm_a.weight": tensors["workspace_entry.norm_a.weight"].float(),
            "entry_a_t": tensors["workspace_entry.entry_a"].float().t().contiguous(),
            "entry_b_t": tensors["workspace_entry.entry_b"].float().t().contiguous(),
            "gs_eff": torch.tanh(gs),
            "gm_eff": torch.tanh(gm) if delta_rms_match else gm,
            "rms_flag": torch.tensor([1.0 if delta_rms_match else 0.0], dtype=torch.float32),
        }
        return _validate_staged_shapes(self, staged)

    @torch.no_grad()
    def commit_staged(self, staged: dict[str, torch.Tensor], *, dev: torch.device) -> None:
        _commit_staged_buffers(self, staged, dev=dev)

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = anchor.dtype
        af = anchor.float()
        sf = s_prev.float()
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        s_hat = ns * rms_per_stream(af, self.hc_count, eps=_MATCH_EPS)
        cat = torch.cat([ns, na], dim=-1)
        delta = (cat @ self.entry_a_t) @ self.entry_b_t
        delta_matched = rms_match_per_stream(delta, af, self.hc_count, eps=_MATCH_EPS)
        delta_eff = delta + self.rms_flag * (delta_matched - delta)
        out = af + self.gs_eff * (s_hat - af) + self.gm_eff * delta_eff
        return out.to(orig_dtype)


class HCPreFoldedCrossPassMixer(nn.Module):
    """Multi-stream Hyper-Connection cross-pass mixer for Qwen4 Core sublayers."""

    mix_a_t: torch.Tensor
    mix_b_t: torch.Tensor
    g_eff: torch.Tensor
    dk_eff: torch.Tensor
    rms_flag: torch.Tensor

    def __init__(self, hidden_size: int, hc_count: int, rank: int, eps: float = _MATCH_EPS) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        hc_hidden = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), hc_hidden)
        self.norm = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.register_buffer("mix_a_t", torch.zeros(hc_hidden, eff_rank, dtype=torch.float32))
        self.register_buffer("mix_b_t", torch.zeros(eff_rank, hc_hidden, dtype=torch.float32))
        self.register_buffer("g_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self.register_buffer("dk_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self.register_buffer("rms_flag", torch.zeros(1, dtype=torch.float32))
        self.has_mixer_slot = False
        self._pending_mixer_slot = False

    @torch.no_grad()
    def stage_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        step_idx: int,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: int | None = None,
        delta_rms_match: bool = False,
    ) -> dict[str, torch.Tensor]:
        pfx = f"core_steps.{step_idx}.mixer."
        has_slot = f"{pfx}gamma" in tensors
        if not has_slot:
            # Mixers are sparse (loop_config.mixer_layers); an absent step is identity.
            staged = {k: torch.zeros_like(v) for k, v in self.named_buffers() if "." not in k}
            staged["norm.weight"] = torch.ones_like(self.norm.weight)
            staged["rms_flag"] = torch.tensor([1.0 if delta_rms_match else 0.0])
        else:
            g = tensors[f"{pfx}gamma"].float().clone()
            dk = tensors[f"{pfx}delta_kappa"].float().clone()
            if per_pass:
                ns = tensors[f"{pfx}gamma_pass"].shape[0]
                pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
                g = (
                    g
                    + tensors[f"{pfx}gamma_pass"][pi].float()
                    + tensors[f"{pfx}gamma_rem"][ri].float()
                )
                dk = (
                    dk
                    + tensors[f"{pfx}dkappa_pass"][pi].float()
                    + tensors[f"{pfx}dkappa_rem"][ri].float()
                )
            staged = {
                "norm.weight": tensors[f"{pfx}norm.weight"].float(),
                "mix_a_t": tensors[f"{pfx}mix_a"].float().t().contiguous(),
                "mix_b_t": tensors[f"{pfx}mix_b"].float().t().contiguous(),
                "g_eff": torch.tanh(g) if delta_rms_match else g,
                "dk_eff": torch.tanh(dk) if delta_rms_match else dk,
                "rms_flag": torch.tensor([1.0 if delta_rms_match else 0.0], dtype=torch.float32),
            }
        validated = _validate_staged_shapes(self, staged)
        self._pending_mixer_slot = has_slot
        return validated

    @torch.no_grad()
    def commit_staged(self, staged: dict[str, torch.Tensor], *, dev: torch.device) -> None:
        _commit_staged_buffers(self, staged, dev=dev)
        self.has_mixer_slot = self._pending_mixer_slot

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        u = self.norm(m_prev.float())
        delta = (u @ self.mix_a_t) @ self.mix_b_t
        xf = x.float()
        delta_matched = rms_match_per_stream(delta, xf, self.hc_count, eps=_MATCH_EPS)
        delta_eff = delta + self.rms_flag * (delta_matched - delta)
        out = xf + self.dk_eff * xf + self.g_eff * delta_eff
        return out.to(orig_dtype)


def _infer_linear_dims(base: nn.Module) -> tuple[int | None, int | None]:
    """Infer local ``(in_features, out_features)`` seen by ``base.forward(x)``."""
    in_dim: int | None = None
    in_attrs = (
        ("in_features", "input_size_per_partition", "input_size")
        if bool(getattr(base, "input_is_parallel", True))
        else ("in_features", "input_size", "input_size_per_partition")
    )
    for attr in in_attrs:
        val = getattr(base, attr, None)
        if isinstance(val, int) and val > 0:
            in_dim = int(val)
            break

    out_dim: int | None = None
    out_attrs = (
        ("out_features", "output_size")
        if bool(getattr(base, "gather_output", False))
        else ("out_features", "output_size_per_partition", "output_size")
    )
    for attr in out_attrs:
        val = getattr(base, attr, None)
        if isinstance(val, int) and val > 0:
            out_dim = int(val)
            break
    if out_dim is None:
        for attr in ("output_partition_sizes", "output_sizes"):
            sizes = getattr(base, attr, None)
            if sizes is not None:
                total = sum(int(x) for x in sizes)
                if total > 0:
                    out_dim = total
                    break

    if (in_dim is None or out_dim is None) and getattr(base, "quant_method", None) is None:
        weight = getattr(base, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.ndim == 2 and weight.is_floating_point():
            if out_dim is None and weight.shape[0] > 0:
                out_dim = int(weight.shape[0])
            if in_dim is None and weight.shape[1] > 0:
                in_dim = int(weight.shape[1])
    return in_dim, out_dim


class SlicedLoRALinear(nn.Module):
    """Wraps a frozen linear layer with pre-folded slice-targeted LoRA deltas."""

    @staticmethod
    def validate_base_slices(
        base: nn.Module,
        slices: Sequence[tuple[int, int, torch.Tensor, torch.Tensor]],
    ) -> None:
        in_dim, out_dim = _infer_linear_dims(base)
        parsed: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for start, end, a_t, b_eff_t in slices:
            rng = (int(start), int(end))
            if rng[0] < 0 or rng[0] >= rng[1]:
                raise ValueError(f"Invalid slice range {rng}; expected 0 <= start < end")
            if rng in seen:
                raise ValueError(f"Duplicate slice range {rng} in SlicedLoRALinear")
            seen.add(rng)
            parsed.append(rng)
            if a_t.ndim != 2 or b_eff_t.ndim != 2:
                raise ValueError(
                    f"LoRA slice tensors for {rng} must be 2D, "
                    f"got {tuple(a_t.shape)} and {tuple(b_eff_t.shape)}"
                )
            if a_t.shape[1] != b_eff_t.shape[0]:
                raise ValueError(
                    f"LoRA rank mismatch for {rng}: {tuple(a_t.shape)} vs {tuple(b_eff_t.shape)}"
                )
            width = rng[1] - rng[0]
            if b_eff_t.shape[1] != width:
                raise ValueError(
                    f"Slice output width mismatch for {rng}: expected {width}, "
                    f"got {tuple(b_eff_t.shape)}"
                )
            if in_dim is not None and a_t.shape[0] != in_dim:
                raise ValueError(
                    f"Slice input feature mismatch for {rng}: expected {in_dim}, "
                    f"got {tuple(a_t.shape)}"
                )
            if out_dim is not None and rng[1] > out_dim:
                raise ValueError(f"Slice range {rng} exceeds base output dimension {out_dim}")

        parsed.sort()
        for prev_rng, cur_rng in zip(parsed, parsed[1:]):
            if prev_rng[1] > cur_rng[0]:
                raise ValueError(f"Overlapping slice ranges {prev_rng} and {cur_rng}")

    def __init__(
        self,
        base: nn.Module,
        slices: Sequence[tuple[int, int, torch.Tensor, torch.Tensor]],
        *,
        fp32_eval: bool = False,
    ) -> None:
        super().__init__()
        self.validate_base_slices(base, slices)
        self.base = base
        self.fp32_eval = fp32_eval
        self.requires_unquantized_input = True
        self._ranges: list[tuple[int, int]] = []
        self._rank_offsets: list[tuple[int, int]] = []
        r_cursor = 0

        for idx, (start, end, a_t, b_eff_t) in enumerate(slices):
            self._ranges.append((int(start), int(end)))
            r_i = int(a_t.shape[1])
            self._rank_offsets.append((r_cursor, r_cursor + r_i))
            r_cursor += r_i
            self.register_buffer(f"a_t_{idx}", a_t.contiguous())
            self.register_buffer(f"b_t_{idx}", b_eff_t.contiguous())

        self._n_slices = len(self._ranges)
        self._total_rank = r_cursor
        self._has_fused = False

        if self._n_slices > 0 and r_cursor > 0:
            _, inferred_out_dim = _infer_linear_dims(base)
            if inferred_out_dim is not None and max(e for _, e in self._ranges) <= inferred_out_dim:
                a0 = getattr(self, "a_t_0")
                in0, dt0, dev0 = int(a0.shape[0]), a0.dtype, a0.device
                active_elems = sum(
                    (e - s) * (r1 - r0)
                    for (s, e), (r0, r1) in zip(self._ranges, self._rank_offsets)
                )
                zero_bytes = max(0, r_cursor * inferred_out_dim - active_elems) * a0.element_size()
                uniform = zero_bytes <= _MAX_FUSED_ZERO_PAD_BYTES and all(
                    getattr(self, f"a_t_{i}").shape[0] == in0
                    and getattr(self, f"a_t_{i}").dtype == dt0
                    and getattr(self, f"b_t_{i}").dtype == dt0
                    and getattr(self, f"a_t_{i}").device == dev0
                    and getattr(self, f"b_t_{i}").device == dev0
                    for i in range(self._n_slices)
                )
                if uniform:
                    self.register_buffer(
                        "_fused_a_t",
                        torch.empty((in0, r_cursor), dtype=dt0, device=dev0),
                        persistent=False,
                    )
                    self.register_buffer(
                        "_fused_b_t",
                        torch.zeros((r_cursor, inferred_out_dim), dtype=dt0, device=dev0),
                        persistent=False,
                    )
                    self._has_fused = True
                    if not self._fused_b_t.is_meta:
                        self._sync_fused_buffers_()

    @torch.no_grad()
    def _sync_fused_buffers_(self) -> None:
        if not self._has_fused or self._fused_b_t.is_meta:
            return
        self._fused_b_t.zero_()
        for idx, ((s0, s1), (r0, r1)) in enumerate(zip(self._ranges, self._rank_offsets)):
            self._fused_a_t[:, r0:r1].copy_(getattr(self, f"a_t_{idx}"))
            self._fused_b_t[r0:r1, s0:s1].copy_(getattr(self, f"b_t_{idx}"))

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "quant_method":
                raise
            base = self._modules.get("base")
            if base is not None:
                return getattr(base, name)
            raise

    @torch.no_grad()
    def zero_slices_(self) -> None:
        """Zero all slice LoRA buffers in-place."""
        for idx in range(self._n_slices):
            getattr(self, f"a_t_{idx}").zero_()
            getattr(self, f"b_t_{idx}").zero_()
        if self._has_fused:
            self._fused_a_t.zero_()
            self._fused_b_t.zero_()

    def validate_slices(
        self,
        slices: Sequence[tuple[int, int, torch.Tensor, torch.Tensor]],
        *,
        allow_partial: bool = False,
    ) -> None:
        if not allow_partial and len(slices) != self._n_slices:
            raise ValueError(f"Slice count mismatch: {len(slices)} != {self._n_slices}")
        range_to_idx = {rng: idx for idx, rng in enumerate(self._ranges)}
        seen: set[tuple[int, int]] = set()
        for start, end, a_t, b_eff_t in slices:
            rng = (int(start), int(end))
            if rng in seen:
                raise ValueError(f"Duplicate slice range {rng} in update_slices_")
            seen.add(rng)
            if rng not in range_to_idx:
                raise ValueError(f"Slice range {rng} not in pre-allocated topology {self._ranges}")
            idx = range_to_idx[rng]
            buf_a = getattr(self, f"a_t_{idx}")
            buf_b = getattr(self, f"b_t_{idx}")
            if tuple(buf_a.shape) != tuple(a_t.shape) or tuple(buf_b.shape) != tuple(b_eff_t.shape):
                raise ValueError(
                    f"Slice shape mismatch for range {rng}: "
                    f"expected ({tuple(buf_a.shape)}, {tuple(buf_b.shape)}), "
                    f"got ({tuple(a_t.shape)}, {tuple(b_eff_t.shape)})"
                )

    @torch.no_grad()
    def update_slices_(
        self,
        slices: Sequence[tuple[int, int, torch.Tensor, torch.Tensor]],
        *,
        allow_partial: bool = False,
    ) -> None:
        self.validate_slices(slices, allow_partial=allow_partial)
        range_to_idx = {rng: idx for idx, rng in enumerate(self._ranges)}
        if allow_partial:
            self.zero_slices_()
        for start, end, a_t, b_eff_t in slices:
            idx = range_to_idx[(int(start), int(end))]
            buf_a = getattr(self, f"a_t_{idx}")
            buf_b = getattr(self, f"b_t_{idx}")
            buf_a.copy_(a_t.to(device=buf_a.device, dtype=buf_a.dtype))
            buf_b.copy_(b_eff_t.to(device=buf_b.device, dtype=buf_b.dtype))
        self._sync_fused_buffers_()

    def forward(self, x: torch.Tensor):
        res = self.base(x)
        if isinstance(res, tuple):
            out, bias = res
            is_tuple = True
        else:
            out, bias = res, None
            is_tuple = False

        if self._n_slices == 0 or self._total_rank == 0 or out.numel() == 0:
            return (out, bias) if is_tuple else out

        if not self.fp32_eval and self._has_fused and out.shape[-1] == self._fused_b_t.shape[1]:
            x2d = x.reshape(-1, x.shape[-1])
            low_rank = torch.mm(x2d, self._fused_a_t.to(x2d.dtype))
            delta = torch.mm(low_rank, self._fused_b_t.to(x2d.dtype)).reshape_as(out)
            out = out + delta
            return (out, bias) if is_tuple else out

        out = out.clone()
        for idx in range(self._n_slices):
            start, end = self._ranges[idx]
            a_t = getattr(self, f"a_t_{idx}")
            b_t = getattr(self, f"b_t_{idx}")
            if self.fp32_eval:
                delta = ((x.float() @ a_t.float()) @ b_t.float()).to(out.dtype)
            else:
                delta = (x @ a_t.to(x.dtype)) @ b_t.to(x.dtype)
            out[..., start:end] = out[..., start:end] + delta
        return (out, bias) if is_tuple else out


def fold_lora_pair(
    tensors: dict[str, torch.Tensor],
    key_prefix: str,
    *,
    lora_alpha: float,
    p_idx: int | None,
    rem_idx: int | None,
    per_pass: bool,
    dtype: torch.dtype = torch.bfloat16,
    max_slot: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Load ``(lora_a, lora_b)`` and fold per-pass gating into ``b_eff_t``."""
    ka = f"{key_prefix}.lora_a"
    kb = f"{key_prefix}.lora_b"
    kp = f"{key_prefix}.pass_delta"
    kr = f"{key_prefix}.rem_delta"
    if ka not in tensors and kb not in tensors and kp not in tensors and kr not in tensors:
        return None
    a = tensors[ka].float()
    b = tensors[kb].float()
    rank = a.shape[0]
    scale = (
        (lora_alpha / float(rank))
        if (rank > 0 and lora_alpha > 0.0)
        else (1.0 if rank > 0 else 0.0)
    )

    gate = torch.ones(rank, dtype=torch.float32)
    if per_pass and p_idx is not None and rem_idx is not None:
        ns = tensors[kp].shape[0]
        pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
        gate = gate + tensors[kp][pi].float() + tensors[kr][ri].float()

    b_eff = b * (gate * scale).unsqueeze(0)
    return a.t().to(dtype).contiguous(), b_eff.t().to(dtype).contiguous()


@torch.no_grad()
def zero_loop_modules(
    workspace_entries: Sequence[nn.Module],
    cross_pass_mixers: Sequence[Sequence[nn.Module]],
    loop_pass_layers: Sequence[Sequence[nn.Module]],
    coda_layers: Sequence[nn.Module],
    *,
    residual_gates: Sequence[nn.Module] = (),
) -> None:
    """Zero all pre-allocated adapter buffers in-place without mutating module topology."""
    for we in workspace_entries:
        for attr in ("gs_eff", "gm_eff", "rms_flag"):
            if hasattr(we, attr):
                getattr(we, attr).zero_()
    for gm in residual_gates:
        gate = getattr(gm, "gate", None)
        if isinstance(gate, torch.Tensor):
            gate.zero_()
    for pass_mixers in cross_pass_mixers:
        for mx in pass_mixers:
            for attr in ("g_eff", "dk_eff", "rms_flag"):
                if hasattr(mx, attr):
                    getattr(mx, attr).zero_()
            if isinstance(mx, HCPreFoldedCrossPassMixer):
                mx.has_mixer_slot = False
    for layer_seq in (*loop_pass_layers, coda_layers):
        for lyr in layer_seq:
            for mod in lyr.modules():
                if isinstance(mod, SlicedLoRALinear):
                    mod.zero_slices_()
