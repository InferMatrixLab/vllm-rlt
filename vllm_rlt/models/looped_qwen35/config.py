"""Runtime configuration and offline checkpoint resolution for Looped Qwen3.8-27B."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOOPED_QWEN_ARCH = "LoopedQwen3_5ForCausalLM"

_DEFAULT_VARIANT_RELPATHS: tuple[str, ...] = (
    "v3.1/ckpt_200.safetensors",
    "ckpt_final.safetensors",
)


@dataclass(slots=True)
class LoopedQwen3_5Config:
    """Adapter and loop execution parameters for Looped Qwen3.8-27B."""

    ckpt_path: str | None = None
    num_passes: int = 3
    core_start: int = 24
    core_end: int = 40
    mode: str = "gated_workspace"
    mixer_rank: int = 128
    entry_rank: int = 128
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: str = "routing_and_out"
    coda_lora_rank: int = 16
    coda_lora_layers: int = 12
    per_pass_conditioning: bool = True
    fp32_lora_eval: bool = False
    t_max: int | None = None
    clamp_pass_idx: int | None = None
    loop_cd_omega: float = 0.15
    loop_cd_ref: str = "prev"
    loop_cd_rms_match: bool = True
    loop_cd_thinking: bool = True
    loop_cd_outlier_thresh: float = 0.0
    riccati_rho_guard: float = 0.0
    delta_rms_match: bool = False

    def effective_max_slot(self) -> int | None:
        max_slot: int | None = (
            max(0, int(self.t_max) - 2)
            if (self.t_max is not None and int(self.t_max) >= 2)
            else None
        )
        if self.clamp_pass_idx is not None:
            clamp_cap = max(0, int(self.clamp_pass_idx))
            max_slot = clamp_cap if max_slot is None else min(max_slot, clamp_cap)
        return max_slot


def is_looped_qwen_model_config(model_config: Any) -> bool:
    """Return True when ``model_config`` targets ``LoopedQwen3_5ForCausalLM``."""
    architectures = getattr(model_config, "architectures", None)
    if not isinstance(architectures, (list, tuple)):
        hf_cfg = getattr(model_config, "hf_config", None)
        architectures = getattr(hf_cfg, "architectures", None)
    return isinstance(architectures, (list, tuple)) and LOOPED_QWEN_ARCH in architectures


def resolve_local_adapter_checkpoint(ckpt_spec: str | None) -> str | None:
    """Resolve an explicit local adapter checkpoint file or directory without network fetches."""
    raw = (ckpt_spec or "").strip()
    if not raw or raw.lower() in ("none", "zero", "off", "false", "0"):
        return None
    candidate = Path(raw).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    if candidate.is_dir():
        for rel in _DEFAULT_VARIANT_RELPATHS:
            nested = candidate / rel
            if nested.is_file():
                return str(nested.resolve())
        raise FileNotFoundError(
            f"No Looped Qwen adapter checkpoint found in directory {candidate}; "
            f"expected one of {_DEFAULT_VARIANT_RELPATHS}"
        )
    raise FileNotFoundError(
        f"Looped Qwen adapter checkpoint not found at {candidate!s}. "
        "Pass an existing local `.safetensors` file or adapter directory via "
        '`VLLM_LOOPED_CKPT` or `--hf-overrides \'{"looped_qwen":{"ckpt_path":...}}\'`.'
    )


def _read_raw_override(model_config: Any) -> dict[str, Any]:
    hf_cfg = getattr(model_config, "hf_config", None)
    text_cfg = getattr(model_config, "hf_text_config", None)
    raw = getattr(hf_cfg, "looped_qwen", None) or getattr(text_cfg, "looped_qwen", None) or {}
    if isinstance(raw, Mapping):
        return dict(raw)
    return {}


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return raw.lower() not in ("0", "false", "no", "off")


def _parse_optional_int_env(name: str, fallback: int | None) -> int | None:
    raw = os.environ.get(name, "").strip()
    if raw:
        return int(raw)
    return fallback


def resolve_looped_qwen_num_passes(model_config: Any) -> int:
    """Resolve the configured maximum recurrent pass count ``T >= 1``."""
    raw = _read_raw_override(model_config)
    env_t = os.environ.get("VLLM_LOOPED_NUM_PASSES", "").strip()
    if env_t:
        num_passes = int(env_t)
    elif "num_passes" in raw:
        num_passes = int(raw["num_passes"])
    else:
        num_passes = 3
    if num_passes < 1:
        raise ValueError(f"Looped Qwen num_passes must be >= 1, got {num_passes}")
    return num_passes


def resolve_looped_qwen_config(model_config: Any) -> LoopedQwen3_5Config:
    """Build a validated ``LoopedQwen3_5Config`` from HF overrides, env vars, and adapter JSON."""
    raw = _read_raw_override(model_config)
    raw_ckpt = os.environ.get("VLLM_LOOPED_CKPT")
    if raw_ckpt is None:
        raw_ckpt_val = raw.get("ckpt_path")
        raw_ckpt = str(raw_ckpt_val) if raw_ckpt_val is not None else None
    ckpt_path = resolve_local_adapter_checkpoint(raw_ckpt)

    meta: dict[str, Any] = {}
    if ckpt_path is not None:
        meta_path = Path(ckpt_path).with_suffix(".json")
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())

    lc: dict[str, Any] = dict(meta.get("loop_config", meta))
    lc.update({k: v for k, v in raw.items() if k != "ckpt_path"})

    num_passes = resolve_looped_qwen_num_passes(model_config)
    text_cfg = getattr(model_config, "hf_text_config", None)
    num_layers = getattr(text_cfg, "num_hidden_layers", 64)

    default_core_start = int(lc.get("core_start", 24))
    default_core_end = int(lc.get("core_end", 40))
    if not (0 <= default_core_start < default_core_end <= num_layers):
        raise ValueError(
            f"Invalid core span [{default_core_start}, {default_core_end}) "
            f"for model with {num_layers} layers"
        )

    env_omega = os.environ.get("VLLM_LOOPED_CD_OMEGA", "").strip()
    if env_omega:
        cd_omega = float(env_omega)
    elif "loop_cd_omega" in raw:
        cd_omega = float(raw["loop_cd_omega"])
    elif "loop_cd_omega" in lc:
        cd_omega = float(lc["loop_cd_omega"])
    else:
        cd_omega = 0.15 if num_passes >= 3 else 0.0

    cd_ref = os.environ.get("VLLM_LOOPED_CD_REF", "").strip() or str(lc.get("loop_cd_ref", "prev"))
    if cd_ref not in ("prev", "first"):
        raise ValueError(f"loop_cd_ref must be 'prev' or 'first', got {cd_ref!r}")

    cd_rms = _parse_bool_env("VLLM_LOOPED_CD_RMS_MATCH", bool(lc.get("loop_cd_rms_match", True)))
    cd_thinking = _parse_bool_env(
        "VLLM_LOOPED_THINKING",
        bool(lc.get("loop_cd_thinking", lc.get("thinking", True))),
    )

    env_outlier = os.environ.get("VLLM_LOOPED_CD_OUTLIER_THRESH", "").strip()
    cd_outlier = float(env_outlier) if env_outlier else float(lc.get("loop_cd_outlier_thresh", 0.0))

    env_riccati = os.environ.get("VLLM_LOOPED_RICCATI_RHO_GUARD", "").strip()
    riccati_rho = float(env_riccati) if env_riccati else float(lc.get("riccati_rho_guard", 0.0))

    raw_tmax = meta.get("T_max", lc.get("T_max", lc.get("t_max")))
    t_max = int(raw_tmax) if raw_tmax is not None else None
    raw_clamp = _parse_optional_int_env(
        "VLLM_LOOPED_CLAMP_PASS_IDX",
        int(lc["clamp_pass_idx"]) if lc.get("clamp_pass_idx") is not None else None,
    )
    clamp_pass_idx = max(0, int(raw_clamp)) if raw_clamp is not None else None
    delta_rms_match = _parse_bool_env(
        "VLLM_LOOPED_DELTA_RMS_MATCH",
        bool(lc.get("delta_rms_match", False)),
    )

    for name, value in (
        ("loop_cd_omega", cd_omega),
        ("loop_cd_outlier_thresh", cd_outlier),
        ("riccati_rho_guard", riccati_rho),
    ):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")

    return LoopedQwen3_5Config(
        ckpt_path=ckpt_path,
        num_passes=num_passes,
        core_start=default_core_start,
        core_end=default_core_end,
        mode=str(lc.get("mode", "gated_workspace")),
        mixer_rank=int(lc.get("mixer_rank", 128)),
        entry_rank=int(lc.get("entry_rank", 128)),
        lora_rank=int(lc.get("lora_rank", 16)),
        lora_alpha=float(lc.get("lora_alpha", 32.0)),
        lora_targets=str(lc.get("lora_targets", "routing_and_out")),
        coda_lora_rank=int(lc.get("coda_lora_rank", 16)),
        coda_lora_layers=int(lc.get("coda_lora_layers", 12)),
        per_pass_conditioning=bool(lc.get("per_pass_conditioning", True)),
        fp32_lora_eval=bool(lc.get("fp32_lora_eval", False)),
        t_max=t_max,
        clamp_pass_idx=clamp_pass_idx,
        loop_cd_omega=cd_omega,
        loop_cd_ref=cd_ref,
        loop_cd_rms_match=cd_rms,
        loop_cd_thinking=cd_thinking,
        loop_cd_outlier_thresh=cd_outlier,
        riccati_rho_guard=riccati_rho,
        delta_rms_match=delta_rms_match,
    )
