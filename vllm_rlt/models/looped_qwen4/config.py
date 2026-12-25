"""Runtime configuration and detection helpers for Looped Qwen4 models."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vllm_rlt.models.looped_qwen4 import LOOPED_QWEN4_MODELS

LOOPED_QWEN4_MODEL_TYPES = ("qwen4_exp_text", "qwen4_exp", "qwen4_moe_text", "qwen4_moe")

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


def is_looped_qwen4_model_config(model_config: Any) -> bool:
    """Return True when ``model_config`` targets a Looped Qwen4 architecture or config."""
    text = getattr(model_config, "hf_text_config", None)
    if getattr(text, "model_type", None) not in LOOPED_QWEN4_MODEL_TYPES:
        return False
    hf_config = getattr(model_config, "hf_config", None)
    if getattr(text, "looped_qwen", None) is not None or (
        hf_config is not None and getattr(hf_config, "looped_qwen", None) is not None
    ):
        return True
    arch = getattr(model_config, "architecture", None)
    archs = (
        getattr(model_config, "architectures", None)
        or getattr(hf_config, "architectures", None)
        or getattr(text, "architectures", None)
        or ()
    )
    return arch in LOOPED_QWEN4_MODELS or any(item in LOOPED_QWEN4_MODELS for item in archs)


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


def _extract_loop_config(meta: Mapping[str, Any]) -> dict[str, Any]:
    loop_cfg = meta.get("loop_config", meta)
    return dict(loop_cfg) if isinstance(loop_cfg, Mapping) else {}


def load_ckpt_metadata_json(ckpt_path: str | None) -> dict[str, Any]:
    """Load the sibling `.json` metadata file next to an adapter checkpoint."""
    return _extract_loop_config(_load_ckpt_metadata_raw(ckpt_path))


def _read_merged_config(model_config: Any) -> tuple[str | None, dict[str, Any], dict[str, Any]]:
    hf_cfg = getattr(model_config, "hf_config", None)
    text_cfg = getattr(model_config, "hf_text_config", hf_cfg)

    raw_cfg = _read_mapping_or_attr(text_cfg, "looped_qwen")
    if raw_cfg is None and hf_cfg is not None:
        raw_cfg = _read_mapping_or_attr(hf_cfg, "looped_qwen")
    raw = _as_dict(raw_cfg)

    raw_ckpt = os.environ.get("VLLM_LOOPED_CKPT") or raw.get("ckpt_path")
    ckpt_path = resolve_adapter_checkpoint(str(raw_ckpt)) if raw_ckpt else None

    meta = _load_ckpt_metadata_raw(ckpt_path)
    merged = _extract_loop_config(meta)
    merged.update({k: v for k, v in raw.items() if k != "ckpt_path"})
    return ckpt_path, meta, merged


def _resolve_pass_count(merged: Mapping[str, Any]) -> tuple[bool, int]:
    control_t1 = _parse_bool_env("VLLM_LOOPED_CONTROL_T1", bool(merged.get("control_t1", False)))
    env_passes = _parse_optional_int_env("VLLM_LOOPED_NUM_PASSES", None)
    num_passes = (
        1
        if control_t1
        else int(
            env_passes if env_passes is not None else merged.get("num_passes", DEFAULT_NUM_PASSES)
        )
    )
    return control_t1, num_passes


def resolve_looped_qwen4_num_passes(model_config: Any) -> int:
    """Resolve the effective recurrent pass count, including single-pass override."""
    _, _, merged = _read_merged_config(model_config)
    _, num_passes = _resolve_pass_count(merged)
    return num_passes


def resolve_looped_qwen_config(
    model_config: Any,
    *,
    default_core_start: int = DEFAULT_CORE_START,
    default_core_end: int = DEFAULT_CORE_END,
    default_coda_lora_layers: int = DEFAULT_CODA_LORA_LAYERS,
) -> LoopedQwenConfig:
    """Merge `hf_config`/`hf_text_config.looped_qwen`, sibling `.json`, and env overrides."""
    ckpt_path, meta, merged = _read_merged_config(model_config)
    control_t1, num_passes = _resolve_pass_count(merged)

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

    raw_tmax = next(
        (v for v in (meta.get("T_max"), merged.get("T_max"), merged.get("t_max")) if v is not None),
        None,
    )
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
