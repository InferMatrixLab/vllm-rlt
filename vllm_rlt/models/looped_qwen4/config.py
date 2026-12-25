"""Runtime configuration and detection helpers for Looped Qwen4 models."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vllm_rlt.models.looped_qwen4 import LOOPED_QWEN4_MODELS
from vllm_rlt.models.looped_qwen35.config import _normalize_loop_fields, _read_model_overrides

LOOPED_QWEN4_MODEL_TYPES = ("qwen4_exp_text", "qwen4_exp", "qwen4_moe_text", "qwen4_moe")

# Source: jasontitus/loopedqwen LoopedRuntimeConfig defaults.
DEFAULT_NUM_PASSES = 3
# Source: jasontitus/loopedqwen Qwen4-35B-A3B 40-layer prelude/core boundary (layers 0..11).
DEFAULT_CORE_START = 12
# Source: jasontitus/loopedqwen Qwen4-35B-A3B 40-layer exclusive core/coda boundary (layers 12..27).
DEFAULT_CORE_END = 28
# Source: jasontitus/loopedqwen Qwen4-35B-A3B adapter coda LoRA layer count.
DEFAULT_CODA_LORA_LAYERS = 8
# Source: jasontitus/loopedqwen LoopedRuntimeConfig default low-rank mixer dim.
DEFAULT_MIXER_RANK = 128
# Source: jasontitus/loopedqwen LoopedRuntimeConfig default low-rank workspace entry dim.
DEFAULT_ENTRY_RANK = 128
# Source: jasontitus/loopedqwen LoopedRuntimeConfig default LoRA alpha.
DEFAULT_LORA_ALPHA = 32.0
# Source: jasontitus/loopedqwen LoopCD-Hidden default extrapolation coefficient.
DEFAULT_LOOP_CD_OMEGA = 0.15
# Source: Golden ratio contraction limit (phi - 1) in loop_guards.riccati_damp_step.
_RICCATI_RHO_MAX = 0.6180339887498949
_ZERO_INIT_SENTINEL = "zero"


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
    allow_zero_init: bool = False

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


def resolve_adapter_checkpoint(ckpt_spec: str | None) -> str | None:
    """Resolve local adapter checkpoint path without implicit network fetches."""
    if ckpt_spec is None:
        return None
    if not isinstance(ckpt_spec, str):
        raise ValueError(f"Looped Qwen ckpt_path must be a string path or None, got {ckpt_spec!r}")
    raw = ckpt_spec.strip()
    if not raw or raw.lower() == _ZERO_INIT_SENTINEL:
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
        try:
            data = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed adapter metadata JSON in {meta_path}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ValueError(
            f"Expected JSON object in adapter metadata {meta_path}, got {type(data).__name__}"
        )
    return dict(data)


def _extract_loop_config(meta: Mapping[str, Any]) -> dict[str, Any]:
    if "loop_config" not in meta:
        return dict(meta)
    loop_cfg = meta["loop_config"]
    if not isinstance(loop_cfg, Mapping):
        raise ValueError(
            f"Expected 'loop_config' in adapter metadata to be a mapping, "
            f"got {type(loop_cfg).__name__}"
        )
    return dict(loop_cfg)


def load_ckpt_metadata_json(ckpt_path: str | None) -> dict[str, Any]:
    """Load the sibling `.json` metadata file next to an adapter checkpoint."""
    return _extract_loop_config(_load_ckpt_metadata_raw(ckpt_path))


def _read_merged_config(model_config: Any) -> tuple[str | None, bool, dict[str, Any]]:
    model_overrides = _read_model_overrides(model_config)
    raw_ckpt = model_overrides.get("ckpt_path")
    ckpt_path = resolve_adapter_checkpoint(raw_ckpt)
    explicit_zero = isinstance(raw_ckpt, str) and raw_ckpt.strip().lower() == _ZERO_INIT_SENTINEL
    adapter_metadata = _load_ckpt_metadata_raw(ckpt_path)

    # Apply precedence once: top-level adapter metadata < nested loop_config < model overrides.
    merged = _normalize_loop_fields(
        {k: v for k, v in adapter_metadata.items() if k != "loop_config"}
    )
    if "loop_config" in adapter_metadata:
        merged.update(_normalize_loop_fields(_extract_loop_config(adapter_metadata)))
    merged.update({k: v for k, v in model_overrides.items() if k != "ckpt_path"})
    return ckpt_path, explicit_zero, merged


def _resolve_pass_count(merged: Mapping[str, Any]) -> tuple[bool, int]:
    control_t1 = bool(merged.get("control_t1", False))
    num_passes = 1 if control_t1 else int(merged.get("num_passes", DEFAULT_NUM_PASSES))
    return control_t1, num_passes


def resolve_looped_qwen4_num_passes(model_config: Any) -> int:
    """Resolve the effective recurrent pass count, including single-pass override."""
    _, _, merged = _read_merged_config(model_config)
    _, num_passes = _resolve_pass_count(merged)
    return num_passes


def resolve_looped_qwen_config(model_config: Any) -> LoopedQwenConfig:
    """Merge ``config.json``, ``--hf-overrides``, and sibling adapter metadata per field."""
    ckpt_path, explicit_zero, merged = _read_merged_config(model_config)
    control_t1, num_passes = _resolve_pass_count(merged)
    if num_passes > 1 and ckpt_path is None and not explicit_zero:
        raise ValueError(
            "Looped Qwen4 with num_passes > 1 requires a local adapter checkpoint via "
            '`--hf-overrides \'{"looped_qwen":{"ckpt_path":...}}\'` or `config.json`; '
            f'pass "{_ZERO_INIT_SENTINEL}" explicitly only for zero-initialized testing.'
        )

    default_omega = DEFAULT_LOOP_CD_OMEGA if ckpt_path else 0.0
    loop_cd_omega = float(merged.get("loop_cd_omega", default_omega))
    if num_passes <= 1:
        loop_cd_omega = 0.0
    if not math.isfinite(loop_cd_omega):
        raise ValueError(f"loop_cd_omega must be finite, got {loop_cd_omega!r}")

    riccati_rho_guard = float(merged.get("riccati_rho_guard", 0.0))
    if riccati_rho_guard != 0.0 and not (0.0 < riccati_rho_guard < _RICCATI_RHO_MAX):
        raise ValueError(
            f"riccati_rho_guard must be 0 or in (0, {_RICCATI_RHO_MAX}), got {riccati_rho_guard!r}"
        )

    raw_tmax = merged.get("t_max")
    raw_clamp = merged.get("clamp_pass_idx")
    return LoopedQwenConfig(
        ckpt_path=ckpt_path,
        num_passes=num_passes,
        core_start=int(merged.get("core_start", DEFAULT_CORE_START)),
        core_end=int(merged.get("core_end", DEFAULT_CORE_END)),
        coda_lora_layers=int(merged.get("coda_lora_layers", DEFAULT_CODA_LORA_LAYERS)),
        mixer_rank=int(merged.get("mixer_rank", DEFAULT_MIXER_RANK)),
        entry_rank=int(merged.get("entry_rank", DEFAULT_ENTRY_RANK)),
        lora_alpha=float(merged.get("lora_alpha", DEFAULT_LORA_ALPHA)),
        mode=str(merged.get("mode", "gated_workspace")),
        per_pass_conditioning=bool(merged.get("per_pass_conditioning", True)),
        fp32_lora_eval=bool(merged.get("fp32_lora_eval", False)),
        t_max=int(raw_tmax) if raw_tmax is not None else None,
        clamp_pass_idx=int(raw_clamp) if raw_clamp is not None else None,
        loop_cd_omega=loop_cd_omega,
        loop_cd_ref=str(merged.get("loop_cd_ref", "prev")).lower(),
        loop_cd_rms_match=bool(merged.get("loop_cd_rms_match", True)),
        loop_cd_thinking=bool(merged.get("loop_cd_thinking", True)),
        loop_cd_outlier_thresh=float(merged.get("loop_cd_outlier_thresh", 0.0)),
        riccati_rho_guard=riccati_rho_guard,
        delta_rms_match=bool(merged.get("delta_rms_match", False)),
        control_t1=control_t1,
        allow_zero_init=explicit_zero,
    )
