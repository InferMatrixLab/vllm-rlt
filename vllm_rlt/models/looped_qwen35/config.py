"""Runtime configuration and offline checkpoint resolution for Looped Qwen3.8-27B (v3.1)."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOOPED_QWEN_ARCH = "LoopedQwen3_5ForCausalLM"
MAX_NUM_PASSES = 8
_V31_RELPATH = "v3.1/ckpt_200.safetensors"
_ZERO_INIT_SENTINELS = frozenset({"none", "zero", "off", "false", "0"})


@dataclass(slots=True)
class LoopedQwen3_5Config:
    """Adapter and loop execution parameters for Looped Qwen3.8-27B v3.1."""

    ckpt_path: str | None = None
    num_passes: int = 3
    core_start: int = 24
    core_end: int = 40
    mixer_rank: int = 128
    entry_rank: int = 128
    lora_alpha: float = 32.0
    coda_lora_layers: int = 12
    t_max: int | None = 4
    loop_cd_omega: float = 0.15
    allow_zero_init: bool = False

    def effective_max_slot(self) -> int | None:
        if self.t_max is not None and int(self.t_max) >= 2:
            return max(0, int(self.t_max) - 2)
        return None


def is_looped_qwen_model_config(model_config: Any) -> bool:
    """Return True when ``model_config`` targets ``LoopedQwen3_5ForCausalLM``."""
    architectures = getattr(model_config, "architectures", None)
    if not isinstance(architectures, (list, tuple)) or not architectures:
        hf_cfg = getattr(model_config, "hf_config", None)
        architectures = getattr(hf_cfg, "architectures", None)
    return isinstance(architectures, (list, tuple)) and LOOPED_QWEN_ARCH in architectures


def resolve_local_adapter_checkpoint(ckpt_spec: str | None) -> str | None:
    """Resolve a local v3.1 adapter checkpoint file or directory without network fetches."""
    raw = (ckpt_spec or "").strip()
    if not raw or raw.lower() in _ZERO_INIT_SENTINELS:
        return None
    candidate = Path(raw).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    if candidate.is_dir():
        nested = candidate / _V31_RELPATH
        if nested.is_file():
            return str(nested.resolve())
        raise FileNotFoundError(
            f"No Looped Qwen v3.1 adapter checkpoint found in directory {candidate}; "
            f"expected {_V31_RELPATH!r}"
        )
    raise FileNotFoundError(
        f"Looped Qwen v3.1 adapter checkpoint not found at {candidate!s}. "
        "Pass an existing local `.safetensors` file or adapter directory via "
        '`VLLM_LOOPED_CKPT` or `--hf-overrides \'{"looped_qwen":{"ckpt_path":...}}\'`.'
    )


def _read_raw_override(model_config: Any) -> dict[str, Any]:
    hf_cfg = getattr(model_config, "hf_config", None)
    text_cfg = getattr(model_config, "hf_text_config", None)
    raw = getattr(hf_cfg, "looped_qwen", None) or getattr(text_cfg, "looped_qwen", None) or {}
    return dict(raw) if isinstance(raw, Mapping) else {}


def resolve_looped_qwen_num_passes(model_config: Any) -> int:
    """Resolve the configured maximum recurrent pass count ``1 <= T <= 8``."""
    raw = _read_raw_override(model_config)
    env_t = os.environ.get("VLLM_LOOPED_NUM_PASSES", "").strip()
    if env_t:
        num_passes = int(env_t)
    elif "num_passes" in raw:
        num_passes = int(raw["num_passes"])
    else:
        num_passes = 3
    if not (1 <= num_passes <= MAX_NUM_PASSES):
        raise ValueError(
            f"Looped Qwen num_passes must be in [1, {MAX_NUM_PASSES}], got {num_passes}"
        )
    return num_passes


def resolve_looped_qwen_config(model_config: Any) -> LoopedQwen3_5Config:
    """Build a validated ``LoopedQwen3_5Config`` from HF overrides, env vars, and v3.1 JSON."""
    raw = _read_raw_override(model_config)
    env_ckpt = os.environ.get("VLLM_LOOPED_CKPT", "").strip()
    if env_ckpt:
        raw_ckpt: str | None = env_ckpt
    else:
        raw_ckpt_val = raw.get("ckpt_path")
        raw_ckpt = str(raw_ckpt_val).strip() if raw_ckpt_val is not None else None
    explicit_zero = bool(raw_ckpt and raw_ckpt.lower() in _ZERO_INIT_SENTINELS)
    ckpt_path = resolve_local_adapter_checkpoint(raw_ckpt)

    num_passes = resolve_looped_qwen_num_passes(model_config)
    if num_passes > 1 and ckpt_path is None and not explicit_zero:
        raise ValueError(
            "Looped Qwen with num_passes > 1 requires a local v3.1 adapter checkpoint via "
            '`VLLM_LOOPED_CKPT` or `--hf-overrides \'{"looped_qwen":{"ckpt_path":...}}\'`; '
            'pass "zero" explicitly only for zero-initialized testing.'
        )

    meta: dict[str, Any] = {}
    if ckpt_path is not None:
        meta_path = Path(ckpt_path).with_suffix(".json")
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())

    lc: dict[str, Any] = dict(meta.get("loop_config", meta))
    lc.update({k: v for k, v in raw.items() if k != "ckpt_path"})

    mode = str(lc.get("mode", "gated_workspace"))
    if mode != "gated_workspace":
        raise ValueError(f"Only v3.1 'gated_workspace' adapter mode is supported, got {mode!r}")
    if lc.get("per_pass_conditioning", True) is False:
        raise ValueError(
            "Only v3.1 checkpoints with per_pass_conditioning=True are supported; "
            "got per_pass_conditioning=False"
        )

    text_cfg = getattr(model_config, "hf_text_config", None)
    num_layers = getattr(text_cfg, "num_hidden_layers", 64)

    core_start = int(lc.get("core_start", 24))
    core_end = int(lc.get("core_end", 40))
    if not (0 <= core_start < core_end < num_layers):
        raise ValueError(
            f"Invalid core span [{core_start}, {core_end}) for model with {num_layers} layers; "
            "v3.1 requires a non-empty Coda (core_end < num_hidden_layers)"
        )

    env_omega = os.environ.get("VLLM_LOOPED_CD_OMEGA", "").strip()
    if env_omega:
        cd_omega = float(env_omega)
    elif "loop_cd_omega" in lc:
        cd_omega = float(lc["loop_cd_omega"])
    else:
        cd_omega = 0.15 if num_passes >= 3 else 0.0
    if not math.isfinite(cd_omega):
        raise ValueError(f"loop_cd_omega must be finite, got {cd_omega!r}")

    if "T_max" in raw or "t_max" in raw:
        raw_tmax = raw.get("T_max", raw.get("t_max"))
    elif "T_max" in lc or "t_max" in lc:
        raw_tmax = lc.get("T_max", lc.get("t_max"))
    else:
        raw_tmax = meta.get("T_max", 4)
    t_max = int(raw_tmax) if raw_tmax is not None else None

    return LoopedQwen3_5Config(
        ckpt_path=ckpt_path,
        num_passes=num_passes,
        core_start=core_start,
        core_end=core_end,
        mixer_rank=int(lc.get("mixer_rank", 128)),
        entry_rank=int(lc.get("entry_rank", 128)),
        lora_alpha=float(lc.get("lora_alpha", 32.0)),
        coda_lora_layers=int(lc.get("coda_lora_layers", 12)),
        t_max=t_max,
        loop_cd_omega=cd_omega,
        allow_zero_init=explicit_zero,
    )
