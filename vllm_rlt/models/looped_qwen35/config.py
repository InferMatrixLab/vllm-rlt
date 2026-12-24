"""Runtime configuration and offline checkpoint resolution for Looped Qwen3.8-27B (v3.1)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vllm_rlt.core.loop_types import LoopLayout

if TYPE_CHECKING:
    from vllm.config import ModelConfig

LOOPED_QWEN_ARCH = "LoopedQwen3_5ForCausalLM"
DEFAULT_NUM_PASSES = 3
MAX_NUM_PASSES = 8
DEFAULT_CORE_START = 24
DEFAULT_CORE_END = 40
DEFAULT_T_MAX = 4
_V31_RELPATH = "v3.1/ckpt_200.safetensors"
_ZERO_INIT_SENTINEL = "zero"
_OVERRIDES_CACHE_ATTR = "_rlt_looped_qwen_overrides"
_CONFIG_CACHE_ATTR = "_rlt_looped_qwen_config"


@dataclass(slots=True)
class LoopedQwen3_5Config:
    """Adapter and loop execution parameters for Looped Qwen3.8-27B v3.1."""

    ckpt_path: str | None = None
    num_passes: int = DEFAULT_NUM_PASSES
    core_start: int = DEFAULT_CORE_START
    core_end: int = DEFAULT_CORE_END
    mixer_rank: int = 128
    entry_rank: int = 128
    lora_alpha: float = 32.0
    coda_lora_layers: int = 12
    t_max: int | None = DEFAULT_T_MAX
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
    if ckpt_spec is None:
        return None
    if not isinstance(ckpt_spec, str):
        raise ValueError(f"Looped Qwen ckpt_path must be a string path or None, got {ckpt_spec!r}")
    raw = ckpt_spec.strip()
    if not raw or raw.lower() == _ZERO_INIT_SENTINEL:
        return None
    candidate = Path(raw).expanduser()
    if candidate.is_file():
        return str(candidate.absolute())
    if candidate.is_dir():
        nested = candidate / _V31_RELPATH
        if nested.is_file():
            return str(nested.absolute())
        raise FileNotFoundError(
            f"No Looped Qwen v3.1 adapter checkpoint found in directory {candidate}; "
            f"expected {_V31_RELPATH!r}"
        )
    raise FileNotFoundError(
        f"Looped Qwen v3.1 adapter checkpoint not found at {candidate!s}. "
        "Pass an existing local `.safetensors` file or adapter directory via "
        '`--hf-overrides \'{"looped_qwen":{"ckpt_path":...}}\'` or `config.json`.'
    )


def _normalize_loop_fields(source: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize ``T_max`` to ``t_max`` within a single configuration source."""
    normalized = dict(source)
    if "T_max" in normalized:
        t_max = normalized.pop("T_max")
        normalized.setdefault("t_max", t_max)
    return normalized


def _read_config_json_top_looped_qwen(model_config: Any) -> dict[str, Any]:
    """Read top-level ``looped_qwen`` from a local file, directory, or HF cache."""
    config_source = getattr(model_config, "hf_config_path", None) or getattr(
        model_config, "model", None
    )
    if not isinstance(config_source, (str, Path)) or not str(config_source).strip():
        return {}
    source_str = str(config_source).strip()
    candidate = Path(source_str).expanduser()
    if candidate.is_file():
        config_file: Path | None = candidate
    else:
        from vllm.transformers_utils.repo_utils import try_get_local_file

        revision = getattr(model_config, "_hf_config_revision", None) or getattr(
            model_config, "revision", None
        )
        model_arg: str | Path = candidate if candidate.exists() else source_str
        resolved = try_get_local_file(
            model=model_arg,
            file_name="config.json",
            revision=revision,
        )
        config_file = resolved if isinstance(resolved, Path) else None
    if config_file is None:
        return {}
    try:
        raw_json = json.loads(config_file.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw_json, Mapping):
        return {}
    top = raw_json.get("looped_qwen")
    return dict(top) if isinstance(top, Mapping) else {}


def _read_model_overrides(model_config: Any) -> dict[str, Any]:
    """Merge ``config.json`` and ``--hf-overrides`` per field with normalized keys.

    vLLM recursively merges ``text_config``, so ``hf_text_config.looped_qwen``
    already contains nested values. Only top-level ``looped_qwen`` is replaced
    wholesale by dict overrides; we recover just that section when needed and
    apply explicit overrides last. Merged overrides are cached on ``model_config``
    so ``LoopLayout.from_model_config()`` and model initialization share them.
    """
    cached = getattr(model_config, _OVERRIDES_CACHE_ATTR, None)
    if isinstance(cached, dict):
        return cached

    hf_overrides = getattr(model_config, "hf_overrides", None)
    dict_override_top = (
        hf_overrides.get("looped_qwen") if isinstance(hf_overrides, Mapping) else None
    )
    dict_override_text = (
        hf_overrides["text_config"].get("looped_qwen")
        if isinstance(hf_overrides, Mapping)
        and isinstance(hf_overrides.get("text_config"), Mapping)
        else None
    )
    text_looped = getattr(getattr(model_config, "hf_text_config", None), "looped_qwen", None)
    hf_looped = getattr(getattr(model_config, "hf_config", None), "looped_qwen", None)

    sources: list[Mapping[str, Any]] = []
    if isinstance(text_looped, Mapping):
        sources.append(text_looped)
    if isinstance(dict_override_top, Mapping):
        base_top = _read_config_json_top_looped_qwen(model_config)
        if base_top:
            sources.append(base_top)
    elif isinstance(hf_looped, Mapping):
        sources.append(hf_looped)
    if isinstance(dict_override_text, Mapping):
        sources.append(dict_override_text)
    if isinstance(dict_override_top, Mapping):
        sources.append(dict_override_top)

    merged: dict[str, Any] = {}
    for source in sources:
        merged.update(_normalize_loop_fields(source))
    try:
        setattr(model_config, _OVERRIDES_CACHE_ATTR, merged)
    except (AttributeError, TypeError):
        pass
    return merged


def _parse_int_field(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Looped Qwen {name} must be an integer, got {value!r}")
    return value


def _resolve_num_passes_from_overrides(model_overrides: Mapping[str, Any]) -> int:
    if "num_passes" in model_overrides:
        num_passes = _parse_int_field("num_passes", model_overrides["num_passes"])
    else:
        num_passes = DEFAULT_NUM_PASSES
    if not (1 <= num_passes <= MAX_NUM_PASSES):
        raise ValueError(
            f"Looped Qwen num_passes must be in [1, {MAX_NUM_PASSES}], got {num_passes}"
        )
    return num_passes


def resolve_looped_qwen_num_passes(model_config: Any) -> int:
    """Resolve the configured maximum recurrent pass count ``1 <= T <= 8``."""
    return _resolve_num_passes_from_overrides(_read_model_overrides(model_config))


def looped_qwen35_layout(model_config: ModelConfig) -> LoopLayout:
    passes = resolve_looped_qwen_num_passes(model_config)
    return LoopLayout(
        num_loops=passes,
        has_prelude=True,
        has_coda=True,
        variable_depth=passes > 1,
    )


def resolve_looped_qwen_config(model_config: Any) -> LoopedQwen3_5Config:
    """Build a validated ``LoopedQwen3_5Config`` from ``ModelConfig`` and v3.1 JSON."""
    cached_cfg = getattr(model_config, _CONFIG_CACHE_ATTR, None)
    if isinstance(cached_cfg, LoopedQwen3_5Config):
        return replace(cached_cfg)

    model_overrides = _read_model_overrides(model_config)
    raw_ckpt_val = model_overrides.get("ckpt_path")
    if raw_ckpt_val is not None and not isinstance(raw_ckpt_val, str):
        raise ValueError(
            f"Looped Qwen ckpt_path must be a string path or None, got {raw_ckpt_val!r}"
        )
    raw_ckpt = raw_ckpt_val.strip() if isinstance(raw_ckpt_val, str) else None
    explicit_zero = bool(raw_ckpt and raw_ckpt.lower() == _ZERO_INIT_SENTINEL)
    ckpt_path = resolve_local_adapter_checkpoint(raw_ckpt)

    num_passes = _resolve_num_passes_from_overrides(model_overrides)
    if num_passes > 1 and ckpt_path is None and not explicit_zero:
        raise ValueError(
            "Looped Qwen with num_passes > 1 requires a local v3.1 adapter checkpoint via "
            '`--hf-overrides \'{"looped_qwen":{"ckpt_path":...}}\'` or `config.json`; '
            f'pass "{_ZERO_INIT_SENTINEL}" explicitly only for zero-initialized testing.'
        )

    adapter_metadata: dict[str, Any] = {}
    if ckpt_path is not None:
        meta_path = Path(ckpt_path).with_suffix(".json")
        if meta_path.is_file():
            adapter_metadata = json.loads(meta_path.read_text())

    # Apply precedence once: top-level adapter metadata < nested loop_config < model overrides.
    loop_config: dict[str, Any] = _normalize_loop_fields(
        {k: v for k, v in adapter_metadata.items() if k != "loop_config"}
    )
    nested_loop_config = adapter_metadata.get("loop_config")
    if isinstance(nested_loop_config, Mapping):
        loop_config.update(_normalize_loop_fields(nested_loop_config))
    loop_config.update({k: v for k, v in model_overrides.items() if k != "ckpt_path"})

    mode = str(loop_config.get("mode", "gated_workspace"))
    if mode != "gated_workspace":
        raise ValueError(f"Only v3.1 'gated_workspace' adapter mode is supported, got {mode!r}")
    if loop_config.get("per_pass_conditioning", True) is False:
        raise ValueError(
            "Only v3.1 checkpoints with per_pass_conditioning=True are supported; "
            "got per_pass_conditioning=False"
        )

    num_layers = model_config.hf_text_config.num_hidden_layers
    core_start = _parse_int_field("core_start", loop_config.get("core_start", DEFAULT_CORE_START))
    core_end = _parse_int_field("core_end", loop_config.get("core_end", DEFAULT_CORE_END))
    if not (0 <= core_start < core_end < num_layers):
        raise ValueError(
            f"Invalid core span [{core_start}, {core_end}) for model with {num_layers} layers; "
            "v3.1 requires a non-empty Coda (core_end < num_hidden_layers)"
        )

    if "loop_cd_omega" in loop_config:
        cd_omega = float(loop_config["loop_cd_omega"])
    else:
        cd_omega = 0.15 if num_passes >= 3 else 0.0
    if not math.isfinite(cd_omega):
        raise ValueError(f"loop_cd_omega must be finite, got {cd_omega!r}")

    raw_t_max = loop_config.get("t_max", DEFAULT_T_MAX)
    t_max = _parse_int_field("t_max", raw_t_max) if raw_t_max is not None else None

    resolved = LoopedQwen3_5Config(
        ckpt_path=ckpt_path,
        num_passes=num_passes,
        core_start=core_start,
        core_end=core_end,
        mixer_rank=int(loop_config.get("mixer_rank", 128)),
        entry_rank=int(loop_config.get("entry_rank", 128)),
        lora_alpha=float(loop_config.get("lora_alpha", 32.0)),
        coda_lora_layers=int(loop_config.get("coda_lora_layers", 12)),
        t_max=t_max,
        loop_cd_omega=cd_omega,
        allow_zero_init=explicit_zero,
    )
    try:
        setattr(model_config, _CONFIG_CACHE_ATTR, resolved)
    except (AttributeError, TypeError):
        pass
    return replace(resolved)
