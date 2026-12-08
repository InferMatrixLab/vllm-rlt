"""Compatibility hooks for running vLLM-RLT alongside vLLM-Ascend."""

from __future__ import annotations

import importlib.util
import sys
from functools import wraps
from types import ModuleType
from typing import Any


def patch_ascend_additional_config() -> None:
    """Strip ``rlt_*`` keys while vLLM-Ascend validates ``additional_config``.

    ``AscendConfig`` uses ``extra="forbid"`` and rejects unknown keys in
    ``vllm_config.additional_config``. Temporarily removing ``rlt_*`` keys
    during ``init_ascend_config`` preserves them on ``vllm_config`` for the
    RLT scheduler and runner without duplicating Ascend validation logic.
    """
    try:
        import vllm_ascend.ascend_config as ascend_config_mod
    except ModuleNotFoundError:
        return

    original = ascend_config_mod.init_ascend_config
    if getattr(original, "_rlt_patched", False):
        return

    @wraps(original)
    def wrapped_init_ascend_config(vllm_config: Any, *args: Any, **kwargs: Any) -> Any:
        additional_config = getattr(vllm_config, "additional_config", None)
        if not isinstance(additional_config, dict):
            return original(vllm_config, *args, **kwargs)
        rlt_keys = {
            k: additional_config.pop(k) for k in tuple(additional_config) if k.startswith("rlt_")
        }
        try:
            return original(vllm_config, *args, **kwargs)
        finally:
            if rlt_keys:
                additional_config.update(rlt_keys)

    wrapped_init_ascend_config._rlt_patched = True  # type: ignore[attr-defined]
    ascend_config_mod.init_ascend_config = wrapped_init_ascend_config

    for module in tuple(sys.modules.values()):
        if isinstance(module, ModuleType) and module.__name__.startswith("vllm_ascend"):
            namespace = vars(module)
            for name, value in tuple(namespace.items()):
                if value is original:
                    namespace[name] = wrapped_init_ascend_config


def register_platform_compat() -> None:
    """Ensure Ascend config validation ignores ``rlt_*`` keys in spawned processes.

    ``vllm_ascend`` is a ``vllm.platform_plugins`` entry point whose
    ``patch_engine_core`` hook calls ``init_ascend_config(vllm_config)`` in
    spawned ``EngineCore`` subprocesses before ``load_general_plugins()`` runs
    ``vllm_rlt.plugin:register``. Returning ``None`` leaves vLLM's platform
    selection unchanged and is a no-op when ``vllm_ascend`` is not installed.
    """
    if importlib.util.find_spec("vllm_ascend") is None:
        return None
    patch_ascend_additional_config()
    return None
