"""vLLM general plugin entry point."""

from __future__ import annotations

_LOOPED_QWEN4_MODELS: tuple[tuple[str, str, str, str], ...] = (
    (
        "LoopedQwen4ExpForCausalLM",
        "vllm_rlt.models.looped_qwen4:LoopedQwen4ExpForCausalLM",
        "Qwen4ExpForCausalLM",
        "Qwen4MoeForCausalLM",
    ),
    (
        "LoopedQwen4ExpForConditionalGeneration",
        "vllm_rlt.models.looped_qwen4:LoopedQwen4ExpForConditionalGeneration",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",
    ),
    (
        "LoopedQwen4MoeForCausalLM",
        "vllm_rlt.models.looped_qwen4:LoopedQwen4ExpForCausalLM",
        "Qwen4MoeForCausalLM",
        "Qwen4ExpForCausalLM",
    ),
    (
        "LoopedQwen4MoeForConditionalGeneration",
        "vllm_rlt.models.looped_qwen4:LoopedQwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",
        "Qwen4ExpForConditionalGeneration",
    ),
)


def _register_qwen4_model_configs() -> None:
    """Register Qwen4Exp hybrid-cache and Mamba-dtype config hooks for looped aliases."""
    try:
        from vllm.model_executor.models import config as model_cfg
    except ImportError:
        return

    cfg_map = getattr(model_cfg, "MODELS_CONFIG_MAP", None)
    if not isinstance(cfg_map, dict):
        return

    register_cfg = getattr(model_cfg, "register_model_config", None)
    fallback_cfg = next(
        (
            cfg_map[ref]
            for ref in (
                "Qwen4ExpForCausalLM",
                "Qwen4ExpForConditionalGeneration",
                "Qwen4MoeForCausalLM",
                "Qwen4MoeForConditionalGeneration",
            )
            if ref in cfg_map
        ),
        None,
    )
    for arch, _, primary_ref, secondary_ref in _LOOPED_QWEN4_MODELS:
        cfg_cls = cfg_map.get(primary_ref) or cfg_map.get(secondary_ref) or fallback_cfg
        if cfg_cls is None:
            continue
        if callable(register_cfg):
            register_cfg(arch, cfg_cls)
        else:
            cfg_map[arch] = cfg_cls


def _register_qwen4_engram_fields() -> None:
    """Register PLE n-gram layer fields so EngramConfig recognizes looped Qwen4 aliases."""
    try:
        from vllm.config import engram as engram_cfg
    except ImportError:
        return

    ngram_fields = getattr(engram_cfg, "_NGRAM_LAYER_FIELDS", None)
    if not isinstance(ngram_fields, dict):
        return

    ple_field = (
        ngram_fields.get("Qwen4MoeForCausalLM")
        or ngram_fields.get("Qwen4ExpForCausalLM")
        or ngram_fields.get("Qwen4MoeForConditionalGeneration")
        or ngram_fields.get("Qwen4ExpForConditionalGeneration")
        or "ple_layer_ids"
    )
    for arch, _, _, _ in _LOOPED_QWEN4_MODELS:
        ngram_fields[arch] = ple_field


def register() -> None:
    from transformers import AutoConfig
    from vllm.model_executor.models import ModelRegistry

    from vllm_rlt.compat.ascend_patch import patch_ascend_additional_config
    from vllm_rlt.compat.request_patch import replace_request_class
    from vllm_rlt.models.arloop.config import ARLoopConfig
    from vllm_rlt.models.ouro_config import OuroConfig

    patch_ascend_additional_config()
    replace_request_class()
    AutoConfig.register("arloop", ARLoopConfig, exist_ok=True)
    AutoConfig.register("ouro", OuroConfig, exist_ok=True)
    ModelRegistry.register_model(
        "Inkling2LoopForConditionalGeneration",
        "vllm_rlt.models.inkling2.model:LoopInklingForConditionalGeneration",
    )
    ModelRegistry.register_model("OuroForCausalLM", "vllm_rlt.models.ouro:LoopOuroForCausalLM")
    ModelRegistry.register_model("DoryForCausalLM", "vllm_rlt.models.dory:LoopDoryForCausalLM")
    ModelRegistry.register_model(
        "LoopedQwen3_5ForCausalLM",
        "vllm_rlt.models.looped_qwen35.model:LoopQwen3_5ForCausalLM",
    )
    ModelRegistry.register_model(
        "ARLoopForCausalLM",
        "vllm_rlt.models.arloop.model:LoopARLoopForCausalLM",
    )
    for arch, target, _, _ in _LOOPED_QWEN4_MODELS:
        ModelRegistry.register_model(arch, target)
    _register_qwen4_model_configs()
    _register_qwen4_engram_fields()
