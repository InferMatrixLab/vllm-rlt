"""CPU contracts for Looped Qwen4Exp, using the pinned upstream model skeleton."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import sys
from dataclasses import replace
from enum import IntEnum, auto
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import safetensors.torch as st_torch
import torch
from torch import nn

from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.models.loop_kv_scales import propagate_loop_pass_kv_scales
from vllm_rlt.models.looped_qwen4 import LOOPED_QWEN4_MODELS
from vllm_rlt.models.looped_qwen4 import config as looped_qwen4_config
from vllm_rlt.models.looped_qwen4.config import (
    is_looped_qwen4_model_config,
    resolve_adapter_checkpoint,
    resolve_looped_qwen4_num_passes,
    resolve_looped_qwen_config,
)
from vllm_rlt.models.looped_qwen4.layers import (
    HCPreFoldedCrossPassMixer,
    HCPreFoldedWorkspaceEntry,
    LoopedCodaState,
    LoopedCoreState,
    SlicedLoRALinear,
    _clamp_slot,
    fold_lora_pair,
    outlier_guarded_loopcd_hidden,
    zero_loop_modules,
)
from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch, loop_execution


def _make_qwen4_vllm_config(*, looped_qwen, **kwargs):
    text = SimpleNamespace(model_type="qwen4_exp_text", looped_qwen=looped_qwen, **kwargs)
    return SimpleNamespace(model_config=SimpleNamespace(hf_text_config=text, hf_config=text))


def test_loop_layout_from_model_config_qwen4(tmp_path: Path):
    cfg = _make_qwen4_vllm_config(looped_qwen={"num_passes": 4}).model_config
    assert is_looped_qwen4_model_config(cfg) is True
    assert LoopLayout.from_model_config(cfg) == LoopLayout(4, True, True, False)
    assert LoopLayout.from_model_config(cfg).self_speculation is False

    ckpt_file = tmp_path / "ckpt_best_alesha_v3.safetensors"
    ckpt_file.write_bytes(b"")
    (tmp_path / "ckpt_best_alesha_v3.json").write_text(
        json.dumps({"loop_config": {"num_passes": 5}}), encoding="utf-8"
    )
    cfg_json = _make_qwen4_vllm_config(looped_qwen={"ckpt_path": str(ckpt_file)}).model_config
    assert is_looped_qwen4_model_config(cfg_json) is True
    assert LoopLayout.from_model_config(cfg_json) == LoopLayout(5, True, True, False)

    cfg_default = _make_qwen4_vllm_config(looped_qwen={}).model_config
    assert is_looped_qwen4_model_config(cfg_default) is True
    assert LoopLayout.from_model_config(cfg_default) == LoopLayout(3, True, True, False)

    cfg_hf_fallback = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="qwen4_exp_text", looped_qwen=None),
        hf_config=SimpleNamespace(looped_qwen={"num_passes": 2}),
    )
    assert is_looped_qwen4_model_config(cfg_hf_fallback) is True
    assert LoopLayout.from_model_config(cfg_hf_fallback) == LoopLayout(2, True, True, False)

    cfg_arch_override = _make_qwen4_vllm_config(
        looped_qwen=None, architectures=["LoopedQwen4MoeForCausalLM"]
    ).model_config
    assert is_looped_qwen4_model_config(cfg_arch_override) is True
    assert LoopLayout.from_model_config(cfg_arch_override) == LoopLayout(3, True, True, False)

    cfg_single_arch = _make_qwen4_vllm_config(looped_qwen=None).model_config
    cfg_single_arch.architecture = "LoopedQwen4ExpForConditionalGeneration"
    assert is_looped_qwen4_model_config(cfg_single_arch) is True
    assert LoopLayout.from_model_config(cfg_single_arch) == LoopLayout(3, True, True, False)

    cfg_plain = _make_qwen4_vllm_config(
        looped_qwen=None, architectures=["Qwen4ExpForCausalLM"]
    ).model_config
    assert is_looped_qwen4_model_config(cfg_plain) is False
    with pytest.raises(ValueError, match="qwen4_exp_text"):
        LoopLayout.from_model_config(cfg_plain)

    cfg_other_type = SimpleNamespace(
        hf_text_config=SimpleNamespace(
            model_type="llama",
            looped_qwen={"num_passes": 4},
            architectures=["LoopedQwen4MoeForCausalLM"],
        ),
        hf_config=SimpleNamespace(looped_qwen={"num_passes": 4}),
    )
    assert is_looped_qwen4_model_config(cfg_other_type) is False


def test_resolve_qwen4_geometry_and_sibling_json(tmp_path: Path):
    # Default 40-layer Qwen4-35B-A3B layout comes from config.py without caller kwargs.
    cfg_defaults = resolve_looped_qwen_config(
        _make_qwen4_vllm_config(
            num_hidden_layers=40, looped_qwen={"ckpt_path": "zero"}
        ).model_config
    )
    assert (
        cfg_defaults.core_start,
        cfg_defaults.core_end,
        cfg_defaults.coda_lora_layers,
    ) == (12, 28, 8)
    assert cfg_defaults.allow_zero_init is True

    ckpt_path = tmp_path / "alesha_v3.safetensors"
    ckpt_path.write_bytes(b"")
    (tmp_path / "alesha_v3.json").write_text(
        json.dumps(
            {
                "loop_config": {
                    "num_passes": 4,
                    "core_start": 1,
                    "core_end": 3,
                    "coda_lora_layers": 1,
                    "loop_cd_omega": 0.15,
                    "riccati_rho_guard": 0.58,
                }
            }
        ),
        encoding="utf-8",
    )
    cfg_with_json = resolve_looped_qwen_config(
        _make_qwen4_vllm_config(
            num_hidden_layers=40,
            looped_qwen={"ckpt_path": str(ckpt_path), "coda_lora_layers": 6},
        ).model_config
    )
    assert cfg_with_json.ckpt_path == str(ckpt_path.resolve())
    assert cfg_with_json.num_passes == 4
    assert cfg_with_json.core_start == 1
    assert cfg_with_json.core_end == 3
    assert cfg_with_json.coda_lora_layers == 6
    assert cfg_with_json.loop_cd_omega == pytest.approx(0.15)
    assert cfg_with_json.riccati_rho_guard == pytest.approx(0.58)


def test_resolve_qwen4_merges_partial_overrides(tmp_path: Path):
    # hf_config and hf_text_config partial settings must merge per field.
    ckpt_path = tmp_path / "adapter.safetensors"
    ckpt_path.write_bytes(b"")
    partial_cfg = SimpleNamespace(
        hf_config=SimpleNamespace(looped_qwen={"ckpt_path": str(ckpt_path)}),
        hf_text_config=SimpleNamespace(model_type="qwen4_exp_text", looped_qwen={"num_passes": 3}),
    )
    resolved = resolve_looped_qwen_config(partial_cfg)
    assert resolved.ckpt_path == str(ckpt_path.resolve())
    assert resolved.num_passes == 3
    assert LoopLayout.from_model_config(partial_cfg).num_loops == 3

    # --hf-overrides merges per field over config.json without dropping omitted fields.
    model_dir = tmp_path / "qwen4_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "looped_qwen": {
                    "ckpt_path": str(ckpt_path),
                    "num_passes": 4,
                    "loop_cd_ref": "first",
                },
            }
        ),
        encoding="utf-8",
    )
    override_cfg = SimpleNamespace(
        model=str(model_dir),
        hf_config=SimpleNamespace(looped_qwen={"loop_cd_omega": 0.0}),
        hf_text_config=SimpleNamespace(model_type="qwen4_moe_text", looped_qwen=None),
        hf_overrides={"looped_qwen": {"loop_cd_omega": 0.0}},
    )
    resolved_override = resolve_looped_qwen_config(override_cfg)
    assert resolved_override.ckpt_path == str(ckpt_path.resolve())
    assert resolved_override.num_passes == 4
    assert resolved_override.loop_cd_ref == "first"
    assert resolved_override.loop_cd_omega == pytest.approx(0.0)


def test_resolve_qwen4_t_max_precedence(tmp_path: Path):
    # Precedence: top-level metadata < nested loop_config < model overrides.
    ckpt_meta = tmp_path / "meta.safetensors"
    ckpt_meta.write_bytes(b"")
    (tmp_path / "meta.json").write_text(
        json.dumps({"T_max": 3, "loop_config": {"num_passes": 4}}),
        encoding="utf-8",
    )
    cfg_top_fallback = resolve_looped_qwen_config(
        _make_qwen4_vllm_config(looped_qwen={"ckpt_path": str(ckpt_meta)}).model_config
    )
    assert cfg_top_fallback.t_max == 3
    assert cfg_top_fallback.effective_max_slot() == 1
    assert _clamp_slot(2, 3, cfg_top_fallback.effective_max_slot()) == 1

    (tmp_path / "meta.json").write_text(
        json.dumps({"T_max": 3, "loop_config": {"num_passes": 4, "T_max": 5}}),
        encoding="utf-8",
    )
    cfg_nested = resolve_looped_qwen_config(
        _make_qwen4_vllm_config(looped_qwen={"ckpt_path": str(ckpt_meta)}).model_config
    )
    assert cfg_nested.t_max == 5
    assert cfg_nested.effective_max_slot() == 3

    cfg_override = resolve_looped_qwen_config(
        _make_qwen4_vllm_config(looped_qwen={"ckpt_path": str(ckpt_meta), "t_max": 6}).model_config
    )
    assert cfg_override.t_max == 6
    assert cfg_override.effective_max_slot() == 4

    # Within a single source, lowercase t_max takes precedence over T_max.
    cfg_single = resolve_looped_qwen_config(
        _make_qwen4_vllm_config(
            looped_qwen={"ckpt_path": "zero", "num_passes": 4, "T_max": 3, "t_max": 5}
        ).model_config
    )
    assert cfg_single.t_max == 5


def _stub_missing_torchvision(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub torchvision when CPU CI omits it so text-only Qwen4Exp imports succeed."""
    if importlib.util.find_spec("torchvision") is not None:
        return

    class _InterpolationMode(IntEnum):
        NEAREST = auto()
        LANCZOS = auto()
        BILINEAR = auto()
        BICUBIC = auto()
        BOX = auto()
        HAMMING = auto()
        NEAREST_EXACT = auto()

    def _stub_mod(name: str, *, is_pkg: bool = False) -> ModuleType:
        mod = ModuleType(name)
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=is_pkg)
        if is_pkg:
            mod.__path__ = []
        return mod

    tv = _stub_mod("torchvision", is_pkg=True)
    tv.__dict__["__version__"] = "0.0.0"
    tv_io = _stub_mod("torchvision.io")
    tv_t = _stub_mod("torchvision.transforms", is_pkg=True)
    tv_tf = _stub_mod("torchvision.transforms.functional")
    tv_v2 = _stub_mod("torchvision.transforms.v2", is_pkg=True)
    tv_v2_f = _stub_mod("torchvision.transforms.v2.functional")

    tv_t.InterpolationMode = _InterpolationMode  # type: ignore[attr-defined]
    tv_tf.pil_to_tensor = lambda *a, **k: None  # type: ignore[attr-defined]
    tv_v2.InterpolationMode = _InterpolationMode  # type: ignore[attr-defined]
    tv_v2.functional = tv_v2_f  # type: ignore[attr-defined]
    tv_t.functional = tv_tf  # type: ignore[attr-defined]
    tv_t.v2 = tv_v2  # type: ignore[attr-defined]
    tv.io = tv_io  # type: ignore[attr-defined]
    tv.transforms = tv_t  # type: ignore[attr-defined]

    for mod in (tv, tv_io, tv_t, tv_tf, tv_v2, tv_v2_f):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)


def test_real_vllm_qwen4_exp_registration_and_class_hierarchy(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip(
        "vllm",
        reason="vllm is not installed locally; run in the vllm==0.35.0rc0 CPU test environment",
    )
    _stub_missing_torchvision(monkeypatch)
    sys.modules.pop("vllm_rlt.models.looped_qwen4.model", None)
    sys.modules.pop("vllm_rlt.compat.request_patch", None)
    from vllm.model_executor.models import ModelRegistry
    from vllm.models.qwen4_exp import Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration

    from vllm_rlt import plugin
    from vllm_rlt.models.looped_qwen4.model import (
        LoopedQwen4ExpForCausalLM,
        LoopedQwen4ExpForConditionalGeneration,
    )

    plugin.register()
    assert looped_qwen4_config.LOOPED_QWEN4_MODELS is LOOPED_QWEN4_MODELS
    for arch in LOOPED_QWEN4_MODELS:
        assert arch in ModelRegistry.get_supported_archs()
    assert issubclass(LoopedQwen4ExpForCausalLM, Qwen4ExpForCausalLM)
    assert issubclass(LoopedQwen4ExpForConditionalGeneration, Qwen4ExpForConditionalGeneration)
    assert LoopedQwen4ExpForCausalLM.rlt_loop_ops is True
    assert LoopedQwen4ExpForConditionalGeneration.rlt_loop_ops is True


def test_plugin_registers_qwen4_engram_and_model_config_contracts(monkeypatch):
    from types import ModuleType

    from vllm_rlt import plugin
    from vllm_rlt.models import looped_qwen4

    registered_models: dict[str, str] = {}
    config_calls: list[tuple[str, object]] = []
    qwen4_cfg_cls = type("Qwen4ExpForConditionalGenerationConfig", (), {})
    ngram_fields: dict[str, str] = {
        "Qwen4ExpForCausalLM": "ple_layer_ids",
        "Qwen4ExpForConditionalGeneration": "ple_layer_ids",
    }

    class _FakeModelRegistry:
        @staticmethod
        def register_model(arch: str, target: str) -> None:
            registered_models[arch] = target

    def _register_model_config(arch: str, cfg_cls: object) -> None:
        config_calls.append((arch, cfg_cls))

    vllm_mod = ModuleType("vllm")
    vllm_me = ModuleType("vllm.model_executor")
    vllm_models = ModuleType("vllm.model_executor.models")
    vllm_models_cfg = ModuleType("vllm.model_executor.models.config")
    vllm_cfg = ModuleType("vllm.config")
    vllm_engram = ModuleType("vllm.config.engram")
    compat_patch = ModuleType("vllm_rlt.compat.request_patch")

    vllm_models.ModelRegistry = _FakeModelRegistry
    vllm_models_cfg.Qwen4ExpForConditionalGenerationConfig = qwen4_cfg_cls
    vllm_models_cfg.register_model_config = _register_model_config
    vllm_engram._NGRAM_LAYER_FIELDS = ngram_fields
    compat_patch.replace_request_class = lambda: None

    vllm_mod.model_executor = vllm_me
    vllm_me.models = vllm_models
    vllm_models.config = vllm_models_cfg
    vllm_mod.config = vllm_cfg
    vllm_cfg.engram = vllm_engram

    for name, mod in (
        ("vllm", vllm_mod),
        ("vllm.model_executor", vllm_me),
        ("vllm.model_executor.models", vllm_models),
        ("vllm.model_executor.models.config", vllm_models_cfg),
        ("vllm.config", vllm_cfg),
        ("vllm.config.engram", vllm_engram),
        ("vllm_rlt.compat.request_patch", compat_patch),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    calls: list[str] = []
    orig_register = looped_qwen4.register_looped_qwen4

    def _wrapped_register() -> None:
        calls.append("register_looped_qwen4")
        orig_register()

    monkeypatch.setattr(looped_qwen4, "register_looped_qwen4", _wrapped_register)

    plugin.register()
    plugin.register()

    assert calls == ["register_looped_qwen4", "register_looped_qwen4"]
    assert looped_qwen4_config.LOOPED_QWEN4_MODELS is LOOPED_QWEN4_MODELS
    for arch, target in LOOPED_QWEN4_MODELS.items():
        assert registered_models[arch] == target
        assert ngram_fields[arch] == "ple_layer_ids"
    assert config_calls == [(arch, qwen4_cfg_cls) for arch in LOOPED_QWEN4_MODELS] * 2


@pytest.mark.parametrize(
    "arch",
    [
        "LoopedQwen4ExpForCausalLM",
        "LoopedQwen4ExpForConditionalGeneration",
        "LoopedQwen4MoeForCausalLM",
        "LoopedQwen4MoeForConditionalGeneration",
    ],
)
def test_real_vllm_qwen4_engram_and_cache_config_contract(arch):
    pytest.importorskip(
        "vllm",
        reason="vllm is not installed locally; run in the vllm==0.35.0rc0 CPU test environment",
    )
    from vllm.config import EngramConfig, VllmConfig
    from vllm.config.engram import _NGRAM_LAYER_FIELDS, model_has_engram_layers
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        Qwen4ExpForConditionalGenerationConfig,
    )

    from vllm_rlt import plugin

    plugin.register()
    assert MODELS_CONFIG_MAP[arch] is Qwen4ExpForConditionalGenerationConfig
    assert _NGRAM_LAYER_FIELDS[arch] == "ple_layer_ids"

    text_cfg = SimpleNamespace(
        ple_layer_ids=[1, 2],
        hc_count=4,
        mamba_ssm_dtype="float32",
    )
    model_cfg = SimpleNamespace(
        architecture=arch,
        hf_text_config=text_cfg,
        config_updated=False,
        is_hybrid=False,
        convert_type="none",
    )
    assert model_has_engram_layers(model_cfg) is True
    engram_cfg = EngramConfig()
    assert engram_cfg.cpu_offload is True
    engram_cfg.verify_model_config(model_cfg)

    empty_ple_cfg = SimpleNamespace(
        architecture=arch,
        hf_text_config=SimpleNamespace(ple_layer_ids=[]),
    )
    assert model_has_engram_layers(empty_ple_cfg) is False
    with pytest.raises(ValueError, match="EngramConfig requires"):
        engram_cfg.verify_model_config(empty_ple_cfg)

    fake_vllm_cfg = SimpleNamespace(
        model_config=model_cfg,
        cache_config=SimpleNamespace(mamba_ssm_cache_dtype="auto"),
        parallel_config=SimpleNamespace(
            use_sequence_parallel_moe=False,
            pipeline_parallel_size=1,
            enable_dbo=False,
            ubatch_size=1,
            use_ubatching=False,
            data_parallel_size=1,
            enable_elastic_ep=False,
            tensor_parallel_size=1,
        ),
        speculative_config=None,
        engram_config=None,
    )
    VllmConfig.try_verify_and_update_config(fake_vllm_cfg)
    assert fake_vllm_cfg.cache_config.mamba_ssm_cache_dtype == "float32"

    VllmConfig._resolve_and_verify_engram_config(fake_vllm_cfg)
    assert isinstance(fake_vllm_cfg.engram_config, EngramConfig)
    assert fake_vllm_cfg.engram_config.cpu_offload is True


@pytest.fixture
def make_model(monkeypatch):
    pytest.importorskip("vllm", reason="requires the vllm==0.35.0rc0 CPU environment")
    _stub_missing_torchvision(monkeypatch)
    sys.modules.pop("vllm_rlt.models.looped_qwen4.model", None)
    from transformers import Qwen4ExpTextConfig
    from vllm.config import CompilationConfig, DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.models.qwen4_exp.nvidia import hyperconnection as q4_hc
    from vllm.models.qwen4_exp.nvidia import model as q4_nv

    from vllm_rlt.models.looped_qwen4.model import LoopedQwen4ExpForCausalLM

    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(
        parallel_state,
        "_PP",
        SimpleNamespace(world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True),
    )

    def _cpu_grouped_gemma_rmsnorm(
        x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
    ) -> torch.Tensor:
        d = x.shape[-1] // num_groups
        xg = x.float().reshape(x.shape[0], num_groups, d)
        rrms = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)
        w = (
            weight.float().reshape(1, num_groups, d)
            if weight.numel() == x.shape[-1]
            else weight.float().reshape(1, 1, d)
        )
        return (xg * rrms * (1.0 + w)).reshape(x.shape).to(x.dtype)

    def _cpu_hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
        xf = x.float() / hc_count
        return (xf * torch.sigmoid(xf)).to(x.dtype)

    def _cpu_hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
        d = gate.shape[-1] // hc_count
        xg = x.float().reshape(x.shape[0], hc_count, d)
        gg = gate.float().reshape(gate.shape[0], hc_count, d)
        return (torch.sigmoid(gg) * xg).mean(dim=1).to(x.dtype)

    def _cpu_hc_combine(
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection_logits: torch.Tensor | None,
        hc_count: int,
    ) -> torch.Tensor:
        d = residual.shape[-1] // hc_count
        res = residual.float().reshape(residual.shape[0], hc_count, d)
        blk = block_output.float().unsqueeze(1)
        if injection_logits is not None:
            blk = blk * (2.0 * torch.sigmoid(injection_logits.float() / hc_count)).unsqueeze(-1)
        return (res + blk).reshape(residual.shape).to(residual.dtype)

    def _cpu_hc_combine_norm(
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection_logits: torch.Tensor | None,
        norm_weight: torch.Tensor,
        eps: float,
        hc_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = _cpu_hc_combine(residual, block_output, injection_logits, hc_count)
        return out, _cpu_grouped_gemma_rmsnorm(out, norm_weight, eps, hc_count)

    monkeypatch.setattr(q4_hc, "grouped_gemma_rmsnorm", _cpu_grouped_gemma_rmsnorm)
    monkeypatch.setattr(q4_hc, "hc_silu", _cpu_hc_silu)
    monkeypatch.setattr(q4_hc, "hc_gate_mix", _cpu_hc_gate_mix)
    monkeypatch.setattr(q4_hc, "hc_combine", _cpu_hc_combine)
    monkeypatch.setattr(q4_hc, "hc_combine_norm", _cpu_hc_combine_norm)

    # Avoid allocating 512x40-layer MoE/GDN kernels on CPU by substituting lightweight
    # pure-PyTorch leaves while still executing real Qwen4ExpModel & GatedResidual.
    class _CpuLinearAttnStub(nn.Module):
        def __init__(self, config, *, vllm_config, prefix="", **kwargs):
            super().__init__()
            self.prefix = prefix
            key_dim = config.linear_num_key_heads * config.linear_key_head_dim
            val_dim = config.linear_num_value_heads * config.linear_value_head_dim
            self.in_proj_qkvz = nn.Linear(config.hidden_size, 2 * key_dim + 2 * val_dim, bias=False)
            self.in_proj_ba = nn.Linear(
                config.hidden_size, config.linear_num_value_heads * 2, bias=False
            )
            self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            self.conv1d = nn.Conv1d(config.hidden_size, config.hidden_size, kernel_size=1)
            self.A_log = nn.Parameter(torch.zeros(config.linear_num_value_heads))
            self.dt_bias = nn.Parameter(torch.zeros(config.linear_num_value_heads))
            self.norm = nn.LayerNorm(config.hidden_size)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            qkvz = self.in_proj_qkvz(hidden_states)[..., : hidden_states.shape[-1]]
            ba = self.in_proj_ba(hidden_states).sum(-1, keepdim=True)
            return self.out_proj(qkvz + ba)

    class _CpuFullAttnStub(nn.Module):
        def __init__(self, config, *, prefix="", **kwargs):
            super().__init__()
            self.prefix = prefix
            q_dim = config.num_attention_heads * config.head_dim * 2
            kv_dim = config.num_key_value_heads * config.head_dim
            self.qkv_proj = nn.Linear(config.hidden_size, q_dim + 2 * kv_dim, bias=False)
            self.qkv_proj.output_sizes = [q_dim, kv_dim, kv_dim]
            self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
            self.rotary_emb = nn.Identity()
            self.attn = SimpleNamespace(prefix=f"{prefix}.attn")

        def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
            return self.o_proj(self.qkv_proj(hidden_states)[..., : hidden_states.shape[-1]])

    class _SharedExpert(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.gate_up_proj = nn.Linear(
                cfg.hidden_size, 2 * cfg.shared_expert_intermediate_size, bias=False
            )
            self.down_proj = nn.Linear(
                cfg.shared_expert_intermediate_size, cfg.hidden_size, bias=False
            )
            self.expert_gate = nn.Identity()
            self.act_fn = nn.SiLU()

        def forward(self, x):
            gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
            return self.down_proj(self.act_fn(gate) * up)

    class _CpuMoeStub(nn.Module):
        def __init__(self, *, vllm_config, prefix="", **kwargs):
            super().__init__()
            cfg = vllm_config.model_config.hf_text_config
            self.n_shared_experts = 1
            self.n_logical_experts = cfg.num_experts
            self.n_physical_experts = cfg.num_experts
            self.n_local_physical_experts = cfg.num_experts
            self.n_routed_experts = cfg.num_experts
            self.n_redundant_experts = 0
            self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
            self.experts = SimpleNamespace(
                layer_name=f"{prefix}.experts",
                routed_experts=nn.Parameter(
                    torch.randn(cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size) * 0.02
                ),
                gate=self.gate,
            )
            self.shared_expert_gate = nn.Linear(cfg.hidden_size, 1, bias=False)
            self.shared_expert = _SharedExpert(cfg)

        def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
            return self.shared_expert(x) * torch.sigmoid(self.gate(x).mean(-1, keepdim=True))

    monkeypatch.setattr(q4_nv, "QwenGatedDeltaNetAttention", _CpuLinearAttnStub)
    monkeypatch.setattr(q4_nv, "Qwen3NextAttention", _CpuFullAttnStub)
    monkeypatch.setattr(q4_nv, "Qwen4ExpSparseMoeBlock", _CpuMoeStub)
    monkeypatch.setattr(q4_nv, "enable_qwen4_exp_low_latency_gemm", lambda *a, **k: None)

    def make_model(*, ple_layer_ids=(), **loop_config):
        text_cfg = Qwen4ExpTextConfig(
            vocab_size=32,
            eos_token_id=0,
            hidden_size=16,
            hc_count=4,
            hc_lowrank=8,
            intermediate_size=16,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            num_hidden_layers=4,
            num_experts=4,
            num_experts_per_tok=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            linear_num_key_heads=2,
            linear_key_head_dim=4,
            linear_num_value_heads=2,
            linear_value_head_dim=4,
            layer_types=[
                "linear_attention",
                "linear_attention",
                "indexed_attention",
                "linear_attention",
            ],
            ple_layer_ids=list(ple_layer_ids),
            rms_norm_eps=1e-6,
        )
        text_cfg.looped_qwen = {
            "num_passes": 3,
            "core_start": 1,
            "core_end": 3,
            "coda_lora_layers": 1,
            "mixer_rank": 4,
            "entry_rank": 4,
            **loop_config,
        }

        vc = VllmConfig(
            device_config=DeviceConfig(device="cpu"),
            compilation_config=CompilationConfig(mode=0, custom_ops=["none"]),
        )
        vc.model_config = SimpleNamespace(
            hf_config=text_cfg,
            hf_text_config=text_cfg,
            dtype=torch.float32,
            head_dtype=None,
        )
        vc.scheduler_config = SimpleNamespace(max_num_batched_tokens=32)

        with set_current_vllm_config(vc):
            lm = LoopedQwen4ExpForCausalLM(vllm_config=vc, prefix="")

        lm = lm.float()
        with torch.no_grad():
            for param in lm.parameters():
                param.normal_(std=0.02)
        for module in lm.modules():
            method = getattr(module, "quant_method", None)
            if isinstance(method, QuantizeMethodBase):
                method.process_weights_after_loading(module)
        return lm

    return make_model


def _write_qwen4_test_adapter_ckpt(
    ckpt_path: Path,
    *,
    hidden: int = 16,
    hc_count: int = 4,
    se_inter: int = 16,
    num_experts: int = 4,
    rank: int = 4,
):
    hc_hidden = hidden * hc_count
    key_dim = 2 * 4
    val_dim = 2 * 4
    qkv_dim = 2 * key_dim + val_dim
    num_v_heads = 2
    q_dim = 2 * 8 * 2

    tensors: dict[str, torch.Tensor] = {
        "workspace_entry.norm_s.weight": torch.ones(hc_hidden, dtype=torch.float32),
        "workspace_entry.norm_a.weight": torch.ones(hc_hidden, dtype=torch.float32),
        "workspace_entry.entry_a": 0.05 * torch.randn(rank, 2 * hc_hidden),
        "workspace_entry.entry_b": 0.05 * torch.randn(hc_hidden, rank),
        "workspace_entry.g_state_base": 0.1 * torch.ones(hc_hidden),
        "workspace_entry.g_mix_base": 0.1 * torch.ones(hc_hidden),
        "workspace_entry.g_state_pass": torch.zeros(4, hc_hidden),
        "workspace_entry.g_state_rem": torch.zeros(4, hc_hidden),
        "workspace_entry.g_mix_pass": torch.zeros(4, hc_hidden),
        "workspace_entry.g_mix_rem": torch.zeros(4, hc_hidden),
    }

    def _add_lora(prefix: str, in_dim: int, out_dim: int) -> None:
        tensors[f"{prefix}.lora_a"] = 0.05 * torch.randn(rank, in_dim)
        tensors[f"{prefix}.lora_b"] = 0.05 * torch.randn(out_dim, rank)
        tensors[f"{prefix}.pass_delta"] = torch.zeros(4, rank)
        tensors[f"{prefix}.rem_delta"] = torch.zeros(4, rank)

    for step_idx, layer_type in ((0, "linear_attention"), (1, "indexed_attention")):
        pfx = f"core_steps.{step_idx}.mixer"
        tensors[f"{pfx}.norm.weight"] = torch.ones(hc_hidden)
        tensors[f"{pfx}.mix_a"] = 0.05 * torch.randn(rank, hc_hidden)
        tensors[f"{pfx}.mix_b"] = 0.05 * torch.randn(hc_hidden, rank)
        tensors[f"{pfx}.gamma"] = 0.1 * torch.ones(hc_hidden)
        tensors[f"{pfx}.delta_kappa"] = 0.05 * torch.ones(hc_hidden)
        for name in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
            tensors[f"{pfx}.{name}"] = torch.zeros(4, hc_hidden)
        if layer_type == "linear_attention":
            _add_lora(f"core_steps.{step_idx}.layer.linear_attn.in_proj_qkv", hidden, qkv_dim)
            _add_lora(f"core_steps.{step_idx}.layer.linear_attn.in_proj_b", hidden, num_v_heads)
            _add_lora(f"core_steps.{step_idx}.layer.linear_attn.in_proj_a", hidden, num_v_heads)
            _add_lora(f"core_steps.{step_idx}.layer.linear_attn.out_proj", hidden, hidden)
        else:
            _add_lora(f"core_steps.{step_idx}.layer.self_attn.q_proj", hidden, q_dim)
            _add_lora(f"core_steps.{step_idx}.layer.self_attn.o_proj", hidden, hidden)
        _add_lora(f"core_steps.{step_idx}.layer.mlp.gate", hidden, num_experts)
        _add_lora(f"core_steps.{step_idx}.layer.mlp.shared_expert.up_proj", hidden, se_inter)
        _add_lora(f"core_steps.{step_idx}.layer.mlp.shared_expert.down_proj", se_inter, hidden)

    _add_lora("coda.0.mlp.shared_expert.up_proj", hidden, se_inter)
    _add_lora("coda.0.mlp.shared_expert.down_proj", se_inter, hidden)

    st_torch.save_file(tensors, str(ckpt_path))
    ckpt_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "loop_config": {
                    "num_passes": 3,
                    "core_start": 1,
                    "core_end": 3,
                    "coda_lora_layers": 1,
                    "mixer_rank": rank,
                    "entry_rank": rank,
                    "lora_rank": rank,
                    "lora_alpha": 8.0,
                    "loop_cd_omega": 0.15,
                }
            }
        ),
        encoding="utf-8",
    )


def test_upstream_layers_share_weights_but_own_cache_prefixes(make_model):
    lm = make_model(ckpt_path="zero")
    model = lm.model
    for i, lid in enumerate((1, 2)):
        base = model.layers[lid]
        for pass_layers in model.loop_pass_layers:
            extra = pass_layers[i]
            assert type(extra) is type(base)
            assert extra.attn_hyper_connection is base.attn_hyper_connection
            assert extra.mlp.experts is not base.mlp.experts
            assert extra.mlp.experts.routed_experts is base.mlp.experts.routed_experts
            assert extra.mlp.shared_expert.gate_up_proj is base.mlp.shared_expert.gate_up_proj
            attr = "linear_attn" if base.layer_type == "linear_attention" else "self_attn"
            assert getattr(extra, attr) is not getattr(base, attr)
        prefixes = [getattr(layer[i], attr).prefix for layer in model.loop_pass_layers]
        prefixes.append(getattr(base, attr).prefix)
        assert len(set(prefixes)) == len(prefixes)
    model.load_loop_adapters()
    assert torch.count_nonzero(model.workspace_entries[0].gs_eff) == 0


def test_multimodal_weight_loader_delegates_to_looped_backbone(make_model, tmp_path):
    ckpt = tmp_path / "adapter.safetensors"
    _write_qwen4_test_adapter_ckpt(ckpt)
    lm = make_model(ckpt_path=str(ckpt))
    from vllm_rlt.models.looped_qwen4.model import LoopedQwen4ExpForConditionalGeneration

    # Exercise the inherited loader without allocating an unrelated vision tower.
    wrapper = LoopedQwen4ExpForConditionalGeneration.__new__(LoopedQwen4ExpForConditionalGeneration)
    nn.Module.__init__(wrapper)
    wrapper.language_model = lm
    wrapper.language_model_only = True
    weight = torch.randn(lm.config.vocab_size, lm.config.hidden_size)
    loaded = wrapper.load_weights(iter([("lm_head.weight", weight)]))
    assert "language_model.lm_head.weight" in loaded
    torch.testing.assert_close(lm.lm_head.weight[: lm.config.vocab_size], weight)
    assert lm.model._loop_adapters_loaded
    assert torch.count_nonzero(lm.model.workspace_entries[0].gs_eff) > 0


@pytest.mark.parametrize("visual_prefix", ["visual.", "model.visual."])
def test_text_loader_skips_multimodal_checkpoint_weights(make_model, visual_prefix):
    lm = make_model(num_passes=1)
    weight = torch.randn(lm.config.vocab_size, lm.config.hidden_size)
    loaded = lm.load_weights(
        iter(
            [
                (f"{visual_prefix}patch_embed.proj.weight", torch.zeros(1)),
                ("lm_head.weight", weight),
                (f"{visual_prefix}blocks.0.attn.qkv.weight", torch.zeros(1)),
                ("mtp.layers.0.weight", torch.zeros(1)),
            ]
        )
    )
    assert loaded == {"lm_head.weight"}
    torch.testing.assert_close(lm.lm_head.weight[: lm.config.vocab_size], weight)
    with pytest.raises(ValueError, match="unexpected"):
        lm.load_weights(iter([("model.unexpected.weight", torch.zeros(1))]))


@pytest.mark.parametrize("num_passes", [1, 3])
def test_qwen4_steps_match_eager_with_adapters(make_model, tmp_path, num_passes):
    ckpt = tmp_path / "adapter.safetensors"
    _write_qwen4_test_adapter_ckpt(ckpt)
    lm = make_model(ckpt_path=str(ckpt), num_passes=num_passes)
    lm.model.load_loop_adapters()
    if num_passes > 1:
        assert isinstance(
            lm.model.loop_pass_layers[0][0].linear_attn.in_proj_qkvz, SlicedLoRALinear
        )
        assert isinstance(lm.model.loop_pass_layers[0][1].self_attn.qkv_proj, SlicedLoRALinear)
        assert torch.count_nonzero(lm.model.workspace_entries[0].gs_eff) > 0
    ids = torch.tensor([1, 4, 2, 6, 3])
    positions = torch.tensor([0, 1, 2, 0, 1])
    spans = (LoopSpan("a", 0, 3, 0, prefill=True), LoopSpan("b", 0, 2, 0, prefill=True))
    states = {}
    with torch.no_grad():
        ref = lm(ids, positions)
        for op, depth in [
            (LoopOp.PRELUDE, 0),
            *[(LoopOp.CORE, d) for d in range(num_passes)],
            (LoopOp.CODA, num_passes),
        ]:
            current = tuple(replace(span, depth=depth) for span in spans)
            token = loop_execution.set(LoopExecution(op, current, states, {}))
            try:
                actual = lm(ids if op is LoopOp.PRELUDE else None, positions)
            finally:
                loop_execution.reset(token)
    torch.testing.assert_close(actual, ref)
    assert torch.isfinite(actual).all()
    assert states == {"a": {}, "b": {}}


@pytest.mark.parametrize(
    "missing",
    [
        "workspace_entry.g_state_pass",
        "core_steps.0.mixer.gamma",
        "core_steps.0.mixer.delta_kappa",
        "core_steps.0.mixer.norm.weight",
        "core_steps.0.layer.linear_attn.in_proj_qkv.lora_b",
        "core_steps.0.layer.linear_attn.in_proj_qkv.rem_delta",
    ],
)
def test_incomplete_checkpoint_keeps_live_adapters(make_model, tmp_path, missing):
    ckpt = tmp_path / "adapter.safetensors"
    _write_qwen4_test_adapter_ckpt(ckpt)
    lm = make_model(ckpt_path=str(ckpt), delta_rms_match=True)
    lm.model.load_loop_adapters()
    before = {name: buf.clone() for name, buf in lm.model.named_buffers()}
    before_slots = [mx.has_mixer_slot for p in lm.model.cross_pass_mixers for mx in p]
    before_rms_mx = [mx.delta_rms_match for p in lm.model.cross_pass_mixers for mx in p]
    before_rms_we = [we.delta_rms_match for we in lm.model.workspace_entries]
    ids = torch.tensor([1, 4, 2])
    positions = torch.tensor([0, 1, 2])
    with torch.no_grad():
        ref_out = lm(ids, positions).clone()

    tensors = st_torch.load_file(ckpt)
    tensors.pop(missing)
    bad = tmp_path / "bad.safetensors"
    st_torch.save_file(tensors, bad)
    with pytest.raises(KeyError, match=missing):
        lm.model.load_loop_adapters(str(bad))
    for name, buf in lm.model.named_buffers():
        torch.testing.assert_close(buf, before[name])
    assert [mx.has_mixer_slot for p in lm.model.cross_pass_mixers for mx in p] == before_slots
    assert [mx.delta_rms_match for p in lm.model.cross_pass_mixers for mx in p] == before_rms_mx
    assert [we.delta_rms_match for we in lm.model.workspace_entries] == before_rms_we
    with torch.no_grad():
        torch.testing.assert_close(lm(ids, positions), ref_out)


def test_reload_cannot_change_allocated_topology(make_model, tmp_path):
    ckpt = tmp_path / "adapter.safetensors"
    _write_qwen4_test_adapter_ckpt(ckpt)
    lm = make_model(ckpt_path=str(ckpt))
    lm.model.load_loop_adapters()
    ckpt.with_suffix(".json").write_text(json.dumps({"num_passes": 4}))
    with pytest.raises(ValueError, match="cannot change num_passes"):
        lm.model.load_loop_adapters(str(ckpt))
    assert lm.loop_cfg.num_passes == 3


@pytest.mark.parametrize("missing", ["lora_a", "lora_b", "pass_delta", "rem_delta"])
def test_fold_lora_rejects_missing_parameters(missing):
    tensors = {
        "proj.lora_a": torch.ones(2, 4),
        "proj.lora_b": torch.ones(6, 2),
        "proj.pass_delta": torch.zeros(2, 2),
        "proj.rem_delta": torch.zeros(2, 2),
    }
    tensors.pop(f"proj.{missing}")
    with pytest.raises(KeyError, match=f"proj.{missing}"):
        fold_lora_pair(tensors, "proj", lora_alpha=2, pass_indices=(0, 1))


def test_folded_lora_matches_unfused_equation():
    torch.manual_seed(7)
    tensors = {
        "proj.lora_a": torch.randn(2, 4),
        "proj.lora_b": torch.randn(6, 2),
        "proj.pass_delta": torch.randn(2, 2),
        "proj.rem_delta": torch.randn(2, 2),
    }
    pair = fold_lora_pair(tensors, "proj", lora_alpha=4, pass_indices=(0, 1), dtype=torch.float32)
    assert pair is not None
    a, b = pair
    base = nn.Linear(4, 6, bias=False)
    wrapped = SlicedLoRALinear(base, [(0, 6, a, b)])
    x = torch.randn(3, 4)
    gate = 1 + tensors["proj.pass_delta"][0] + tensors["proj.rem_delta"][1]
    expected = base(x) + ((x @ tensors["proj.lora_a"].T) * gate) @ tensors["proj.lora_b"].T * 2
    torch.testing.assert_close(wrapped(x), expected)


def test_required_hc_checkpoint_keys():
    entry = HCPreFoldedWorkspaceEntry(4, 2, 2)
    with pytest.raises(KeyError, match="workspace_entry.g_state_base"):
        entry.stage_from_ckpt({}, p_idx=0, rem_idx=1, per_pass=True)


def test_absent_mixer_step_is_identity():
    # Released checkpoints only carry mixers for loop_config.mixer_layers.
    mixer = HCPreFoldedCrossPassMixer(4, 2, 2)
    assert mixer.has_mixer_slot is False
    staged = mixer.stage_from_ckpt({}, step_idx=0, p_idx=0, rem_idx=1, per_pass=True)
    assert staged is None
    mixer.commit_staged(staged, dev=torch.device("cpu"))
    assert mixer.has_mixer_slot is False
    x, m_prev = torch.randn(3, 8), torch.randn(3, 8)
    torch.testing.assert_close(mixer(x, m_prev), x)


def test_mixer_slot_commits_atomically_and_resets():
    mixer = HCPreFoldedCrossPassMixer(4, 2, 2)
    hc_hidden = 8
    tensors = {
        "core_steps.0.mixer.norm.weight": torch.ones(hc_hidden),
        "core_steps.0.mixer.mix_a": torch.ones(2, hc_hidden),
        "core_steps.0.mixer.mix_b": torch.ones(hc_hidden, 2),
        "core_steps.0.mixer.gamma": torch.ones(hc_hidden),
        "core_steps.0.mixer.delta_kappa": torch.full((hc_hidden,), 0.5),
    }
    staged = mixer.stage_from_ckpt(tensors, step_idx=0, p_idx=0, rem_idx=1, per_pass=False)
    assert staged is not None
    assert mixer.has_mixer_slot is False
    mixer.commit_staged(staged, dev=torch.device("cpu"))
    assert mixer.has_mixer_slot is True

    # Staging an absent mixer does not mutate the live slot until commit.
    absent = mixer.stage_from_ckpt({}, step_idx=0, p_idx=0, rem_idx=1, per_pass=False)
    assert absent is None
    assert mixer.has_mixer_slot is True
    mix_a_before = mixer.mix_a_t.clone()
    mixer.commit_staged(absent, dev=torch.device("cpu"))
    assert mixer.has_mixer_slot is False
    torch.testing.assert_close(mixer.mix_a_t, mix_a_before)
    x, m_prev = torch.randn(3, hc_hidden), torch.randn(3, hc_hidden)
    torch.testing.assert_close(mixer(x, m_prev), x)

    mixer.commit_staged(staged, dev=torch.device("cpu"))
    assert mixer.has_mixer_slot is True
    zero_loop_modules([], [[mixer]], [], [])
    assert mixer.has_mixer_slot is False


def test_sparse_mixer_preserves_fused_hc_until_active_slot(make_model, tmp_path):
    ckpt = tmp_path / "sparse_mixer.safetensors"
    _write_qwen4_test_adapter_ckpt(ckpt)
    tensors = st_torch.load_file(ckpt)
    for key in [k for k in tensors if k.startswith("core_steps.0.mixer.")]:
        tensors.pop(key)
    st_torch.save_file(tensors, ckpt)

    lm = make_model(ckpt_path=str(ckpt), num_passes=3)
    lm.model.load_loop_adapters()
    assert lm.model.cross_pass_mixers[0][0].has_mixer_slot is False
    assert lm.model.cross_pass_mixers[0][1].has_mixer_slot is True

    seen_prev_bo: dict[int, bool] = {}
    for idx, layer in enumerate(lm.model.loop_pass_layers[0]):
        orig_fwd = layer.forward

        def _wrap(orig=orig_fwd, layer_i=idx, **kw):
            seen_prev_bo[layer_i] = kw.get("prev_block_output") is not None
            return orig(**kw)

        layer.forward = _wrap  # type: ignore[method-assign]

    lm.model.cross_pass_mixers[0][1].has_mixer_slot = False
    ids = torch.tensor([1, 4, 2])
    positions = torch.tensor([0, 1, 2])
    with torch.no_grad():
        lm(ids, positions)
    assert seen_prev_bo == {0: False, 1: True}

    seen_prev_bo.clear()
    lm.model.cross_pass_mixers[0][1].has_mixer_slot = True
    with torch.no_grad():
        lm(ids, positions)
    assert seen_prev_bo == {0: False, 1: False}


@pytest.mark.parametrize("control_t1", [False, True])
def test_scheduler_and_model_share_config_precedence(tmp_path, monkeypatch, control_t1):
    ckpt = tmp_path / "env.safetensors"
    ckpt.write_bytes(b"")
    ckpt.with_suffix(".json").write_text(json.dumps({"num_passes": 2}))
    # Removed VLLM_LOOPED_* env vars must be ignored.
    for name, value in {
        "VLLM_LOOPED_CKPT": str(ckpt),
        "VLLM_LOOPED_NUM_PASSES": "5",
        "VLLM_LOOPED_CONTROL_T1": "1",
        "VLLM_LOOPED_CD_OMEGA": "0.9",
        "VLLM_LOOPED_CD_REF": "first",
        "VLLM_LOOPED_T_MAX": "7",
        "VLLM_LOOPED_FP32_LORA": "1",
        "VLLM_LOOPED_CLAMP_PASS_IDX": "1",
        "VLLM_LOOPED_CD_RMS_MATCH": "0",
        "VLLM_LOOPED_CD_THINKING": "0",
    }.items():
        monkeypatch.setenv(name, value)

    model_cfg = _make_qwen4_vllm_config(
        looped_qwen={"ckpt_path": "zero", "num_passes": 4, "control_t1": control_t1}
    ).model_config
    expected = 1 if control_t1 else 4
    assert resolve_looped_qwen4_num_passes(model_cfg) == expected
    resolved = resolve_looped_qwen_config(model_cfg)
    assert resolved.num_passes == expected
    assert resolved.ckpt_path is None
    assert resolved.allow_zero_init is True
    assert resolved.control_t1 is control_t1
    assert resolved.loop_cd_omega == pytest.approx(0.0)
    assert resolved.loop_cd_ref == "prev"
    assert resolved.t_max is None
    assert resolved.fp32_lora_eval is False
    assert resolved.clamp_pass_idx is None
    assert resolved.loop_cd_rms_match is True
    assert resolved.loop_cd_thinking is True
    assert LoopLayout.from_model_config(model_cfg).num_loops == expected

    cfg_meta = _make_qwen4_vllm_config(
        looped_qwen={"ckpt_path": str(ckpt), "control_t1": control_t1}
    ).model_config
    expected_meta = 1 if control_t1 else 2
    assert resolve_looped_qwen4_num_passes(cfg_meta) == expected_meta
    assert resolve_looped_qwen_config(cfg_meta).num_passes == expected_meta
    assert LoopLayout.from_model_config(cfg_meta).num_loops == expected_meta


def test_single_pass_control_attaches_core_lora(make_model, tmp_path):
    ckpt = tmp_path / "adapter.safetensors"
    _write_qwen4_test_adapter_ckpt(ckpt)
    lm = make_model(ckpt_path=str(ckpt), control_t1=True)
    lm.model.load_loop_adapters()
    assert lm.loop_cfg.num_passes == 1
    assert len(lm.model.loop_pass_layers) == 0
    assert isinstance(lm.model.layers[1].linear_attn.in_proj_qkvz, SlicedLoRALinear)
    assert isinstance(lm.model.layers[2].self_attn.qkv_proj, SlicedLoRALinear)


@pytest.mark.parametrize(
    "config, message",
    [
        ({"num_passes": 0}, "num_passes must be positive"),
        ({"core_start": 3, "core_end": 1}, "Invalid core slice"),
        ({"mode": "unknown"}, "Unsupported loop mode"),
        ({"ple_layer_ids": [2]}, "must precede core_start"),
    ],
)
def test_invalid_loop_geometry_fails_before_extra_layers(make_model, config, message):
    with pytest.raises(ValueError, match=message):
        make_model(ckpt_path="zero", **config)


@pytest.mark.parametrize(
    "additional_config",
    [
        {"rlt_self_speculation": True},
        {"rlt_self_speculation": True, "rlt_speculative_tokens": 2},
    ],
)
def test_qwen4_rejects_self_speculation(additional_config):
    pytest.importorskip("vllm", reason="requires the vllm==0.35.0rc0 CPU environment")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup

    from vllm_rlt.core.scheduler import LoopScheduler

    text_cfg = SimpleNamespace(
        model_type="qwen4_moe_text",
        architectures=["LoopedQwen4MoeForCausalLM"],
        vocab_size=32,
        num_hidden_layers=40,
    )
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_seqs=4,
            max_num_batched_tokens=64,
            async_scheduling=False,
            policy="fcfs",
            long_prefill_token_threshold=0,
        ),
        model_config=SimpleNamespace(
            hf_config=text_cfg,
            hf_text_config=text_cfg,
            architecture="LoopedQwen4MoeForCausalLM",
            max_model_len=128,
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        kv_transfer_config=None,
        lora_config=None,
        speculative_config=None,
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE,
            decode_cudagraph_capture_request_sizes=(),
            prefill_cudagraph_capture_token_sizes=(),
            max_cudagraph_capture_size=0,
            max_decode_cudagraph_capture_tokens=None,
        ),
        additional_config=additional_config,
    )
    spec = AttentionSpec(block_size=4, num_kv_heads=1, head_size=64, dtype=torch.float16)
    groups = [KVCacheGroup.from_layers({"test": FullAttentionManager.layer_config(spec)})]
    with pytest.raises(ValueError, match=r"^This model does not support RLT self-speculation\.$"):
        LoopScheduler(config, KVCacheConfig(64, [], groups), None, 4, 4)


def test_checkpoint_sentinel_and_malformed_metadata_errors(tmp_path: Path):
    assert resolve_adapter_checkpoint(None) is None
    assert resolve_adapter_checkpoint("") is None
    assert resolve_adapter_checkpoint("zero") is None
    assert resolve_adapter_checkpoint("ZERO") is None
    for alias in ("none", "off", "false", "0"):
        assert resolve_adapter_checkpoint(alias) == alias

    ckpt = tmp_path / "adapter.safetensors"
    ckpt.write_bytes(b"")
    cfg = _make_qwen4_vllm_config(looped_qwen={"ckpt_path": str(ckpt)}).model_config
    # Missing sibling metadata file falls back cleanly to defaults.
    assert resolve_looped_qwen_config(cfg).num_passes == 3

    meta_path = ckpt.with_suffix(".json")
    meta_path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed adapter metadata JSON"):
        resolve_looped_qwen_config(cfg)

    meta_path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ValueError, match="Expected JSON object"):
        resolve_looped_qwen_config(cfg)

    meta_path.write_text(json.dumps({"loop_config": [1, 2]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Expected 'loop_config'"):
        resolve_looped_qwen_config(cfg)


@pytest.mark.parametrize(
    "bad_cfg, match",
    [
        ({"loop_cd_omega": float("nan")}, "loop_cd_omega must be finite"),
        ({"loop_cd_omega": float("inf")}, "loop_cd_omega must be finite"),
        ({"riccati_rho_guard": -0.1}, "riccati_rho_guard must be 0 or in"),
        ({"riccati_rho_guard": 0.7}, "riccati_rho_guard must be 0 or in"),
        ({"riccati_rho_guard": float("nan")}, "riccati_rho_guard must be 0 or in"),
    ],
)
def test_config_validates_loopcd_and_riccati_bounds(bad_cfg, match):
    cfg = _make_qwen4_vllm_config(
        looped_qwen={"ckpt_path": "zero", "num_passes": 3, **bad_cfg}
    ).model_config
    with pytest.raises(ValueError, match=match):
        resolve_looped_qwen_config(cfg)


def test_lora_single_validation_and_single_reset_counts(make_model, tmp_path, monkeypatch):
    ckpt = tmp_path / "adapter.safetensors"
    _write_qwen4_test_adapter_ckpt(ckpt)
    lm = make_model(ckpt_path=str(ckpt), num_passes=3)

    counts = {"base_val": 0, "slice_val": 0, "zero": 0}
    orig_base_val = SlicedLoRALinear.validate_base_slices
    orig_slice_val = SlicedLoRALinear.validate_slices
    orig_zero = SlicedLoRALinear.zero_slices_

    def _count_base(base, slices):
        counts["base_val"] += 1
        return orig_base_val(base, slices)

    def _count_slice(self, slices, *, allow_partial=False):
        counts["slice_val"] += 1
        return orig_slice_val(self, slices, allow_partial=allow_partial)

    def _count_zero(self):
        counts["zero"] += 1
        return orig_zero(self)

    monkeypatch.setattr(SlicedLoRALinear, "validate_base_slices", staticmethod(_count_base))
    monkeypatch.setattr(SlicedLoRALinear, "validate_slices", _count_slice)
    monkeypatch.setattr(SlicedLoRALinear, "zero_slices_", _count_zero)

    lm.model.load_loop_adapters()
    n_wrappers = sum(1 for m in lm.model.modules() if isinstance(m, SlicedLoRALinear))
    assert n_wrappers > 0
    assert counts == {"base_val": n_wrappers, "slice_val": 0, "zero": 0}

    # Partial reload: drop one slice from a multi-slice projection and verify 1x validate/reset.
    tensors = st_torch.load_file(ckpt)
    for suf in ("lora_a", "lora_b", "pass_delta", "rem_delta"):
        tensors.pop(f"core_steps.0.layer.linear_attn.in_proj_a.{suf}")
    partial_ckpt = tmp_path / "partial.safetensors"
    st_torch.save_file(tensors, partial_ckpt)
    counts.update(base_val=0, slice_val=0, zero=0)
    lm.model.load_loop_adapters(str(partial_ckpt))
    assert counts == {"base_val": 0, "slice_val": n_wrappers, "zero": n_wrappers}

    ba_mod = lm.model.loop_pass_layers[0][0].linear_attn.in_proj_ba
    assert isinstance(ba_mod, SlicedLoRALinear)
    assert torch.count_nonzero(ba_mod.get_buffer("a_t_1")) == 0
    assert torch.count_nonzero(ba_mod.get_buffer("a_t_0")) > 0


def test_zero_init_freezes_topology_via_single_loaded_flag(make_model, tmp_path):
    ckpt = tmp_path / "adapter.safetensors"
    _write_qwen4_test_adapter_ckpt(ckpt)
    lm = make_model(ckpt_path="zero", num_passes=3)
    assert not hasattr(lm.model, "_loras_topology_frozen")
    lm.model.load_loop_adapters()
    assert lm.model._loop_adapters_loaded is True
    with pytest.raises(RuntimeError, match="Cannot attach new SlicedLoRALinear topology"):
        lm.model.load_loop_adapters(str(ckpt))

    lm2 = make_model(ckpt_path=str(ckpt), num_passes=3)
    lm2.model.load_loop_adapters()
    lm2.model.load_loop_adapters("zero")
    assert lm2.loop_cfg.ckpt_path is None
    assert lm2.loop_cfg.allow_zero_init is True
    assert lm2.loop_cfg.loop_cd_omega == pytest.approx(0.0)
    assert lm2.loop_cfg.num_passes == 3
    assert lm2.loop_cfg.control_t1 is False


def test_coda_skips_loopcd_and_extra_cats_when_disabled(make_model, tmp_path, monkeypatch):
    ckpt = tmp_path / "adapter.safetensors"
    _write_qwen4_test_adapter_ckpt(ckpt)
    lm = make_model(ckpt_path=str(ckpt), num_passes=3, loop_cd_omega=0.0)
    lm.model.load_loop_adapters()

    ids = torch.tensor([1, 4, 2, 6, 3])
    positions = torch.tensor([0, 1, 2, 0, 1])
    spans = (LoopSpan("a", 0, 3, 0, prefill=True), LoopSpan("b", 0, 2, 0, prefill=True))
    states: dict[str, dict[int, object]] = {}

    with torch.no_grad():
        ref = lm(ids, positions)
        for op, depth in [
            (LoopOp.PRELUDE, 0),
            (LoopOp.CORE, 0),
            (LoopOp.CORE, 1),
            (LoopOp.CORE, 2),
        ]:
            current = tuple(
                replace(span, depth=depth, last_core=(op is LoopOp.CORE and depth == 2))
                for span in spans
            )
            tok = loop_execution.set(LoopExecution(op, current, states, {}))
            try:
                lm(ids if op is LoopOp.PRELUDE else None, positions)
            finally:
                loop_execution.reset(tok)

        from vllm_rlt.models.looped_qwen4 import model as q4_model

        cat_calls = 0
        orig_cat = q4_model._cat_span_tensors

        def _counting_cat(parts):
            nonlocal cat_calls
            cat_calls += 1
            return orig_cat(parts)

        def _forbid_loopcd(*args, **kwargs):
            raise AssertionError("_apply_loopcd must not run when LoopCD is disabled")

        monkeypatch.setattr(q4_model, "_cat_span_tensors", _counting_cat)
        monkeypatch.setattr(lm.model, "_apply_loopcd", _forbid_loopcd)

        tok = loop_execution.set(
            LoopExecution(LoopOp.CODA, tuple(replace(s, depth=3) for s in spans), states, {})
        )
        try:
            actual = lm(None, positions)
        finally:
            loop_execution.reset(tok)

    assert cat_calls == 1
    torch.testing.assert_close(actual, ref)


def test_loopcd_enabled_concats_only_selected_ref_and_supports_mask(
    make_model, tmp_path, monkeypatch
):
    ckpt = tmp_path / "adapter.safetensors"
    _write_qwen4_test_adapter_ckpt(ckpt)
    lm = make_model(ckpt_path=str(ckpt), num_passes=3, loop_cd_omega=0.15, loop_cd_ref="first")
    lm.model.load_loop_adapters()

    ids = torch.tensor([1, 4, 2, 6, 3])
    positions = torch.tensor([0, 1, 2, 0, 1])
    thinking_mask = torch.tensor([True, False, True, False, True])
    spans = (LoopSpan("a", 0, 3, 0, prefill=True), LoopSpan("b", 0, 2, 0, prefill=True))
    states: dict[str, dict[int, object]] = {}

    with torch.no_grad():
        ref = lm.model(ids, positions, thinking_mask=thinking_mask)
        for op, depth in [
            (LoopOp.PRELUDE, 0),
            (LoopOp.CORE, 0),
            (LoopOp.CORE, 1),
            (LoopOp.CORE, 2),
        ]:
            current = tuple(replace(span, depth=depth) for span in spans)
            tok = loop_execution.set(LoopExecution(op, current, states, {}))
            try:
                lm.model(ids if op is LoopOp.PRELUDE else None, positions)
            finally:
                loop_execution.reset(tok)

        from vllm_rlt.models.looped_qwen4 import model as q4_model

        cat_calls = 0
        orig_cat = q4_model._cat_span_tensors

        def _counting_cat(parts):
            nonlocal cat_calls
            cat_calls += 1
            return orig_cat(parts)

        monkeypatch.setattr(q4_model, "_cat_span_tensors", _counting_cat)
        tok = loop_execution.set(
            LoopExecution(LoopOp.CODA, tuple(replace(s, depth=3) for s in spans), states, {})
        )
        try:
            actual = lm.model(None, positions, thinking_mask=thinking_mask)
        finally:
            loop_execution.reset(tok)

    assert cat_calls == 2
    torch.testing.assert_close(actual, ref)

    # Verify per-token mask preserves unmasked rows unchanged.
    m_prev = torch.randn(4, 16)
    m_ref = torch.randn(4, 16)
    mask = torch.tensor([True, False, True, False])
    out = outlier_guarded_loopcd_hidden(
        m_prev, m_ref, omega=torch.tensor([0.2]), thinking_mask=mask, outlier_rms_thresh=2.0
    )
    torch.testing.assert_close(out[1], m_prev[1])
    torch.testing.assert_close(out[3], m_prev[3])


def test_residual_refine_and_riccati_delta_gating(make_model, tmp_path, monkeypatch):
    ckpt = tmp_path / "rr.safetensors"
    _write_qwen4_test_adapter_ckpt(ckpt)
    tensors = st_torch.load_file(ckpt)
    hc_hidden = 16 * 4
    tensors["residual_gates.0"] = torch.full((hc_hidden,), 0.25)
    tensors["residual_gates.1"] = torch.full((hc_hidden,), 0.50)
    st_torch.save_file(tensors, ckpt)

    lm = make_model(
        ckpt_path=str(ckpt),
        num_passes=4,
        mode="residual_refine",
        riccati_rho_guard=0.55,
        loop_cd_omega=0.15,
    )
    lm.model.load_loop_adapters()
    ids = torch.tensor([1, 4, 2, 6, 3])
    positions = torch.tensor([0, 1, 2, 0, 1])
    spans = (LoopSpan("a", 0, 3, 0, prefill=True), LoopSpan("b", 0, 2, 0, prefill=True))
    states: dict[str, dict[int, object]] = {}

    seen_prev_before: dict[int, bool] = {}
    orig_extra = lm.model._run_extra_pass

    def _record_extra(pass_idx, pos, anchor, m_prev, prev_m_before=None):
        seen_prev_before[pass_idx] = prev_m_before is not None
        return orig_extra(pass_idx, pos, anchor, m_prev, prev_m_before=prev_m_before)

    monkeypatch.setattr(lm.model, "_run_extra_pass", _record_extra)

    with torch.no_grad():
        ref = lm(ids, positions)
        seen_prev_before.clear()
        for op, depth in [
            (LoopOp.PRELUDE, 0),
            (LoopOp.CORE, 0),
            (LoopOp.CORE, 1),
            (LoopOp.CORE, 2),
            (LoopOp.CORE, 3),
            (LoopOp.CODA, 4),
        ]:
            current = tuple(replace(span, depth=depth) for span in spans)
            tok = loop_execution.set(LoopExecution(op, current, states, {}))
            try:
                actual = lm(ids if op is LoopOp.PRELUDE else None, positions)
            finally:
                loop_execution.reset(tok)

    assert seen_prev_before == {1: False, 2: False, 3: True}
    torch.testing.assert_close(actual, ref)

    # When riccati_rho_guard == 0, depth >= 3 must not gather prev_m_before.
    lm_off = make_model(ckpt_path=str(ckpt), num_passes=4, mode="residual_refine")
    lm_off.model.load_loop_adapters()
    seen_off: dict[int, bool] = {}
    orig_extra_off = lm_off.model._run_extra_pass

    def _record_off(pass_idx, pos, anchor, m_prev, prev_m_before=None):
        seen_off[pass_idx] = prev_m_before is not None
        return orig_extra_off(pass_idx, pos, anchor, m_prev, prev_m_before=prev_m_before)

    monkeypatch.setattr(lm_off.model, "_run_extra_pass", _record_off)
    states_off: dict[str, dict[int, object]] = {}
    with torch.no_grad():
        for op, depth in [
            (LoopOp.PRELUDE, 0),
            (LoopOp.CORE, 0),
            (LoopOp.CORE, 1),
            (LoopOp.CORE, 2),
            (LoopOp.CORE, 3),
            (LoopOp.CODA, 4),
        ]:
            current = tuple(replace(span, depth=depth) for span in spans)
            tok = loop_execution.set(LoopExecution(op, current, states_off, {}))
            try:
                lm_off(ids if op is LoopOp.PRELUDE else None, positions)
            finally:
                loop_execution.reset(tok)
    assert seen_off == {1: False, 2: False, 3: False}


def test_shared_kv_scale_propagation_and_fused_qsa_output_sizes(make_model, tmp_path):
    lm = make_model(ckpt_path="zero", num_passes=3)
    base_sa = lm.model.layers[2].self_attn
    base_sa.k_scale = torch.tensor(2.5)
    base_sa._v_scale_float = 1.75
    base_sa.attn.q_scale = torch.tensor(0.5)
    for pass_layers in lm.model.loop_pass_layers:
        dst_sa = pass_layers[1].self_attn
        dst_sa.k_scale = torch.tensor(1.0)
        dst_sa._v_scale_float = 1.0
        dst_sa.attn.q_scale = torch.tensor(1.0)

    copied = propagate_loop_pass_kv_scales(lm.model.layers, lm.model.loop_pass_layers, 1, 3)
    assert copied == 6
    for pass_layers in lm.model.loop_pass_layers:
        dst_sa = pass_layers[1].self_attn
        assert dst_sa.k_scale.item() == pytest.approx(2.5)
        assert dst_sa._v_scale_float == pytest.approx(1.75)
        assert dst_sa.attn.q_scale.item() == pytest.approx(0.5)

    # Fused QSA exposes a 4th indexer slice in qkv_proj.output_sizes; [:3] still yields Q/K/V.
    from vllm_rlt.models.looped_qwen4.model import _plan_qwen4_layer_loras

    q_dim, kv_dim, idx_dim = 32, 8, 12
    fused_qkv = nn.Linear(16, q_dim + 2 * kv_dim + idx_dim, bias=False)
    fused_qkv.output_sizes = [q_dim, kv_dim, kv_dim, idx_dim]
    fake_layer = SimpleNamespace(
        layer_type="indexed_attention",
        self_attn=SimpleNamespace(
            qkv_proj=fused_qkv,
            o_proj=nn.Linear(16, 16, bias=False),
        ),
        mlp=SimpleNamespace(
            gate=nn.Linear(16, 4, bias=False),
            experts=SimpleNamespace(gate=None),
            shared_expert=None,
        ),
    )
    tensors = {
        "p.self_attn.v_proj.lora_a": torch.randn(2, 16),
        "p.self_attn.v_proj.lora_b": torch.randn(kv_dim, 2),
    }
    commits = _plan_qwen4_layer_loras(
        fake_layer,
        tensors,
        key_prefix="p",
        lora_alpha=4.0,
        pass_indices=None,
        fp32_eval=False,
        dtype=torch.float32,
        device=torch.device("cpu"),
        config=lm.config,
    )
    for commit in commits:
        commit()
    assert isinstance(fake_layer.self_attn.qkv_proj, SlicedLoRALinear)
    assert fake_layer.self_attn.qkv_proj._ranges == [(q_dim + kv_dim, q_dim + 2 * kv_dim)]


def test_infer_linear_dims_rejects_unknown_module():
    with pytest.raises(TypeError, match="Unsupported LoRA base module"):
        SlicedLoRALinear(nn.Identity(), [(0, 4, torch.ones(4, 2), torch.ones(2, 4))])


def test_share_layer_handles_optional_qsa_indexer_and_unfused_index_proj(make_model):
    from vllm_rlt.models.looped_qwen4.model import _share_qwen4_layer_base_modules

    lm = make_model(ckpt_path="zero", num_passes=3)
    src = lm.model.layers[2]
    dst = lm.model.loop_pass_layers[0][1]
    src.self_attn.indexer = SimpleNamespace(
        q_layernorm=nn.LayerNorm(8),
        k_layernorm=nn.LayerNorm(8),
        rotary_emb=nn.Identity(),
        index_qk_proj=nn.Linear(16, 8, bias=False),
    )
    dst.self_attn.indexer = SimpleNamespace(
        q_layernorm=nn.LayerNorm(8),
        k_layernorm=nn.LayerNorm(8),
        rotary_emb=nn.Identity(),
        index_qk_proj=nn.Linear(16, 8, bias=False),
    )
    _share_qwen4_layer_base_modules(dst, src)
    assert dst.self_attn.indexer.q_layernorm is src.self_attn.indexer.q_layernorm
    assert dst.self_attn.indexer.index_qk_proj is src.self_attn.indexer.index_qk_proj

    # Fused QSA deletes index_qk_proj on the indexer; sharing still succeeds cleanly.
    del src.self_attn.indexer.index_qk_proj
    del dst.self_attn.indexer.index_qk_proj
    _share_qwen4_layer_base_modules(dst, src)
    assert dst.self_attn.indexer.k_layernorm is src.self_attn.indexer.k_layernorm
    assert not hasattr(dst.self_attn.indexer, "index_qk_proj")


def test_missing_ckpt_rejected_for_multipass_while_zero_and_single_pass_work(make_model):
    for cfg_dict in ({}, {"num_passes": 3}, {"num_passes": 3, "ckpt_path": ""}):
        with pytest.raises(ValueError, match="requires a local adapter checkpoint"):
            resolve_looped_qwen_config(_make_qwen4_vllm_config(looped_qwen=cfg_dict).model_config)

    for bad_ckpt in (False, 0):
        with pytest.raises(ValueError, match="ckpt_path must be a string"):
            resolve_looped_qwen_config(
                _make_qwen4_vllm_config(
                    looped_qwen={"num_passes": 3, "ckpt_path": bad_ckpt}
                ).model_config
            )

    with pytest.raises(ValueError, match="requires a local adapter checkpoint"):
        make_model(num_passes=3)

    # Explicit "zero" is allowed for zero-initialized testing.
    zero_cfg = resolve_looped_qwen_config(
        _make_qwen4_vllm_config(looped_qwen={"num_passes": 3, "ckpt_path": "zero"}).model_config
    )
    assert zero_cfg.ckpt_path is None
    assert zero_cfg.allow_zero_init is True
    lm_zero = make_model(ckpt_path="zero", num_passes=3)
    lm_zero.model.load_loop_adapters()
    assert lm_zero.model._loop_adapters_loaded is True

    # Guard direct load_loop_adapters() against missing allow_zero_init or non-"zero" override.
    lm_zero.model._loop_adapters_loaded = False
    lm_zero.model.loop_cfg.allow_zero_init = False
    with pytest.raises(ValueError, match="requires an adapter checkpoint"):
        lm_zero.model.load_loop_adapters()
    with pytest.raises(ValueError, match='ckpt_override="zero"'):
        lm_zero.model.load_loop_adapters("")

    # Single-pass execution works cleanly without an adapter checkpoint.
    single_cfg = resolve_looped_qwen_config(
        _make_qwen4_vllm_config(looped_qwen={"num_passes": 1}).model_config
    )
    assert single_cfg.num_passes == 1
    assert single_cfg.ckpt_path is None
    assert single_cfg.allow_zero_init is False
    ctrl_cfg = resolve_looped_qwen_config(
        _make_qwen4_vllm_config(looped_qwen={"num_passes": 3, "control_t1": True}).model_config
    )
    assert ctrl_cfg.num_passes == 1
    assert ctrl_cfg.control_t1 is True
    assert ctrl_cfg.ckpt_path is None
    lm_single = make_model(num_passes=1)
    lm_single.model.load_loop_adapters()
    with torch.no_grad():
        out = lm_single(torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]))
    assert out.shape == (3, lm_single.config.hidden_size)
    assert torch.isfinite(out).all()


def test_packed_state_reused_for_32_req_t3_decode_eliminates_clone_and_cat(
    make_model, tmp_path, monkeypatch
):
    ckpt = tmp_path / "adapter.safetensors"
    _write_qwen4_test_adapter_ckpt(ckpt)
    lm = make_model(ckpt_path=str(ckpt), num_passes=3, loop_cd_omega=0.15)
    lm.model.load_loop_adapters()

    num_reqs = 32
    ids = torch.arange(num_reqs, dtype=torch.long) % lm.config.vocab_size
    positions = torch.full((num_reqs,), 7, dtype=torch.long)
    base_spans = tuple(LoopSpan(f"r{i}", 7, 1, 0, prefill=False) for i in range(num_reqs))

    def _run_decode_iter(prepared: PreparedBatch | None) -> tuple[torch.Tensor, int, int, dict]:
        from vllm_rlt.models.looped_qwen4 import model as q4_model

        clone_calls = 0
        cat_calls = 0
        orig_slice = q4_model._slice_span_tensors
        orig_cat = q4_model._cat_span_tensors

        def _counting_slice(tensor, spans):
            nonlocal clone_calls
            if not (len(spans) == 1 and tensor.shape[0] == spans[0].token_count):
                clone_calls += len(spans)
            return orig_slice(tensor, spans)

        def _counting_cat(parts):
            nonlocal cat_calls
            if len(parts) > 1:
                cat_calls += 1
            return orig_cat(parts)

        monkeypatch.setattr(q4_model, "_slice_span_tensors", _counting_slice)
        monkeypatch.setattr(q4_model, "_cat_span_tensors", _counting_cat)

        states: dict[str, dict[int, object]] = {}
        with torch.no_grad():
            for op, depth in [
                (LoopOp.PRELUDE, 0),
                (LoopOp.CORE, 0),
                (LoopOp.CORE, 1),
                (LoopOp.CORE, 2),
                (LoopOp.CODA, 3),
            ]:
                current = tuple(
                    replace(s, depth=depth, last_core=(op is LoopOp.CORE and depth == 2))
                    for s in base_spans
                )
                step = LoopExecution(op, current, states, {})
                step.ordered_spans = current
                step.prepared_batch = prepared
                tok = loop_execution.set(step)
                try:
                    out = lm(ids if op is LoopOp.PRELUDE else None, positions)
                finally:
                    loop_execution.reset(tok)
                if prepared is not None and prepared.keep_model_state:
                    if op is LoopOp.CODA:
                        assert prepared.packed_state is None
                    else:
                        assert prepared.packed_state is not None
        return out, clone_calls, cat_calls, states

    with torch.no_grad():
        eager_ref = lm(ids, positions)

    unpacked_out, unpacked_clones, unpacked_cats, _ = _run_decode_iter(None)
    assert unpacked_clones == 128
    assert unpacked_cats == 7

    prepared = PreparedBatch(
        row_keys=(),
        descriptor=SimpleNamespace(),  # type: ignore[arg-type]
        input_batch=SimpleNamespace(),  # type: ignore[arg-type]
        keep_model_state=True,
    )
    packed_out, packed_clones, packed_cats, packed_states = _run_decode_iter(prepared)
    assert packed_clones == 0
    assert packed_cats == 0
    assert packed_states == {}
    torch.testing.assert_close(packed_out, eager_ref)
    torch.testing.assert_close(packed_out, unpacked_out)

    # keep_model_state=False disables packed reuse cleanly.
    no_keep = PreparedBatch(
        row_keys=(),
        descriptor=SimpleNamespace(),  # type: ignore[arg-type]
        input_batch=SimpleNamespace(),  # type: ignore[arg-type]
        keep_model_state=False,
    )
    no_keep_out, no_keep_clones, no_keep_cats, _ = _run_decode_iter(no_keep)
    assert no_keep.packed_state is None
    assert no_keep_clones == 128
    assert no_keep_cats == 7
    torch.testing.assert_close(no_keep_out, eager_ref)


def test_packed_state_unpacks_on_batch_change_and_independent_core_passes(make_model, tmp_path):
    ckpt = tmp_path / "adapter.safetensors"
    _write_qwen4_test_adapter_ckpt(ckpt)
    lm = make_model(
        ckpt_path=str(ckpt),
        num_passes=4,
        loop_cd_omega=0.15,
        loop_cd_ref="first",
        riccati_rho_guard=0.55,
    )
    lm.model.load_loop_adapters()

    ids = torch.tensor([1, 4, 2, 6, 3])
    positions = torch.tensor([0, 1, 2, 0, 1])
    sp_a = LoopSpan("a", 0, 3, 0, prefill=True)
    sp_b = LoopSpan("b", 0, 2, 0, prefill=True)

    with torch.no_grad():
        ref = lm(ids, positions)

    states: dict[str, dict[int, object]] = {}
    prepared = PreparedBatch(
        row_keys=(),
        descriptor=SimpleNamespace(),  # type: ignore[arg-type]
        input_batch=SimpleNamespace(),  # type: ignore[arg-type]
        keep_model_state=True,
    )

    def _exec(
        op: LoopOp,
        spans: tuple[LoopSpan, ...],
        step_ids: torch.Tensor | None,
        step_pos: torch.Tensor,
        prep: PreparedBatch | None,
    ) -> torch.Tensor:
        step = LoopExecution(op, spans, states, {})
        step.ordered_spans = spans
        step.prepared_batch = prep
        tok = loop_execution.set(step)
        try:
            with torch.no_grad():
                return lm(step_ids, step_pos)
        finally:
            loop_execution.reset(tok)

    # PRELUDE -> CORE(0) -> CORE(1) share the same packed batch.
    _exec(LoopOp.PRELUDE, (sp_a, sp_b), ids, positions, prepared)
    assert prepared.packed_state is not None and states == {}
    _exec(LoopOp.CORE, (replace(sp_a, depth=0), replace(sp_b, depth=0)), None, positions, prepared)
    _exec(LoopOp.CORE, (replace(sp_a, depth=1), replace(sp_b, depth=1)), None, positions, prepared)

    # Batch changes after CORE(1): unpack to per-request state and schedule CORE(2)/CORE(3)
    # independently in reversed request order on a fresh PreparedBatch.
    prepared.unpack_state()
    assert prepared.packed_state is None
    assert isinstance(states["a"][0], LoopedCoreState)
    assert isinstance(states["b"][0], LoopedCoreState)

    # Run request "b" alone through CORE(2), CORE(3), CODA using a fresh packed batch.
    prep_b = PreparedBatch(
        row_keys=(),
        descriptor=SimpleNamespace(),  # type: ignore[arg-type]
        input_batch=SimpleNamespace(),  # type: ignore[arg-type]
        keep_model_state=True,
    )
    pos_b = positions[3:]
    _exec(LoopOp.CORE, (replace(sp_b, depth=2),), None, pos_b, prep_b)
    _exec(LoopOp.CORE, (replace(sp_b, depth=3, last_core=True),), None, pos_b, prep_b)
    out_b = _exec(LoopOp.CODA, (replace(sp_b, depth=4),), None, pos_b, prep_b)
    torch.testing.assert_close(out_b, ref[3:])

    # Run request "a" through CORE(2), unpack at CORE(3) (last_core=True -> LoopedCodaState),
    # then finish CODA via unpacked state.
    prep_a = PreparedBatch(
        row_keys=(),
        descriptor=SimpleNamespace(),  # type: ignore[arg-type]
        input_batch=SimpleNamespace(),  # type: ignore[arg-type]
        keep_model_state=True,
    )
    pos_a = positions[:3]
    _exec(LoopOp.CORE, (replace(sp_a, depth=2),), None, pos_a, prep_a)
    _exec(LoopOp.CORE, (replace(sp_a, depth=3, last_core=True),), None, pos_a, prep_a)
    prep_a.unpack_state()
    assert type(states["a"][0]) is LoopedCodaState
    out_a = _exec(LoopOp.CODA, (replace(sp_a, depth=4),), None, pos_a, None)
    torch.testing.assert_close(out_a, ref[:3])


def test_delta_rms_match_false_skips_rms_match_per_stream(make_model, tmp_path, monkeypatch):
    from vllm_rlt.models.looped_qwen4 import layers as q4_layers

    ckpt = tmp_path / "adapter.safetensors"
    _write_qwen4_test_adapter_ckpt(ckpt)

    calls = 0
    orig_rms_match = q4_layers.rms_match_per_stream

    def _counting_rms_match(src, ref, hc_count, eps=q4_layers._MATCH_EPS):
        nonlocal calls
        calls += 1
        return orig_rms_match(src, ref, hc_count, eps=eps)

    monkeypatch.setattr(q4_layers, "rms_match_per_stream", _counting_rms_match)

    ids = torch.tensor([1, 4, 2])
    positions = torch.tensor([0, 1, 2])

    lm_off = make_model(ckpt_path=str(ckpt), num_passes=3, delta_rms_match=False)
    lm_off.model.load_loop_adapters()
    assert all(not hasattr(we, "rms_flag") for we in lm_off.model.workspace_entries)
    assert all(not hasattr(mx, "rms_flag") for p in lm_off.model.cross_pass_mixers for mx in p)
    with torch.no_grad():
        out_off = lm_off(ids, positions)
    assert calls == 0
    assert torch.isfinite(out_off).all()

    lm_on = make_model(ckpt_path=str(ckpt), num_passes=3, delta_rms_match=True)
    lm_on.model.load_loop_adapters()
    with torch.no_grad():
        out_on = lm_on(ids, positions)
    # T=3 runs 2 extra passes, each with 1 workspace entry + 2 active mixers = 6 calls.
    assert calls == 6
    assert torch.isfinite(out_on).all()


@pytest.mark.parametrize("per_pass", [False, True])
def test_partial_mixer_prefix_rejected_while_absent_prefix_skipped(per_pass):
    hc_hidden = 8
    full_tensors = {
        "core_steps.0.mixer.norm.weight": torch.ones(hc_hidden),
        "core_steps.0.mixer.mix_a": torch.ones(2, hc_hidden),
        "core_steps.0.mixer.mix_b": torch.ones(hc_hidden, 2),
        "core_steps.0.mixer.gamma": torch.ones(hc_hidden),
        "core_steps.0.mixer.delta_kappa": torch.full((hc_hidden,), 0.5),
    }
    if per_pass:
        for name in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
            full_tensors[f"core_steps.0.mixer.{name}"] = torch.zeros(4, hc_hidden)

    mixer = HCPreFoldedCrossPassMixer(4, 2, 2)
    assert mixer.stage_from_ckpt({}, step_idx=0, p_idx=0, rem_idx=1, per_pass=per_pass) is None

    # Removing only gamma leaves other keys under the prefix and must fail staging.
    missing_gamma = dict(full_tensors)
    missing_gamma.pop("core_steps.0.mixer.gamma")
    with pytest.raises(KeyError, match=r"core_steps\.0\.mixer\.gamma"):
        mixer.stage_from_ckpt(missing_gamma, step_idx=0, p_idx=0, rem_idx=1, per_pass=per_pass)

    # A single stray key under the prefix also requires the full mode key set.
    stray_only = {"core_steps.0.mixer.norm.weight": torch.ones(hc_hidden)}
    with pytest.raises(KeyError, match=r"core_steps\.0\.mixer\.gamma"):
        mixer.stage_from_ckpt(stray_only, step_idx=0, p_idx=0, rem_idx=1, per_pass=per_pass)
