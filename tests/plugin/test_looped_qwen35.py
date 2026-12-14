"""Unit and synthetic integration tests for Looped Qwen3.8-27B (v3.1) in vLLM-RLT."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import safetensors.torch as st_torch
import torch
from torch import nn

from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.models.looped_qwen35.config import (
    LOOPED_QWEN_ARCH,
    LoopedQwen3_5Config,
    is_looped_qwen_model_config,
    resolve_local_adapter_checkpoint,
    resolve_looped_qwen_config,
)
from vllm_rlt.models.looped_qwen35.layers import (
    PreFoldedCrossPassMixer,
    PreFoldedWorkspaceEntry,
    SlicedLoRALinear,
    apply_loopcd_hidden,
    fold_lora_pair,
)
from vllm_rlt.models.looped_qwen35.model import (
    LoopQwen3_5ForCausalLM,
    LoopQwen3_5Model,
    _LoopedQwenState,
    _share_layer_base_modules,
    _validate_runtime_config,
    propagate_loop_pass_kv_scales,
)
from vllm_rlt.worker.cuda_graph import LoopGraphCapture
from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch, loop_execution


def _make_model_config(
    *,
    architectures: list[str] | None = None,
    hf_architectures: list[str] | None = None,
    looped_qwen: dict[str, Any] | None = None,
    num_hidden_layers: int = 64,
    model_type: str = "qwen3_5_text",
):
    text_cfg = SimpleNamespace(
        model_type=model_type,
        num_hidden_layers=num_hidden_layers,
        looped_qwen=looped_qwen,
    )
    hf_cfg = SimpleNamespace(
        architectures=hf_architectures if hf_architectures is not None else [LOOPED_QWEN_ARCH],
        model_type="qwen3_5",
        looped_qwen=looped_qwen,
    )
    return SimpleNamespace(
        architectures=architectures if architectures is not None else [LOOPED_QWEN_ARCH],
        hf_config=hf_cfg,
        hf_text_config=text_cfg,
    )


def test_loop_layout_recognizes_looped_qwen(monkeypatch):
    monkeypatch.delenv("VLLM_LOOPED_NUM_PASSES", raising=False)
    cfg = _make_model_config(looped_qwen={"num_passes": 3})
    assert is_looped_qwen_model_config(cfg)
    layout = LoopLayout.from_model_config(cfg)
    assert layout == LoopLayout(
        num_loops=3,
        has_prelude=True,
        has_coda=True,
        variable_depth=True,
        unified_coda=True,
        supports_prefix_caching=False,
    )

    # Empty top-level architectures falls back to hf_config.architectures.
    cfg_empty_arch = _make_model_config(architectures=[], hf_architectures=[LOOPED_QWEN_ARCH])
    assert is_looped_qwen_model_config(cfg_empty_arch)

    cfg_t1 = _make_model_config(looped_qwen={"num_passes": 1})
    layout_t1 = LoopLayout.from_model_config(cfg_t1)
    assert layout_t1 == LoopLayout(
        num_loops=1,
        has_prelude=True,
        has_coda=True,
        variable_depth=False,
        unified_coda=True,
        supports_prefix_caching=False,
    )

    monkeypatch.setenv("VLLM_LOOPED_NUM_PASSES", "2")
    assert LoopLayout.from_model_config(cfg).num_loops == 2

    monkeypatch.setenv("VLLM_LOOPED_NUM_PASSES", "9")
    with pytest.raises(ValueError, match="must be in \\[1, 8\\]"):
        LoopLayout.from_model_config(cfg)


def test_resolve_local_adapter_checkpoint_and_config(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("VLLM_LOOPED_CKPT", raising=False)
    monkeypatch.delenv("VLLM_LOOPED_NUM_PASSES", raising=False)
    monkeypatch.delenv("VLLM_LOOPED_CD_OMEGA", raising=False)

    assert resolve_local_adapter_checkpoint(None) is None
    assert resolve_local_adapter_checkpoint("none") is None
    with pytest.raises(FileNotFoundError):
        resolve_local_adapter_checkpoint(str(tmp_path / "missing.safetensors"))

    # Omitting ckpt_path at num_passes > 1 fails unless zero-init is explicitly requested.
    with pytest.raises(ValueError, match="requires a local v3.1 adapter checkpoint"):
        resolve_looped_qwen_config(_make_model_config(looped_qwen={"num_passes": 3}))

    zero_cfg = resolve_looped_qwen_config(
        _make_model_config(looped_qwen={"ckpt_path": "zero", "num_passes": 3})
    )
    assert zero_cfg.ckpt_path is None
    assert zero_cfg.allow_zero_init is True

    # Empty VLLM_LOOPED_CKPT env var falls back cleanly to hf_overrides.
    adapter_dir = tmp_path / "Looped-Qwen3.8-27B"
    v31_dir = adapter_dir / "v3.1"
    v31_dir.mkdir(parents=True)
    ckpt_file = v31_dir / "ckpt_200.safetensors"
    st_torch.save_file({"dummy": torch.zeros(1)}, str(ckpt_file))
    (v31_dir / "ckpt_200.json").write_text(
        json.dumps(
            {
                "T_max": 4,
                "loop_config": {
                    "core_start": 24,
                    "core_end": 40,
                    "mixer_rank": 128,
                    "entry_rank": 128,
                    "lora_alpha": 32.0,
                    "coda_lora_layers": 12,
                },
            }
        )
    )

    monkeypatch.setenv("VLLM_LOOPED_CKPT", "   ")
    assert resolve_local_adapter_checkpoint(str(adapter_dir)) == str(ckpt_file.resolve())
    cfg = resolve_looped_qwen_config(
        _make_model_config(looped_qwen={"ckpt_path": str(adapter_dir)})
    )
    assert cfg.ckpt_path == str(ckpt_file.resolve())
    assert cfg.num_passes == 3
    assert cfg.t_max == 4
    assert cfg.effective_max_slot() == 2
    assert cfg.loop_cd_omega == pytest.approx(0.15)

    # Explicit hf_overrides T_max takes precedence over sibling ckpt_200.json.
    cfg_override = resolve_looped_qwen_config(
        _make_model_config(looped_qwen={"ckpt_path": str(adapter_dir), "T_max": 6})
    )
    assert cfg_override.t_max == 6

    # Reject empty Coda (core_end == num_hidden_layers) and non-v3.1 per_pass_conditioning=False.
    with pytest.raises(ValueError, match="non-empty Coda"):
        resolve_looped_qwen_config(
            _make_model_config(
                looped_qwen={"ckpt_path": str(adapter_dir), "core_start": 24, "core_end": 64}
            )
        )
    with pytest.raises(ValueError, match="per_pass_conditioning=True"):
        resolve_looped_qwen_config(
            _make_model_config(
                looped_qwen={"ckpt_path": str(adapter_dir), "per_pass_conditioning": False}
            )
        )


def test_sliced_lora_linear_fused_matches_reference_and_state_dict_reload():
    torch.manual_seed(0)
    base = nn.Linear(16, 24, bias=False, dtype=torch.bfloat16)
    a0 = torch.randn(16, 4, dtype=torch.bfloat16) * 0.1
    b0 = torch.randn(4, 8, dtype=torch.bfloat16) * 0.1
    a1 = torch.randn(16, 4, dtype=torch.bfloat16) * 0.1
    b1 = torch.randn(4, 10, dtype=torch.bfloat16) * 0.1
    slices = [(0, 8, a0, b0), (12, 22, a1, b1)]

    fast = SlicedLoRALinear(base, slices)
    assert fast._has_fused
    # Fused module does not duplicate unfused a_t_*/b_t_* buffers.
    assert not hasattr(fast, "a_t_0")
    assert not hasattr(fast, "b_t_0")

    x = torch.randn(5, 16, dtype=torch.bfloat16)
    expected = base(x).float().clone()
    expected[:, 0:8] += (x.float() @ a0.float()) @ b0.float()
    expected[:, 12:22] += (x.float() @ a1.float()) @ b1.float()
    torch.testing.assert_close(fast(x), expected.to(torch.bfloat16), atol=2e-2, rtol=2e-2)

    # Reloading state_dict updates persistent fused buffers in place (preserving addresses).
    other = SlicedLoRALinear(
        nn.Linear(16, 24, bias=False, dtype=torch.bfloat16),
        [(0, 8, a0 * 2.0, b0 * 2.0), (12, 22, a1 * 2.0, b1 * 2.0)],
    )
    a_ptr, b_ptr = fast._fused_a_t.data_ptr(), fast._fused_b_t.data_ptr()
    fast.load_state_dict(other.state_dict())
    assert fast._fused_a_t.data_ptr() == a_ptr
    assert fast._fused_b_t.data_ptr() == b_ptr
    torch.testing.assert_close(fast(x), other(x), atol=0.0, rtol=0.0)

    # Reject malformed 1-row lora_b width (prevents silent broadcasting across a wider slice).
    with pytest.raises(ValueError, match="does not match slice range"):
        SlicedLoRALinear(base, [(0, 8, a0, torch.randn(4, 1, dtype=torch.bfloat16))])

    # Fused forward rejects mismatched output dimension cleanly (not AttributeError on a_t_0).
    wrong_base = nn.Linear(16, 20, bias=False, dtype=torch.bfloat16)
    fast.base = wrong_base
    with pytest.raises(ValueError, match="output dim 20 != fused LoRA dim 24"):
        fast(x)


def test_fold_lora_pair_validation_and_loopcd():
    tensors = {
        "k.lora_a": torch.ones(4, 8),
        "k.lora_b": torch.ones(6, 4),
        "k.pass_delta": torch.full((3, 4), 0.25),
        "k.rem_delta": torch.full((3, 4), 0.5),
    }
    pair = fold_lora_pair(
        tensors,
        "k",
        lora_alpha=8.0,
        p_idx=1,
        rem_idx=0,
        dtype=torch.float32,
    )
    assert pair is not None
    a_t, b_eff_t = pair
    assert a_t.shape == (8, 4)
    assert b_eff_t.shape == (4, 6)
    # scale = 8/4 = 2.0, gate = 1 + 0.25 + 0.5 = 1.75 => 3.5
    assert torch.allclose(b_eff_t, torch.full((4, 6), 3.5))

    # lora_alpha == 0.0 must scale to 0.0 (not 1.0).
    zero_pair = fold_lora_pair(
        tensors, "k", lora_alpha=0.0, p_idx=1, rem_idx=0, dtype=torch.float32
    )
    assert zero_pair is not None
    assert torch.equal(zero_pair[1], torch.zeros(4, 6))

    # Incomplete LoRA half-pair or missing conditioning tensors fail fast.
    with pytest.raises(ValueError, match="Incomplete v3.1 LoRA pair"):
        fold_lora_pair(
            {"k.lora_a": torch.ones(4, 8)}, "k", lora_alpha=8.0, p_idx=None, rem_idx=None
        )
    with pytest.raises(ValueError, match="Missing required v3.1 adapter tensor"):
        fold_lora_pair(
            {"k.lora_a": torch.ones(4, 8), "k.lora_b": torch.ones(6, 4)},
            "k",
            lora_alpha=8.0,
            p_idx=0,
            rem_idx=1,
        )

    m_prev = torch.randn(4, 16)
    m_ref = torch.randn(4, 16)
    mask = torch.tensor([True, False, True, False])
    out = apply_loopcd_hidden(m_prev, m_ref, omega=0.15, token_mask=mask)
    assert torch.equal(out[1], m_prev[1])
    assert torch.equal(out[3], m_prev[3])
    assert not torch.equal(out[0], m_prev[0])


class _FakeLinearAttnLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, qkv_dim: int, num_v_heads: int) -> None:
        super().__init__()
        self.layer_type = "linear_attention"
        self.input_layernorm = nn.Identity()
        self.post_attention_layernorm = nn.Identity()
        self.linear_attn = nn.Module()
        self.linear_attn.in_proj_qkvz = nn.Linear(hidden, qkv_dim + 4, bias=False)
        self.linear_attn.in_proj_ba = nn.Linear(hidden, 2 * num_v_heads, bias=False)
        self.linear_attn.out_proj = nn.Linear(hidden, hidden, bias=False)
        self.linear_attn.conv1d = nn.Identity()
        self.linear_attn.A_log = nn.Parameter(torch.zeros(num_v_heads))
        self.linear_attn.dt_bias = nn.Parameter(torch.zeros(num_v_heads))
        self.linear_attn.norm = nn.Identity()
        self.mlp = nn.Module()
        self.mlp.gate_up_proj = nn.Linear(hidden, 2 * inter, bias=False)
        self.mlp.down_proj = nn.Linear(inter, hidden, bias=False)


class _FakeFullAttnLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, q_dim: int, kv_dim: int) -> None:
        super().__init__()
        self.layer_type = "full_attention"
        self.input_layernorm = nn.Identity()
        self.post_attention_layernorm = nn.Identity()
        self.self_attn = nn.Module()
        self.self_attn.qkv_proj = nn.Linear(hidden, q_dim + 2 * kv_dim, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.q_norm = nn.Identity()
        self.self_attn.k_norm = nn.Identity()
        self.self_attn.rotary_emb = nn.Identity()
        self.self_attn.attn = nn.Module()
        self.self_attn.attn.register_buffer("k_scale", torch.tensor(1.0))
        self.self_attn.attn._k_scale_float = 1.0
        self.mlp = nn.Module()
        self.mlp.gate_up_proj = nn.Linear(hidden, 2 * inter, bias=False)
        self.mlp.down_proj = nn.Linear(inter, hidden, bias=False)


def _write_synthetic_v31_ckpt(path: Path, *, hidden: int, rank: int, inter: int) -> None:
    torch.manual_seed(7)
    ns = 3
    tensors: dict[str, torch.Tensor] = {
        "workspace_entry.g_state_base": torch.randn(hidden) * 0.1,
        "workspace_entry.g_mix_base": torch.randn(hidden) * 0.1,
        "workspace_entry.g_state_pass": torch.randn(ns, hidden) * 0.1,
        "workspace_entry.g_state_rem": torch.randn(ns, hidden) * 0.1,
        "workspace_entry.g_mix_pass": torch.randn(ns, hidden) * 0.1,
        "workspace_entry.g_mix_rem": torch.randn(ns, hidden) * 0.1,
        "workspace_entry.norm_s.weight": torch.ones(hidden),
        "workspace_entry.norm_a.weight": torch.ones(hidden),
        "workspace_entry.entry_a": torch.randn(rank, hidden * 2) * 0.1,
        "workspace_entry.entry_b": torch.randn(hidden, rank) * 0.1,
    }

    def _add_lora(prefix: str, in_dim: int, out_dim: int, cond: bool) -> None:
        tensors[f"{prefix}.lora_a"] = torch.randn(rank, in_dim) * 0.1
        tensors[f"{prefix}.lora_b"] = torch.randn(out_dim, rank) * 0.1
        if cond:
            tensors[f"{prefix}.pass_delta"] = torch.randn(ns, rank) * 0.1
            tensors[f"{prefix}.rem_delta"] = torch.randn(ns, rank) * 0.1

    for step_idx in range(2):
        pfx = f"core_steps.{step_idx}.mixer."
        tensors[f"{pfx}gamma"] = torch.randn(hidden) * 0.1
        tensors[f"{pfx}delta_kappa"] = torch.randn(hidden) * 0.1
        tensors[f"{pfx}gamma_pass"] = torch.randn(ns, hidden) * 0.1
        tensors[f"{pfx}gamma_rem"] = torch.randn(ns, hidden) * 0.1
        tensors[f"{pfx}dkappa_pass"] = torch.randn(ns, hidden) * 0.1
        tensors[f"{pfx}dkappa_rem"] = torch.randn(ns, hidden) * 0.1
        tensors[f"{pfx}norm.weight"] = torch.ones(hidden)
        tensors[f"{pfx}mix_a"] = torch.randn(rank, hidden) * 0.1
        tensors[f"{pfx}mix_b"] = torch.randn(hidden, rank) * 0.1

    # Core step 0: linear_attention; core step 1: full_attention; coda 0: full_attention.
    _add_lora("core_steps.0.layer.linear_attn.in_proj_qkv", hidden, 12, cond=True)
    _add_lora("core_steps.0.layer.linear_attn.in_proj_b", hidden, 2, cond=True)
    _add_lora("core_steps.0.layer.linear_attn.in_proj_a", hidden, 2, cond=True)
    _add_lora("core_steps.0.layer.linear_attn.out_proj", hidden, hidden, cond=True)
    _add_lora("core_steps.0.layer.mlp.up_proj", hidden, inter, cond=True)
    _add_lora("core_steps.0.layer.mlp.down_proj", inter, hidden, cond=True)

    _add_lora("core_steps.1.layer.self_attn.q_proj", hidden, 16, cond=True)
    _add_lora("core_steps.1.layer.self_attn.k_proj", hidden, 4, cond=True)
    _add_lora("core_steps.1.layer.self_attn.v_proj", hidden, 4, cond=True)
    _add_lora("core_steps.1.layer.self_attn.o_proj", hidden, hidden, cond=True)
    _add_lora("core_steps.1.layer.mlp.up_proj", hidden, inter, cond=True)
    _add_lora("core_steps.1.layer.mlp.down_proj", inter, hidden, cond=True)

    _add_lora("coda.0.self_attn.o_proj", hidden, hidden, cond=False)
    _add_lora("coda.0.mlp.down_proj", inter, hidden, cond=False)
    st_torch.save_file(tensors, str(path))


def test_synthetic_v31_checkpoint_load_share_kv_scales_and_reload(tmp_path: Path):
    hidden, rank, inter = 16, 4, 24
    ckpt_path = tmp_path / "ckpt_v31.safetensors"
    _write_synthetic_v31_ckpt(ckpt_path, hidden=hidden, rank=rank, inter=inter)

    cfg = SimpleNamespace(
        hidden_size=hidden,
        intermediate_size=inter,
        linear_num_key_heads=2,
        linear_key_head_dim=2,
        linear_num_value_heads=2,
        linear_value_head_dim=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        attn_output_gate=True,
    )
    model = object.__new__(LoopQwen3_5Model)
    nn.Module.__init__(model)
    model.config = cfg
    model.loop_cfg = LoopedQwen3_5Config(
        ckpt_path=str(ckpt_path),
        num_passes=3,
        core_start=1,
        core_end=3,
        mixer_rank=rank,
        entry_rank=rank,
        lora_alpha=8.0,
        coda_lora_layers=1,
        t_max=4,
    )
    model.embed_tokens = nn.Embedding(32, hidden)
    base_core0 = _FakeLinearAttnLayer(hidden, inter, qkv_dim=12, num_v_heads=2)
    base_core1 = _FakeFullAttnLayer(hidden, inter, q_dim=16, kv_dim=4)
    base_coda0 = _FakeFullAttnLayer(hidden, inter, q_dim=16, kv_dim=4)
    base_core1.self_attn.attn.k_scale.fill_(2.5)
    base_core1.self_attn.attn._k_scale_float = 2.5
    model.layers = nn.ModuleList(
        [_FakeFullAttnLayer(hidden, inter, q_dim=16, kv_dim=4), base_core0, base_core1, base_coda0]
    )

    model.loop_pass_layers = nn.ModuleList()
    model.workspace_entries = nn.ModuleList()
    model.cross_pass_mixers = nn.ModuleList()
    for _ in range(2):
        p0 = _FakeLinearAttnLayer(hidden, inter, qkv_dim=12, num_v_heads=2)
        p1 = _FakeFullAttnLayer(hidden, inter, q_dim=16, kv_dim=4)
        _share_layer_base_modules(p0, base_core0)  # type: ignore[arg-type]
        _share_layer_base_modules(p1, base_core1)  # type: ignore[arg-type]
        assert p0.linear_attn.in_proj_qkvz is base_core0.linear_attn.in_proj_qkvz
        assert p1.self_attn.qkv_proj is base_core1.self_attn.qkv_proj
        assert p1.self_attn.attn is not base_core1.self_attn.attn
        model.loop_pass_layers.append(nn.ModuleList([p0, p1]))
        model.workspace_entries.append(PreFoldedWorkspaceEntry(hidden, rank))
        model.cross_pass_mixers.append(
            nn.ModuleList([PreFoldedCrossPassMixer(hidden, rank) for _ in range(2)])
        )
    model._loop_adapters_loaded = False

    copied = propagate_loop_pass_kv_scales(model.layers, model.loop_pass_layers, 1, 3)
    assert copied == 4
    assert model.loop_pass_layers[0][1].self_attn.attn.k_scale.item() == pytest.approx(2.5)
    assert model.loop_pass_layers[1][1].self_attn.attn._k_scale_float == pytest.approx(2.5)

    model.load_loop_adapters()
    assert model._loop_adapters_loaded
    assert isinstance(model.loop_pass_layers[0][0].linear_attn.in_proj_ba, SlicedLoRALinear)
    assert isinstance(model.loop_pass_layers[0][1].self_attn.qkv_proj, SlicedLoRALinear)
    assert isinstance(base_coda0.self_attn.o_proj, SlicedLoRALinear)
    assert torch.isfinite(model.workspace_entries[0].gs_eff).all()
    assert model.workspace_entries[0].gs_eff.abs().sum().item() > 0.0

    # Unwrap restores base projections for clean weight reload, then re-attaches idempotently.
    model.unwrap_loop_adapters()
    assert not model._loop_adapters_loaded
    assert isinstance(base_coda0.self_attn.o_proj, nn.Linear)
    assert isinstance(model.loop_pass_layers[0][1].self_attn.qkv_proj, nn.Linear)
    model.load_loop_adapters()
    assert isinstance(base_coda0.self_attn.o_proj, SlicedLoRALinear)

    # Reject empty/corrupt checkpoint missing required workspace keys.
    bad_ckpt = tmp_path / "bad.safetensors"
    st_torch.save_file({"unrelated": torch.zeros(1)}, str(bad_ckpt))
    model.unwrap_loop_adapters()
    model.loop_cfg.ckpt_path = str(bad_ckpt)
    with pytest.raises(ValueError, match="Missing required v3.1 adapter tensor"):
        model.load_loop_adapters()


def test_optional_real_v31_adapter_weights_load_into_modules():
    raw_ckpt = os.environ.get("VLLM_LOOPED_TEST_CKPT", "").strip()
    if not raw_ckpt:
        pytest.skip("set VLLM_LOOPED_TEST_CKPT to run the real v3.1 checkpoint smoke test")
    ckpt = Path(raw_ckpt)
    assert ckpt.is_file(), f"VLLM_LOOPED_TEST_CKPT does not exist: {ckpt}"
    tensors = st_torch.load_file(str(ckpt), device="cpu")
    we = PreFoldedWorkspaceEntry(5120, 128)
    we.load_from_ckpt(tensors, p_idx=0, rem_idx=1, dev=torch.device("cpu"), max_slot=2)
    assert torch.isfinite(we.gs_eff).all()
    assert we.gs_eff.abs().sum().item() > 0.0

    mx = PreFoldedCrossPassMixer(5120, 128)
    mx.load_from_ckpt(tensors, step_idx=0, p_idx=0, rem_idx=1, dev=torch.device("cpu"), max_slot=2)
    assert torch.isfinite(mx.g_eff).all()
    assert mx.mix_a_t.abs().sum().item() > 0.0


class _DummyDecoderLayer(nn.Module):
    """Lightweight deterministic layer mimicking Qwen3_5DecoderLayer's (h, r) contract."""

    def __init__(self, hidden: int, scale: float, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(hidden, dtype=dtype) * scale)

    def forward(
        self,
        *,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Mimic in-place fused-add RMSNorm (aliasing residual) to guard copy order.
        if residual is None:
            residual = hidden_states.clone()
        else:
            residual.copy_((hidden_states.float() + residual.float()).to(hidden_states.dtype))
        pos_bias = (positions[-1] if positions.ndim == 2 else positions).to(hidden_states.dtype)
        delta = self.proj(residual) + pos_bias.unsqueeze(-1) * 1e-3
        return delta, residual


class _DummyNorm(nn.Module):
    def forward(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            out = hidden_states.float()
        else:
            out = hidden_states.float() + residual.float()
        normed = (out * torch.rsqrt(torch.mean(out * out, dim=-1, keepdim=True) + 1e-6)).to(
            hidden_states.dtype
        )
        return normed, out.to(hidden_states.dtype)


def _build_synthetic_loop_qwen(
    *, hidden: int = 16, num_passes: int = 3, dtype: torch.dtype = torch.float32
) -> LoopQwen3_5ForCausalLM:
    """Construct a tiny synthetic LoopQwen3_5ForCausalLM without needing base weights."""
    torch.manual_seed(42)
    loop_cfg = LoopedQwen3_5Config(
        ckpt_path=None,
        num_passes=num_passes,
        core_start=2,
        core_end=4,
        mixer_rank=4,
        entry_rank=4,
        loop_cd_omega=0.15 if num_passes >= 3 else 0.0,
        allow_zero_init=True,
    )
    model = object.__new__(LoopQwen3_5Model)
    nn.Module.__init__(model)
    model.do_not_compile = True
    model.loop_cfg = loop_cfg
    model.embed_tokens = nn.Embedding(64, hidden, dtype=dtype)
    model.layers = nn.ModuleList(
        [_DummyDecoderLayer(hidden, 0.05 * (i + 1), dtype=dtype) for i in range(6)]
    )
    model.start_layer = 0
    model.end_layer = 6
    model.aux_hidden_state_layers = ()
    model.norm = _DummyNorm()
    model.loop_pass_layers = nn.ModuleList()
    model.workspace_entries = nn.ModuleList()
    model.cross_pass_mixers = nn.ModuleList()
    for p in range(1, num_passes):
        pass_layers = nn.ModuleList(
            [_DummyDecoderLayer(hidden, 0.07 * (p + i), dtype=dtype) for i in range(2)]
        )
        pass_mixers = nn.ModuleList()
        for _ in range(2):
            mx = PreFoldedCrossPassMixer(hidden, 4)
            with torch.no_grad():
                mx.mix_a_t.normal_(0.0, 0.1)
                mx.mix_b_t.normal_(0.0, 0.1)
                mx.g_eff.fill_(0.2)
                mx.dk_eff.fill_(0.05)
            pass_mixers.append(mx)
        we = PreFoldedWorkspaceEntry(hidden, 4)
        with torch.no_grad():
            we.entry_a_t.normal_(0.0, 0.1)
            we.entry_b_t.normal_(0.0, 0.1)
            we.gs_eff.fill_(0.3)
            we.gm_eff.fill_(0.1)
        model.loop_pass_layers.append(pass_layers)
        model.cross_pass_mixers.append(pass_mixers)
        model.workspace_entries.append(we)

    causal = object.__new__(LoopQwen3_5ForCausalLM)
    nn.Module.__init__(causal)
    causal.model = model
    return causal


def _run_stock_t1(model: LoopQwen3_5ForCausalLM, input_ids: torch.Tensor, positions: torch.Tensor):
    h = model.model.embed_tokens(input_ids)
    r: torch.Tensor | None = None
    for layer in model.model.layers:
        h, r = layer(positions=positions, hidden_states=h, residual=r)
    out, _ = model.model.norm(h, r)
    return out


@pytest.mark.parametrize("num_passes", [1, 2, 3, 4])
def test_stepwise_loop_ops_match_full_forward_across_depths(num_passes: int):
    dtype = torch.bfloat16 if num_passes == 1 else torch.float32
    model = _build_synthetic_loop_qwen(hidden=16, num_passes=num_passes, dtype=dtype)
    input_ids = torch.tensor([3, 7, 11, 15], dtype=torch.long)
    positions = torch.arange(4, dtype=torch.long).unsqueeze(0).expand(3, 4)

    expected = (
        _run_stock_t1(model, input_ids, positions)
        if num_passes == 1
        else model.model.forward(input_ids, positions)
    )

    states: dict[str, dict[int, object]] = {}
    drafts: dict[str, dict[int, object]] = {}
    padded_ids = torch.cat([input_ids, torch.zeros(2, dtype=torch.long)])
    padded_pos = torch.cat([positions, torch.zeros((3, 2), dtype=torch.long)], dim=1)

    plan = (
        [(LoopOp.PRELUDE, 0)]
        + [(LoopOp.CORE, d) for d in range(num_passes)]
        + [(LoopOp.CODA, num_passes - 1)]
    )
    out = None
    for op, depth in plan:
        cur_span = LoopSpan(
            "req-1",
            token_start=0,
            token_count=4,
            depth=depth,
            prefill=True,
            last_core=op is LoopOp.CORE and depth == num_passes - 1,
        )
        step = LoopExecution(op, (cur_span,), states, drafts)
        step.ordered_spans = (cur_span,)
        tok = loop_execution.set(step)
        try:
            out = model(padded_ids, padded_pos)
        finally:
            loop_execution.reset(tok)

    assert out is not None
    if num_passes == 1:
        # Stock BF16 residual-carry path must be bit-for-bit identical.
        assert torch.equal(out[:4], expected)
    else:
        torch.testing.assert_close(out[:4], expected, atol=1e-6, rtol=1e-6)
    assert states == {}


def test_mixed_dynamic_depths_1_2_3_in_shared_coda_batch():
    model = _build_synthetic_loop_qwen(hidden=16, num_passes=3)
    ids_a = torch.tensor([5], dtype=torch.long)
    ids_b = torch.tensor([8], dtype=torch.long)
    ids_c = torch.tensor([12], dtype=torch.long)
    pos_a = torch.tensor([4], dtype=torch.long)
    pos_b = torch.tensor([5], dtype=torch.long)
    pos_c = torch.tensor([6], dtype=torch.long)

    def _run_standalone(ids: torch.Tensor, pos: torch.Tensor, depth_limit: int) -> torch.Tensor:
        st: dict[str, dict[int, object]] = {}
        dr: dict[str, dict[int, object]] = {}

        def _exec(op: LoopOp, depth: int) -> torch.Tensor:
            sp = LoopSpan(
                "solo",
                int(pos.item()),
                1,
                depth,
                last_core=op is LoopOp.CORE and depth == depth_limit - 1,
            )
            step = LoopExecution(op, (sp,), st, dr)
            step.ordered_spans = (sp,)
            tok = loop_execution.set(step)
            try:
                return model(ids, pos)
            finally:
                loop_execution.reset(tok)

        _exec(LoopOp.PRELUDE, 0)
        for d in range(depth_limit):
            _exec(LoopOp.CORE, d)
        return _exec(LoopOp.CODA, depth_limit - 1)

    ref_a = _run_standalone(ids_a, pos_a, 1)
    ref_b = _run_standalone(ids_b, pos_b, 2)
    ref_c = _run_standalone(ids_c, pos_c, 3)

    # Confirm T=2 row would differ if cd_mask were mistakenly forced True.
    anchor_b = model.model.forward_prelude(pos_b, model.model.embed_tokens(ids_b))
    m0_b = model.model.forward_core_pass(pos_b, 0, anchor_b)
    m1_b = model.model.forward_core_pass(pos_b, 1, anchor_b, m0_b)
    wrong_cd_b = model.model.forward_coda(pos_b, m1_b, m0_b, torch.tensor([True]))
    assert not torch.allclose(ref_b, wrong_cd_b, atol=1e-4)

    states: dict[str, dict[int, object]] = {}
    drafts: dict[str, dict[int, object]] = {}

    def _run(op: LoopOp, spans: tuple[LoopSpan, ...], ids: torch.Tensor, pos: torch.Tensor):
        step = LoopExecution(op, spans, states, drafts)
        step.ordered_spans = spans
        tok = loop_execution.set(step)
        try:
            return model(ids, pos)
        finally:
            loop_execution.reset(tok)

    all_ids = torch.cat([ids_a, ids_b, ids_c])
    all_pos = torch.cat([pos_a, pos_b, pos_c])
    _run(
        LoopOp.PRELUDE,
        (LoopSpan("a", 4, 1, 0), LoopSpan("b", 5, 1, 0), LoopSpan("c", 6, 1, 0)),
        all_ids,
        all_pos,
    )
    _run(
        LoopOp.CORE,
        (
            LoopSpan("a", 4, 1, 0, last_core=True),
            LoopSpan("b", 5, 1, 0, last_core=False),
            LoopSpan("c", 6, 1, 0, last_core=False),
        ),
        all_ids,
        all_pos,
    )
    _run(
        LoopOp.CORE,
        (LoopSpan("b", 5, 1, 1, last_core=True), LoopSpan("c", 6, 1, 1, last_core=False)),
        torch.cat([ids_b, ids_c]),
        torch.cat([pos_b, pos_c]),
    )
    _run(LoopOp.CORE, (LoopSpan("c", 6, 1, 2, last_core=True),), ids_c, pos_c)

    coda_out = _run(
        LoopOp.CODA,
        (LoopSpan("a", 4, 1, 0), LoopSpan("b", 5, 1, 1), LoopSpan("c", 6, 1, 2)),
        all_ids,
        all_pos,
    )
    torch.testing.assert_close(coda_out[0:1], ref_a, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(coda_out[1:2], ref_b, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(coda_out[2:3], ref_c, atol=1e-6, rtol=1e-6)
    assert states == {}


def test_packed_batch_state_reuse_and_mixed_last_core_unpack():
    from vllm_rlt.models.looped_qwen35.model_state import LoopQwen3_5ModelState

    assert LoopQwen3_5ForCausalLM.get_model_state_cls() is LoopQwen3_5ModelState
    # Verify piecewise capture is not overridden with _FullGraphMetadata.
    dummy_state = object.__new__(LoopQwen3_5ModelState)
    assert type(dummy_state.create_loop_graph_capture(None, has_prefill_shapes=True)) is (  # type: ignore[arg-type]
        LoopGraphCapture
    )

    model = _build_synthetic_loop_qwen(hidden=16, num_passes=3)
    ids = torch.tensor([3, 7, 11], dtype=torch.long)
    pos = torch.tensor([0, 1, 2], dtype=torch.long)
    expected = model.model.forward(ids, pos)

    states: dict[str, dict[int, object]] = {}
    drafts: dict[str, dict[int, object]] = {}
    prepared = PreparedBatch(
        row_keys=(),
        descriptor=SimpleNamespace(),  # type: ignore[arg-type]
        input_batch=SimpleNamespace(),  # type: ignore[arg-type]
        keep_model_state=True,
    )

    def _run(op: LoopOp, spans: tuple[LoopSpan, ...], use_prepared: bool) -> torch.Tensor:
        step = LoopExecution(op, spans, states, drafts)
        step.ordered_spans = spans
        step.prepared_batch = prepared if use_prepared else None
        tok = loop_execution.set(step)
        try:
            return model(ids, pos)
        finally:
            loop_execution.reset(tok)

    sp0 = (LoopSpan("r0", 0, 1, 0), LoopSpan("r1", 1, 2, 0))
    _run(LoopOp.PRELUDE, sp0, True)
    assert prepared.packed_state is not None
    assert states == {}

    # Mixed last_core unpack: r0 finishes (anchor=None), r1 continues (anchor kept).
    sp_mixed = (LoopSpan("r0", 0, 1, 0, last_core=True), LoopSpan("r1", 1, 2, 0, last_core=False))
    _run(LoopOp.CORE, sp_mixed, True)
    prepared.unpack_state()
    assert prepared.packed_state is None
    st_r0 = states["r0"][0]
    st_r1 = states["r1"][1]
    assert isinstance(st_r0, _LoopedQwenState) and st_r0.anchor is None
    assert st_r0.m_prev is not None and st_r0.m_penult is None
    assert isinstance(st_r1, _LoopedQwenState) and st_r1.anchor is not None

    # Finish r1 through CORE(1), CORE(2) and check parity on r1 rows.
    for depth in (1, 2):
        sp = (LoopSpan("r1", 1, 2, depth, last_core=depth == 2),)
        step = LoopExecution(LoopOp.CORE, sp, states, drafts)
        step.ordered_spans = sp
        tok = loop_execution.set(step)
        try:
            model(ids[1:], pos[1:])
        finally:
            loop_execution.reset(tok)
    coda_sp = (LoopSpan("r1", 1, 2, 2),)
    step = LoopExecution(LoopOp.CODA, coda_sp, states, drafts)
    step.ordered_spans = coda_sp
    tok = loop_execution.set(step)
    try:
        out_r1 = model(ids[1:], pos[1:])
    finally:
        loop_execution.reset(tok)
    torch.testing.assert_close(out_r1, expected[1:], atol=1e-6, rtol=1e-6)


def test_runtime_guards_reject_unsupported_configs(monkeypatch):
    monkeypatch.setattr(
        "vllm_rlt.models.looped_qwen35.model.get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(
        "vllm_rlt.models.looped_qwen35.model.get_pp_group",
        lambda: SimpleNamespace(world_size=1),
    )

    def _cfg(**overrides: Any) -> Any:
        base: dict[str, Any] = {
            "model_config": _make_model_config(),
            "parallel_config": SimpleNamespace(
                data_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                use_ubatching=False,
            ),
            "lora_config": None,
            "speculative_config": None,
            "cache_config": SimpleNamespace(use_replayssm=False),
            "use_replayssm_trackers": False,
        }
        base.update(overrides)
        return SimpleNamespace(**base)

    _validate_runtime_config(_cfg())

    # LoopQwen3_5Model opts out of inherited @support_torch_compile to avoid stale LoopCD caches.
    from vllm.compilation.decorators import IGNORE_COMPILE_KEY

    assert getattr(LoopQwen3_5Model, IGNORE_COMPILE_KEY, False) is True

    # Multi-pass weight reload is refused cleanly via WeightReloadValidator before tensor mutation.
    t3_model = _build_synthetic_loop_qwen(hidden=16, num_passes=3)
    with pytest.raises(NotImplementedError, match="live weight reloading"):
        t3_model.validate_weight_reload()
    t1_model = _build_synthetic_loop_qwen(hidden=16, num_passes=1)
    t1_model.validate_weight_reload()

    with pytest.raises(ValueError, match="data_parallel_size == 1"):
        _validate_runtime_config(
            _cfg(
                parallel_config=SimpleNamespace(
                    data_parallel_size=2,
                    prefill_context_parallel_size=1,
                    decode_context_parallel_size=1,
                    use_ubatching=False,
                )
            )
        )
    with pytest.raises(ValueError, match="qwen3_5_text"):
        _validate_runtime_config(_cfg(model_config=_make_model_config(model_type="qwen3_5_moe")))
    with pytest.raises(ValueError, match="runtime LoRA"):
        _validate_runtime_config(_cfg(lora_config=object()))
    with pytest.raises(ValueError, match="speculative decoding"):
        _validate_runtime_config(_cfg(speculative_config=object()))
    with pytest.raises(ValueError, match="ReplaySSM"):
        _validate_runtime_config(_cfg(cache_config=SimpleNamespace(use_replayssm=True)))
    with pytest.raises(ValueError, match="ubatching"):
        _validate_runtime_config(
            _cfg(
                parallel_config=SimpleNamespace(
                    prefill_context_parallel_size=1,
                    decode_context_parallel_size=1,
                    use_ubatching=True,
                )
            )
        )


def test_unified_coda_coalesces_mixed_depth_decode_without_prefill_pipeline(
    scheduler_config_factory,
):
    from tests.plugin._scheduler_helpers import complete, request
    from vllm_rlt.core.scheduler import LoopScheduler

    text_cfg = SimpleNamespace(
        model_type="qwen3_5_text",
        num_hidden_layers=64,
        looped_qwen={"num_passes": 3},
    )
    config, kv_config = scheduler_config_factory(
        text_config=text_cfg,
        max_num_seqs=8,
        max_num_batched_tokens=64,
        prefix=False,
    )
    config.model_config.architectures = [LOOPED_QWEN_ARCH]
    config.model_config.hf_config = SimpleNamespace(
        architectures=[LOOPED_QWEN_ARCH],
        model_type="qwen3_5",
        looped_qwen={"num_passes": 3},
    )
    scheduler = LoopScheduler(config, kv_config, None, 4, None)  # type: ignore[arg-type]
    assert not scheduler._mixed_prefill_core
    assert scheduler._unified_coda

    for name, loops in (("r1", 1), ("r2", 2), ("r3", 3)):
        scheduler.add_request(request(name, prompt=[1, 2, 3, 4], loops=loops, max_tokens=3))

    # Finish prefill (all 3 requests run full depth T=3).
    for expected_op in (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CORE, LoopOp.CORE, LoopOp.CODA):
        step = scheduler.schedule()
        assert step.op is expected_op
        complete(scheduler, step)

    # Next decode token: unified_coda coalesces T=1, T=2, T=3 into a single CODA(3) batch.
    ops_and_counts: list[tuple[LoopOp | None, int]] = []
    for _ in range(5):
        step = scheduler.schedule()
        ops_and_counts.append((step.op, len(step.spans)))
        complete(scheduler, step)
    assert ops_and_counts == [
        (LoopOp.PRELUDE, 3),
        (LoopOp.CORE, 3),
        (LoopOp.CORE, 2),
        (LoopOp.CORE, 1),
        (LoopOp.CODA, 3),
    ]


def test_looped_qwen_rejects_prefix_caching_and_invalid_request_options(scheduler_config_factory):
    from tests.plugin._scheduler_helpers import request
    from vllm_rlt.core.scheduler import LoopScheduler

    text_cfg = SimpleNamespace(
        model_type="qwen3_5_text",
        num_hidden_layers=64,
        looped_qwen={"num_passes": 3},
    )
    config, kv_config = scheduler_config_factory(text_config=text_cfg, prefix=True)
    config.model_config.architectures = [LOOPED_QWEN_ARCH]
    config.model_config.hf_config = SimpleNamespace(
        architectures=[LOOPED_QWEN_ARCH],
        model_type="qwen3_5",
        looped_qwen={"num_passes": 3},
    )
    with pytest.raises(ValueError, match="prefix caching"):
        LoopScheduler(config, kv_config, None, 4, None)  # type: ignore[arg-type]

    # With prefix caching off, validate request-level loop bounds and exit_threshold rejection.
    config_ok, kv_ok = scheduler_config_factory(text_config=text_cfg, prefix=False)
    config_ok.model_config.architectures = [LOOPED_QWEN_ARCH]
    config_ok.model_config.hf_config = config.model_config.hf_config
    scheduler = LoopScheduler(config_ok, kv_ok, None, 4, None)  # type: ignore[arg-type]
    scheduler.add_request(request("bad-loops", prompt=[1, 2], loops=4, max_tokens=2))
    scheduler.add_request(request("bad-exit", prompt=[1, 2], threshold=0.5, max_tokens=2))
    assert not scheduler.has_request("bad-loops")
    assert not scheduler.has_request("bad-exit")
    rejected = scheduler._rejected_outputs_by_client[0]
    assert [out.request_id for out in rejected] == ["bad-loops", "bad-exit"]
    assert all(out.error is not None and out.error.code == "validation_error" for out in rejected)


@pytest.mark.parametrize(
    "additional_config",
    [
        {"rlt_self_speculation": True},
        {"rlt_self_speculation": True, "rlt_speculative_tokens": 2},
    ],
    ids=["single_draft", "block_spec"],
)
def test_looped_qwen_rejects_unsupported_self_speculation(
    scheduler_config_factory, additional_config
):
    from vllm_rlt.core.scheduler import LoopScheduler

    text_cfg = SimpleNamespace(
        model_type="qwen3_5_text",
        num_hidden_layers=64,
        looped_qwen={"num_passes": 3},
    )
    config, kv_config = scheduler_config_factory(
        text_config=text_cfg,
        additional_config=additional_config,
        prefix=False,
    )
    config.model_config.architectures = [LOOPED_QWEN_ARCH]
    config.model_config.hf_config = SimpleNamespace(
        architectures=[LOOPED_QWEN_ARCH],
        model_type="qwen3_5",
        looped_qwen={"num_passes": 3},
    )
    with pytest.raises(ValueError, match="This model does not support RLT self-speculation."):
        LoopScheduler(config, kv_config, None, 4, None)  # type: ignore[arg-type]
