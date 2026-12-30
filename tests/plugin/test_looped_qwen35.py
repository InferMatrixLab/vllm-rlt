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
    resolve_local_adapter_checkpoint,
    resolve_looped_qwen_config,
)
from vllm_rlt.models.looped_qwen35.layers import (
    PreFoldedCrossPassMixer,
    PreFoldedWorkspaceEntry,
    SlicedLoRALinear,
    apply_loopcd_hidden,
    fold_lora_pair,
    project_cross_pass_mids,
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
    text_looped_qwen: dict[str, Any] | None = None,
    num_hidden_layers: int = 64,
    model_type: str = "qwen3_5_text",
    model: str | None = None,
    hf_overrides: dict[str, Any] | None = None,
):
    text_cfg = SimpleNamespace(
        model_type=model_type,
        num_hidden_layers=num_hidden_layers,
        looped_qwen=text_looped_qwen,
    )
    hf_cfg = SimpleNamespace(
        architectures=hf_architectures if hf_architectures is not None else [LOOPED_QWEN_ARCH],
        model_type="qwen3_5",
        looped_qwen=looped_qwen,
    )
    return SimpleNamespace(
        architecture=LOOPED_QWEN_ARCH,
        architectures=architectures if architectures is not None else [LOOPED_QWEN_ARCH],
        hf_config=hf_cfg,
        hf_text_config=text_cfg,
        model=model,
        hf_overrides=hf_overrides or {},
    )


def test_loop_layout_recognizes_looped_qwen(tmp_path: Path):
    cfg = _make_model_config(looped_qwen={"num_passes": 3})
    layout = LoopLayout.from_model_config(cfg)
    assert layout == LoopLayout(
        num_loops=3,
        has_prelude=True,
        has_coda=True,
        variable_depth=True,
    )

    # Only vLLM's selected architecture determines which layout to use.
    base = "Qwen3_5ForConditionalGeneration"
    cfg_mixed = _make_model_config(
        architectures=[], hf_architectures=[base, LOOPED_QWEN_ARCH], looped_qwen={"num_passes": 3}
    )
    cfg_mixed.architecture = base
    with pytest.raises(ValueError, match=base):
        LoopLayout.from_model_config(cfg_mixed)
    cfg_mixed.architecture = LOOPED_QWEN_ARCH
    assert LoopLayout.from_model_config(cfg_mixed) == layout

    cfg_t1 = _make_model_config(looped_qwen={"num_passes": 1})
    layout_t1 = LoopLayout.from_model_config(cfg_t1)
    assert layout_t1 == LoopLayout(
        num_loops=1,
        has_prelude=True,
        has_coda=True,
        variable_depth=False,
    )

    # Reject out-of-range and non-integer num_passes (including 0 and bool).
    for bad in (0, -1, 9, False, True, None):
        with pytest.raises(ValueError, match="num_passes"):
            LoopLayout.from_model_config(_make_model_config(looped_qwen={"num_passes": bad}))

    # Per-field --hf-overrides preserves omitted config.json fields and enforces
    # text_config < top-level < explicit override precedence (including T_max/t_max).
    model_dir = tmp_path / "base_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": [LOOPED_QWEN_ARCH],
                "model_type": "qwen3_5",
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "num_hidden_layers": 64,
                    "looped_qwen": {"num_passes": 3, "t_max": 5},
                },
                "looped_qwen": {"num_passes": 2, "loop_cd_omega": 0.12, "t_max": 4},
            }
        )
    )
    ckpt_file = tmp_path / "ckpt_200.safetensors"
    st_torch.save_file({"dummy": torch.zeros(1)}, str(ckpt_file))
    # Simulate ModelConfig._apply_dict_overrides replacing hf_config.looped_qwen wholesale.
    partial_override = {"looped_qwen": {"ckpt_path": str(ckpt_file), "T_max": 2}}
    cfg_partial = _make_model_config(
        looped_qwen={"ckpt_path": str(ckpt_file), "T_max": 2},
        text_looped_qwen={"num_passes": 3, "t_max": 5},
        model=str(model_dir),
        hf_overrides=partial_override,
    )
    assert LoopLayout.from_model_config(cfg_partial).num_loops == 2
    resolved = resolve_looped_qwen_config(cfg_partial)
    assert resolved.num_passes == 2
    assert resolved.t_max == 2
    assert resolved.ckpt_path == str(ckpt_file.absolute())
    assert resolved.loop_cd_omega == pytest.approx(0.12)

    # Direct config.json file path and explicit text_config overrides are supported.
    cfg_direct_file = _make_model_config(
        looped_qwen={"ckpt_path": str(ckpt_file)},
        text_looped_qwen={"num_passes": 3, "t_max": 5},
        model=str(model_dir / "config.json"),
        hf_overrides={
            "text_config": {"looped_qwen": {"t_max": 6}},
            "looped_qwen": {"ckpt_path": str(ckpt_file)},
        },
    )
    resolved_direct = resolve_looped_qwen_config(cfg_direct_file)
    assert resolved_direct.num_passes == 2
    assert resolved_direct.t_max == 6
    assert resolved_direct.loop_cd_omega == pytest.approx(0.12)

    # Top-level invalid num_passes=0 in config.json is not masked by text_config.num_passes=2.
    bad_dir = tmp_path / "bad_model"
    bad_dir.mkdir()
    (bad_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": [LOOPED_QWEN_ARCH],
                "model_type": "qwen3_5",
                "text_config": {"looped_qwen": {"num_passes": 2}},
                "looped_qwen": {"num_passes": 0},
            }
        )
    )
    cfg_bad_top = _make_model_config(
        looped_qwen={"ckpt_path": str(ckpt_file)},
        text_looped_qwen={"num_passes": 2},
        model=str(bad_dir),
        hf_overrides={"looped_qwen": {"ckpt_path": str(ckpt_file)}},
    )
    with pytest.raises(ValueError, match="num_passes"):
        LoopLayout.from_model_config(cfg_bad_top)


def test_resolve_local_adapter_checkpoint_and_config(tmp_path: Path):
    assert resolve_local_adapter_checkpoint(None) is None
    assert resolve_local_adapter_checkpoint("zero") is None
    with pytest.raises(FileNotFoundError):
        resolve_local_adapter_checkpoint(str(tmp_path / "missing.safetensors"))
    # Non-string or non-"zero" sentinels must not silently enable zero-init.
    for bad_ckpt in (False, 0):
        with pytest.raises(ValueError, match="ckpt_path must be a string"):
            resolve_looped_qwen_config(_make_model_config(looped_qwen={"ckpt_path": bad_ckpt}))
    for bad_sentinel in ("none", "off", "false", "0"):
        with pytest.raises(FileNotFoundError):
            resolve_looped_qwen_config(_make_model_config(looped_qwen={"ckpt_path": bad_sentinel}))

    # Omitting ckpt_path at num_passes > 1 fails unless zero-init is explicitly requested.
    with pytest.raises(ValueError, match="requires a local v3.1 adapter checkpoint"):
        resolve_looped_qwen_config(_make_model_config(looped_qwen={"num_passes": 3}))

    zero_cfg = resolve_looped_qwen_config(
        _make_model_config(looped_qwen={"ckpt_path": "zero", "num_passes": 3})
    )
    assert zero_cfg.ckpt_path is None
    assert zero_cfg.allow_zero_init is True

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

    assert resolve_local_adapter_checkpoint(str(adapter_dir)) == str(ckpt_file.absolute())
    cfg = resolve_looped_qwen_config(
        _make_model_config(looped_qwen={"ckpt_path": str(adapter_dir)})
    )
    assert cfg.ckpt_path == str(ckpt_file.absolute())
    assert cfg.num_passes == 3
    assert cfg.t_max == 4
    assert cfg.effective_max_slot() == 2
    assert cfg.loop_cd_omega == pytest.approx(0.15)

    # Symlinked HF snapshot layout: keep metadata lookup in snapshot dir, not blobs/<hash>.
    blobs_dir = tmp_path / "hf_cache" / "blobs"
    blobs_dir.mkdir(parents=True)
    blob_ckpt = blobs_dir / "deadbeef01"
    blob_meta = blobs_dir / "deadbeef02"
    st_torch.save_file({"dummy": torch.zeros(1)}, str(blob_ckpt))
    blob_meta.write_text(
        json.dumps(
            {
                "T_max": 2,
                "loop_config": {
                    "core_start": 24,
                    "core_end": 40,
                    "lora_alpha": 16.0,
                },
            }
        )
    )
    snap_dir = tmp_path / "hf_cache" / "snapshots" / "rev123"
    snap_v31 = snap_dir / "v3.1"
    snap_v31.mkdir(parents=True)
    snap_ckpt = snap_v31 / "ckpt_200.safetensors"
    snap_meta = snap_v31 / "ckpt_200.json"
    snap_ckpt.symlink_to(os.path.relpath(blob_ckpt, snap_v31))
    snap_meta.symlink_to(os.path.relpath(blob_meta, snap_v31))

    for ckpt_input in (str(snap_ckpt), str(snap_dir)):
        assert resolve_local_adapter_checkpoint(ckpt_input) == str(snap_ckpt.absolute())
        snap_cfg = resolve_looped_qwen_config(
            _make_model_config(looped_qwen={"ckpt_path": ckpt_input})
        )
        assert snap_cfg.ckpt_path == str(snap_ckpt.absolute())
        assert snap_cfg.t_max == 2
        assert snap_cfg.lora_alpha == pytest.approx(16.0)

    # Lowercase model override t_max=2 beats adapter top-level T_max=4 after normalization.
    cfg_t_max_override = resolve_looped_qwen_config(
        _make_model_config(looped_qwen={"ckpt_path": str(adapter_dir), "t_max": 2})
    )
    assert cfg_t_max_override.t_max == 2
    cfg_upper_override = resolve_looped_qwen_config(
        _make_model_config(looped_qwen={"ckpt_path": str(adapter_dir), "T_max": 6})
    )
    assert cfg_upper_override.t_max == 6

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


def test_config_resolution_reuses_cached_overrides_and_try_get_local_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from vllm.transformers_utils import repo_utils

    cached_cfg_file = tmp_path / "cached_config.json"
    cached_cfg_file.write_text(
        json.dumps(
            {
                "architectures": [LOOPED_QWEN_ARCH],
                "looped_qwen": {"num_passes": 2, "loop_cd_omega": 0.11},
            }
        )
    )
    ckpt_file = tmp_path / "ckpt_200.safetensors"
    st_torch.save_file({"dummy": torch.zeros(1)}, str(ckpt_file))

    calls: list[tuple[str | Path, str, str | None]] = []

    def _fake_try_get_local_file(
        model: str | Path, file_name: str, revision: str | None = "main"
    ) -> Path | object | None:
        calls.append((model, file_name, revision))
        if str(model) == "org/cached-qwen":
            return cached_cfg_file
        return object()  # Non-Path sentinel like _CACHED_NO_EXIST

    monkeypatch.setattr(repo_utils, "try_get_local_file", _fake_try_get_local_file)

    mc = _make_model_config(
        looped_qwen={"ckpt_path": str(ckpt_file)},
        model="org/cached-qwen",
        hf_overrides={"looped_qwen": {"ckpt_path": str(ckpt_file)}},
    )
    assert LoopLayout.from_model_config(mc).num_loops == 2
    resolved_1 = resolve_looped_qwen_config(mc)
    resolved_2 = resolve_looped_qwen_config(mc)
    # config.json lookup ran only once across LoopLayout + model init + repeated resolve.
    assert calls == [("org/cached-qwen", "config.json", None)]
    assert resolved_1.num_passes == 2
    assert resolved_1.loop_cd_omega == pytest.approx(0.11)
    assert resolved_2 == resolved_1

    # Mutating a returned copy does not corrupt the cached config on model_config.
    resolved_1.num_passes = 99
    assert resolve_looped_qwen_config(mc).num_passes == 2

    # Non-Path sentinel (e.g. _CACHED_NO_EXIST) safely falls back to defaults.
    mc_missing = _make_model_config(
        looped_qwen={"ckpt_path": str(ckpt_file)},
        model="org/not-in-cache",
        hf_overrides={"looped_qwen": {"ckpt_path": str(ckpt_file)}},
    )
    assert LoopLayout.from_model_config(mc_missing).num_loops == 3
    assert resolve_looped_qwen_config(mc_missing).num_passes == 3
    assert len(calls) == 2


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

    # CrossPassMixer residual fusion matches pre-added x + residual on CPU.
    torch.manual_seed(1)
    mx = PreFoldedCrossPassMixer(16, 4)
    mx.load_from_ckpt(
        {
            "core_steps.0.mixer.gamma": torch.randn(16) * 0.02,
            "core_steps.0.mixer.delta_kappa": torch.randn(16) * 0.02,
            "core_steps.0.mixer.gamma_pass": torch.randn(2, 16) * 0.01,
            "core_steps.0.mixer.gamma_rem": torch.randn(2, 16) * 0.01,
            "core_steps.0.mixer.dkappa_pass": torch.randn(2, 16) * 0.01,
            "core_steps.0.mixer.dkappa_rem": torch.randn(2, 16) * 0.01,
            "core_steps.0.mixer.norm.weight": torch.ones(16) + 0.01 * torch.randn(16),
            "core_steps.0.mixer.mix_a": torch.randn(4, 16) * 0.05,
            "core_steps.0.mixer.mix_b": torch.randn(16, 4) * 0.05,
        },
        step_idx=0,
        p_idx=0,
        rem_idx=1,
        dev=torch.device("cpu"),
    )
    x = torch.randn(3, 16, dtype=torch.bfloat16)
    res = torch.randn(3, 16, dtype=torch.bfloat16)
    mp = torch.randn(3, 16, dtype=torch.bfloat16)
    torch.testing.assert_close(
        mx(x, mp, residual=res),
        mx(x + res, mp),
        atol=1e-2,
        rtol=1e-2,
    )


@pytest.mark.gpu
def test_triton_fused_adapters_parity_and_cudagraph():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda:0")
    hidden, rank, n_layers = 256, 32, 3
    torch.manual_seed(42)

    ckpt: dict[str, torch.Tensor] = {
        "workspace_entry.g_state_base": torch.randn(hidden) * 0.02,
        "workspace_entry.g_mix_base": torch.randn(hidden) * 0.02,
        "workspace_entry.g_state_pass": torch.randn(2, hidden) * 0.01,
        "workspace_entry.g_state_rem": torch.randn(2, hidden) * 0.01,
        "workspace_entry.g_mix_pass": torch.randn(2, hidden) * 0.01,
        "workspace_entry.g_mix_rem": torch.randn(2, hidden) * 0.01,
        "workspace_entry.norm_s.weight": torch.ones(hidden) + 0.02 * torch.randn(hidden),
        "workspace_entry.norm_a.weight": torch.ones(hidden) + 0.02 * torch.randn(hidden),
        "workspace_entry.entry_a": torch.randn(rank, hidden * 2) * 0.02,
        "workspace_entry.entry_b": torch.randn(hidden, rank) * 0.02,
    }
    for i in range(n_layers):
        pfx = f"core_steps.{i}.mixer."
        ckpt.update(
            {
                f"{pfx}gamma": torch.randn(hidden) * 0.02,
                f"{pfx}delta_kappa": torch.randn(hidden) * 0.02,
                f"{pfx}gamma_pass": torch.randn(2, hidden) * 0.01,
                f"{pfx}gamma_rem": torch.randn(2, hidden) * 0.01,
                f"{pfx}dkappa_pass": torch.randn(2, hidden) * 0.01,
                f"{pfx}dkappa_rem": torch.randn(2, hidden) * 0.01,
                f"{pfx}norm.weight": torch.ones(hidden) + 0.02 * torch.randn(hidden),
                f"{pfx}mix_a": torch.randn(rank, hidden) * 0.02,
                f"{pfx}mix_b": torch.randn(hidden, rank) * 0.02,
            }
        )

    we = PreFoldedWorkspaceEntry(hidden, rank)
    we.load_from_ckpt(ckpt, p_idx=0, rem_idx=1, dev=dev, dtype=torch.bfloat16)
    mixers = []
    for i in range(n_layers):
        mx = PreFoldedCrossPassMixer(hidden, rank)
        mx.load_from_ckpt(ckpt, step_idx=i, p_idx=0, rem_idx=1, dev=dev, dtype=torch.bfloat16)
        mixers.append(mx)
    stacked_a = torch.cat([mx._mix_a_eff_t for mx in mixers], dim=1).contiguous()

    anchor = torch.randn(16, hidden, device=dev, dtype=torch.bfloat16)
    m_prev = torch.randn(16, hidden, device=dev, dtype=torch.bfloat16)
    m_ref = torch.randn(16, hidden, device=dev, dtype=torch.bfloat16)
    residual = torch.randn(16, hidden, device=dev, dtype=torch.bfloat16)
    cd_mask = (torch.arange(16, device=dev) % 2) == 0

    def _run_fused(a_in, mp_in, res_in, ref_in, mask_in):
        x = we(a_in, mp_in)
        mids = project_cross_pass_mids(mp_in, stacked_a, eps=mixers[0].norm.eps)
        for i, mx in enumerate(mixers):
            r = res_in if i > 0 else None
            x = mx(x, mp_in, residual=r, precomputed_mid=mids[:, i * rank : (i + 1) * rank])
        return apply_loopcd_hidden(x, ref_in, omega=0.15, token_mask=mask_in)

    def _run_ref(a_in, mp_in, res_in, ref_in, mask_in):
        we._has_fused_cache = False
        for mx in mixers:
            mx._has_fused_cache = False
        try:
            x = we(a_in, mp_in)
            for i, mx in enumerate(mixers):
                r = res_in if i > 0 else None
                x = mx(x, mp_in, residual=r)
            mf = x.float()
            h_raw = mf + 0.15 * (mf - ref_in.float())
            h_cd = h_raw * (
                torch.sqrt(torch.mean(mf * mf, dim=-1, keepdim=True) + 1e-6)
                / torch.sqrt(torch.mean(h_raw * h_raw, dim=-1, keepdim=True) + 1e-6)
            )
            return torch.where(mask_in.unsqueeze(-1), h_cd, mf).to(x.dtype)
        finally:
            we._has_fused_cache = True
            for mx in mixers:
                mx._has_fused_cache = True

    with torch.inference_mode():
        fused_out = _run_fused(anchor, m_prev, residual, m_ref, cd_mask)
        ref_out = _run_ref(anchor, m_prev, residual, m_ref, cd_mask)
        torch.testing.assert_close(fused_out, ref_out, atol=2e-2, rtol=2e-2)
        # Masked-off rows in LoopCD remain exact.
        cd_fused = apply_loopcd_hidden(m_prev, m_ref, omega=0.15, token_mask=cd_mask)
        assert torch.equal(cd_fused[~cd_mask], m_prev[~cd_mask])

        # CUDA Graph capture + replay with mutated inputs.
        g_a = anchor.clone()
        g_mp = m_prev.clone()
        g_res = residual.clone()
        g_ref = m_ref.clone()
        g_mask = cd_mask.clone()
        # Warmup on capture stream
        _ = _run_fused(g_a, g_mp, g_res, g_ref, g_mask)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = _run_fused(g_a, g_mp, g_res, g_ref, g_mask)
        g_a.copy_(torch.randn_like(g_a))
        g_mp.copy_(torch.randn_like(g_mp))
        g_res.copy_(torch.randn_like(g_res))
        g_ref.copy_(torch.randn_like(g_ref))
        g_mask.copy_(~g_mask)
        graph.replay()
        expected = _run_fused(g_a, g_mp, g_res, g_ref, g_mask)
        torch.testing.assert_close(g_out, expected, atol=0.0, rtol=0.0)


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

    _add_lora("coda.0.self_attn.q_proj", hidden, 16, cond=False)
    _add_lora("coda.0.self_attn.k_proj", hidden, 4, cond=False)
    _add_lora("coda.0.self_attn.v_proj", hidden, 4, cond=False)
    _add_lora("coda.0.self_attn.o_proj", hidden, hidden, cond=False)
    _add_lora("coda.0.mlp.up_proj", hidden, inter, cond=False)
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

    # Re-calling load_loop_adapters() once loaded is a safe no-op.
    model.load_loop_adapters()
    assert isinstance(base_coda0.self_attn.o_proj, SlicedLoRALinear)

    # Reject partially missing checkpoint missing an entire required LoRA projection pair.
    partial_tensors = st_torch.load_file(str(ckpt_path), device="cpu")
    for suffix in ("lora_a", "lora_b", "pass_delta", "rem_delta"):
        partial_tensors.pop(f"core_steps.0.layer.mlp.up_proj.{suffix}")
    partial_ckpt = tmp_path / "partial.safetensors"
    st_torch.save_file(partial_tensors, str(partial_ckpt))
    model._loop_adapters_loaded = False
    model.loop_cfg.ckpt_path = str(partial_ckpt)
    with pytest.raises(ValueError, match="Missing required v3.1 LoRA projection"):
        model.load_loop_adapters()

    # Reject empty/corrupt checkpoint missing required workspace keys on fresh load.
    bad_ckpt = tmp_path / "bad.safetensors"
    st_torch.save_file({"unrelated": torch.zeros(1)}, str(bad_ckpt))
    model._loop_adapters_loaded = False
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
@torch.inference_mode()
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


@torch.inference_mode()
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


@torch.inference_mode()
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

    # Mixed last_core unpack at depth=1 (ep=2): continuing span skips m_penult clone,
    # terminal span keeps m_penult and drops anchor.
    sp_depth1 = (
        LoopSpan("r1", 1, 1, 1, last_core=True),
        LoopSpan("r2", 2, 1, 1, last_core=False),
    )
    # Seed r1 & r2 at depth=1 via unpack of depth=0 first.
    step_d1 = LoopExecution(LoopOp.CORE, sp_depth1, states, drafts)
    step_d1.ordered_spans = sp_depth1
    step_d1.prepared_batch = prepared
    # Put r2 into states from r1's slice so we test mixed depth=1 unpack directly.
    st_r1_src = states["r1"].pop(1)
    assert isinstance(st_r1_src, _LoopedQwenState)
    assert st_r1_src.anchor is not None and st_r1_src.m_prev is not None
    states["r1"][1] = _LoopedQwenState(st_r1_src.anchor[:1], st_r1_src.m_prev[:1], None, 1)
    states["r2"] = {2: _LoopedQwenState(st_r1_src.anchor[1:2], st_r1_src.m_prev[1:2], None, 1)}
    tok = loop_execution.set(step_d1)
    try:
        model(ids[1:], pos[1:])
    finally:
        loop_execution.reset(tok)
    prepared.unpack_state()
    st_term = states["r1"][1]
    st_cont = states["r2"][2]
    assert isinstance(st_term, _LoopedQwenState)
    assert st_term.anchor is None and st_term.m_prev is not None and st_term.m_penult is not None
    assert isinstance(st_cont, _LoopedQwenState)
    assert st_cont.anchor is not None and st_cont.m_prev is not None and st_cont.m_penult is None

    # Finish r2 through CORE(2) and CODA and check parity on row 2.
    sp_d2 = (LoopSpan("r2", 2, 1, 2, last_core=True),)
    step_d2 = LoopExecution(LoopOp.CORE, sp_d2, states, drafts)
    step_d2.ordered_spans = sp_d2
    tok = loop_execution.set(step_d2)
    try:
        model(ids[2:], pos[2:])
    finally:
        loop_execution.reset(tok)
    coda_sp = (LoopSpan("r2", 2, 1, 2),)
    step_coda = LoopExecution(LoopOp.CODA, coda_sp, states, drafts)
    step_coda.ordered_spans = coda_sp
    tok = loop_execution.set(step_coda)
    try:
        out_r2 = model(ids[2:], pos[2:])
    finally:
        loop_execution.reset(tok)
    torch.testing.assert_close(out_r2, expected[2:], atol=1e-6, rtol=1e-6)


@torch.inference_mode()
def test_eager_coda_skips_loopcd_below_min_passes_while_full_graph_keeps_mask(monkeypatch):
    from vllm.config.compilation import CUDAGraphMode

    model = _build_synthetic_loop_qwen(hidden=16, num_passes=3)
    calls: list[torch.Tensor | None] = []
    orig_apply = apply_loopcd_hidden

    def _spy(m_prev, m_ref, *, omega=0.15, token_mask=None):
        calls.append(token_mask)
        return orig_apply(m_prev, m_ref, omega=omega, token_mask=token_mask)

    monkeypatch.setattr("vllm_rlt.models.looped_qwen35.model.apply_loopcd_hidden", _spy)

    ids = torch.tensor([5, 8], dtype=torch.long)
    pos = torch.tensor([0, 1], dtype=torch.long)
    pre_spans = (LoopSpan("a", 0, 1, 0), LoopSpan("b", 1, 1, 0))
    core_spans = (LoopSpan("a", 0, 1, 0, last_core=True), LoopSpan("b", 1, 1, 0, last_core=True))
    coda_spans = (LoopSpan("a", 0, 1, 0), LoopSpan("b", 1, 1, 0))

    # 1. Eager unpacked path (ep=1 < min_cd_passes=3): skips apply_loopcd_hidden completely.
    states: dict[str, dict[int, object]] = {}
    drafts: dict[str, dict[int, object]] = {}
    for op, sp in (
        (LoopOp.PRELUDE, pre_spans),
        (LoopOp.CORE, core_spans),
        (LoopOp.CODA, coda_spans),
    ):
        step = LoopExecution(op, sp, states, drafts)
        step.ordered_spans = sp
        tok = loop_execution.set(step)
        try:
            model(ids, pos)
        finally:
            loop_execution.reset(tok)
    assert calls == []

    # 2. Eager uniform packed_state path (ep=1 < 3): also skips apply_loopcd_hidden.
    prepared = PreparedBatch(
        row_keys=(),
        descriptor=SimpleNamespace(),  # type: ignore[arg-type]
        input_batch=SimpleNamespace(),  # type: ignore[arg-type]
        keep_model_state=True,
    )
    for op, sp in (
        (LoopOp.PRELUDE, pre_spans),
        (LoopOp.CORE, core_spans),
        (LoopOp.CODA, coda_spans),
    ):
        step = LoopExecution(op, sp, states, drafts)
        step.ordered_spans = sp
        step.prepared_batch = prepared
        tok = loop_execution.set(step)
        try:
            model(ids, pos)
        finally:
            loop_execution.reset(tok)
    assert calls == []

    # 3. FULL graph mode retains bool mask input layout even when all spans are below min_cd_passes.
    recorded_args: list[tuple[Any, ...]] = []

    class _FakeGraphMgr:
        def __init__(self, sizes: tuple[int, ...]) -> None:
            self.sizes = set(sizes)

        def mode_for(self, _step: LoopExecution) -> CUDAGraphMode:
            return CUDAGraphMode.FULL

        def run(self, variant, step, fn, *inputs, **kwargs):
            recorded_args.append((variant, kwargs["positions_index"], len(inputs), inputs))
            return fn(*inputs), True

    # 3. Uncaptured size under FULL mode falls back to eager and still skips LoopCD.
    uncaptured_mgr = _FakeGraphMgr(sizes=(1,))
    for op, sp in (
        (LoopOp.PRELUDE, pre_spans),
        (LoopOp.CORE, core_spans),
        (LoopOp.CODA, coda_spans),
    ):
        step = LoopExecution(op, sp, states, drafts, uncaptured_mgr)  # type: ignore[arg-type]
        step.ordered_spans = sp
        tok = loop_execution.set(step)
        try:
            model(ids, pos)
        finally:
            loop_execution.reset(tok)
    assert recorded_args == []
    assert calls == []

    # 4. Captured FULL graph size retains bool mask input layout:
    #    - on eager fallback (not capturing), LoopCD is still skipped;
    #    - during graph capture, the bool mask reaches apply_loopcd_hidden.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fake_mgr = _FakeGraphMgr(sizes=(2,))
    for op, sp in (
        (LoopOp.PRELUDE, pre_spans),
        (LoopOp.CORE, core_spans),
        (LoopOp.CODA, coda_spans),
    ):
        step = LoopExecution(op, sp, states, drafts, fake_mgr)  # type: ignore[arg-type]
        step.ordered_spans = sp
        tok = loop_execution.set(step)
        try:
            model(ids, pos)
        finally:
            loop_execution.reset(tok)
    # PRELUDE: (stack, pos, ids); CORE: (stack, pos); CODA: (stack, pos, cd_mask)
    assert [(v, pos_idx, n) for v, pos_idx, n, _ in recorded_args] == [
        (("prelude", "ids"), 1, 3),
        (("core", 0), 1, 2),
        (("coda",), 1, 3),
    ]
    assert calls == []

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    for op, sp in (
        (LoopOp.PRELUDE, pre_spans),
        (LoopOp.CORE, core_spans),
        (LoopOp.CODA, coda_spans),
    ):
        step = LoopExecution(op, sp, states, drafts, fake_mgr)  # type: ignore[arg-type]
        step.ordered_spans = sp
        tok = loop_execution.set(step)
        try:
            model(ids, pos)
        finally:
            loop_execution.reset(tok)
    assert len(calls) == 1 and calls[0] is not None and not calls[0].any()


@torch.inference_mode()
def test_split_prefill_coda_slices_and_retains_remainder():
    model = _build_synthetic_loop_qwen(hidden=16, num_passes=3)
    ids = torch.tensor([2, 4, 6, 8], dtype=torch.long)
    pos = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    expected = model.model.forward(ids, pos)

    states: dict[str, dict[int, object]] = {}
    drafts: dict[str, dict[int, object]] = {}

    def _run(op: LoopOp, spans: tuple[LoopSpan, ...], cur_ids: torch.Tensor, cur_pos: torch.Tensor):
        step = LoopExecution(op, spans, states, drafts)
        step.ordered_spans = spans
        tok = loop_execution.set(step)
        try:
            return model(cur_ids, cur_pos)
        finally:
            loop_execution.reset(tok)

    _run(LoopOp.PRELUDE, (LoopSpan("p", 0, 4, 0, prefill=True),), ids, pos)
    for d in range(3):
        _run(LoopOp.CORE, (LoopSpan("p", 0, 4, d, prefill=True, last_core=d == 2),), ids, pos)

    out1 = _run(
        LoopOp.CODA,
        (LoopSpan("p", 0, 3, 2, prefill=True, coda_remainder=1),),
        ids[:3],
        pos[:3],
    )
    assert 3 in states["p"]
    out2 = _run(LoopOp.CODA, (LoopSpan("p", 3, 1, 2, prefill=True),), ids[3:], pos[3:])
    assert states == {}
    torch.testing.assert_close(torch.cat([out1, out2], dim=0), expected, atol=1e-6, rtol=1e-6)


def test_prepare_cached_attn_metadata_reuses_and_invalidates():
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker.loop_execution import prepare_cached_attn_metadata

    input_batch = SimpleNamespace()
    block_tables = (torch.zeros(1, dtype=torch.int32),)
    slot_mappings = torch.zeros(1, dtype=torch.int64)
    prepared = PreparedBatch(
        row_keys=(),
        descriptor=SimpleNamespace(cg_mode=CUDAGraphMode.FULL),  # type: ignore[arg-type]
        input_batch=input_batch,  # type: ignore[arg-type]
        attn_inputs=(block_tables, slot_mappings),
    )
    step = LoopExecution(LoopOp.CORE, (), {}, {})
    step.prepared_batch = prepared
    step.cudagraph_mode_override = CUDAGraphMode.FULL

    builds: list[CUDAGraphMode] = []

    def _build(mode: CUDAGraphMode) -> dict[str, Any]:
        builds.append(mode)
        return {"mode": mode, "n": len(builds)}

    first = prepare_cached_attn_metadata(
        step,
        input_batch,  # type: ignore[arg-type]
        CUDAGraphMode.NONE,
        block_tables,
        slot_mappings,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
        build=_build,
    )
    second = prepare_cached_attn_metadata(
        step,
        input_batch,  # type: ignore[arg-type]
        CUDAGraphMode.NONE,
        block_tables,
        slot_mappings,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
        build=_build,
    )
    assert first is second
    assert builds == [CUDAGraphMode.FULL]

    # Changing slot_mappings invalidates both attn_metadata and graph_cache.
    prepared.graph_cache = object()  # type: ignore[assignment]
    third = prepare_cached_attn_metadata(
        step,
        input_batch,  # type: ignore[arg-type]
        CUDAGraphMode.NONE,
        block_tables,
        torch.zeros(1, dtype=torch.int64),
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
        build=_build,
    )
    assert third is not first
    assert prepared.attn_metadata is None
    assert prepared.graph_cache is None
    assert builds == [CUDAGraphMode.FULL, CUDAGraphMode.FULL]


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
            "cache_config": SimpleNamespace(use_replayssm=False, enable_prefix_caching=False),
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
        _validate_runtime_config(
            _cfg(cache_config=SimpleNamespace(use_replayssm=True, enable_prefix_caching=False))
        )
    with pytest.raises(ValueError, match="prefix caching"):
        _validate_runtime_config(
            _cfg(cache_config=SimpleNamespace(use_replayssm=False, enable_prefix_caching=True))
        )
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


def test_unified_coda_decoupled_from_prefill_pipeline_single_switch(
    scheduler_config_factory,
    scheduler_factory,
):
    from tests.plugin._scheduler_helpers import complete, request
    from vllm_rlt.core.scheduler import LoopScheduler

    # 1. Inkling with shared_kv=True (_mixed_prefill_core=False) obeys unified_coda.
    inkling_on = scheduler_factory(shared_kv=True, runtime_overrides={"unified_coda": True})
    assert not inkling_on._mixed_prefill_core
    assert inkling_on._unified_coda
    inkling_off = scheduler_factory(shared_kv=True, runtime_overrides={"unified_coda": False})
    assert not inkling_off._unified_coda

    # 2. Models without CODA (Ouro) keep _unified_coda disabled.
    ouro = scheduler_factory(ouro=True)
    assert not ouro._unified_coda

    # 3. Looped Qwen obeys the same LoopRuntimeConfig.unified_coda switch without prefill pipeline.
    text_cfg = SimpleNamespace(
        model_type="qwen3_5_text",
        num_hidden_layers=64,
        looped_qwen={"num_passes": 3},
    )
    config, kv_config = scheduler_config_factory(
        architecture=LOOPED_QWEN_ARCH,
        text_config=text_cfg,
        max_num_seqs=8,
        max_num_batched_tokens=64,
        prefix=False,
    )
    config.model_config.hf_config = SimpleNamespace(
        architectures=[LOOPED_QWEN_ARCH],
        model_type="qwen3_5",
        looped_qwen={"num_passes": 3},
    )
    scheduler = LoopScheduler(config, kv_config, None, 4, None)  # type: ignore[arg-type]
    assert not scheduler._mixed_prefill_core
    assert scheduler._unified_coda

    from unittest.mock import patch

    from vllm_rlt.config import LoopRuntimeConfig

    with patch.object(
        LoopRuntimeConfig,
        "from_additional_config",
        return_value=LoopRuntimeConfig(unified_coda=False),
    ):
        qwen_off = LoopScheduler(config, kv_config, None, 4, None)  # type: ignore[arg-type]
    assert not qwen_off._unified_coda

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


def test_looped_qwen_rejects_invalid_request_options(scheduler_config_factory):
    from tests.plugin._scheduler_helpers import request
    from vllm_rlt.core.scheduler import LoopScheduler

    text_cfg = SimpleNamespace(
        model_type="qwen3_5_text",
        num_hidden_layers=64,
        looped_qwen={"num_passes": 3},
    )
    config_ok, kv_ok = scheduler_config_factory(
        architecture=LOOPED_QWEN_ARCH, text_config=text_cfg, prefix=False
    )
    config_ok.model_config.hf_config = SimpleNamespace(
        architectures=[LOOPED_QWEN_ARCH],
        model_type="qwen3_5",
        looped_qwen={"num_passes": 3},
    )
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
        architecture=LOOPED_QWEN_ARCH,
        text_config=text_cfg,
        additional_config=additional_config,
        prefix=False,
    )
    config.model_config.hf_config = SimpleNamespace(
        architectures=[LOOPED_QWEN_ARCH],
        model_type="qwen3_5",
        looped_qwen={"num_passes": 3},
    )
    with pytest.raises(ValueError, match="This model does not support RLT self-speculation."):
        LoopScheduler(config, kv_config, None, 4, None)  # type: ignore[arg-type]
