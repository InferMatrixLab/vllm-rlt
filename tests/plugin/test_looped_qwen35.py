"""Unit and synthetic integration tests for Looped Qwen3.8-27B (v3.1) in vLLM-RLT."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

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
)
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution


def _make_model_config(
    *,
    architectures: list[str] | None = None,
    looped_qwen: dict | None = None,
    num_hidden_layers: int = 64,
):
    text_cfg = SimpleNamespace(
        model_type="qwen3_5_text",
        num_hidden_layers=num_hidden_layers,
        looped_qwen=looped_qwen,
    )
    hf_cfg = SimpleNamespace(
        architectures=architectures or [LOOPED_QWEN_ARCH],
        model_type="qwen3_5",
        looped_qwen=looped_qwen,
    )
    return SimpleNamespace(
        architectures=architectures or [LOOPED_QWEN_ARCH],
        hf_config=hf_cfg,
        hf_text_config=text_cfg,
    )


def test_loop_layout_recognizes_looped_qwen(monkeypatch):
    monkeypatch.delenv("VLLM_LOOPED_NUM_PASSES", raising=False)
    cfg = _make_model_config(looped_qwen={"num_passes": 3})
    assert is_looped_qwen_model_config(cfg)
    layout = LoopLayout.from_model_config(cfg)
    assert layout == LoopLayout(
        num_loops=3, has_prelude=True, has_coda=True, variable_depth=True, unified_coda=True
    )

    cfg_t1 = _make_model_config(looped_qwen={"num_passes": 1})
    layout_t1 = LoopLayout.from_model_config(cfg_t1)
    assert layout_t1 == LoopLayout(
        num_loops=1, has_prelude=True, has_coda=True, variable_depth=False, unified_coda=True
    )

    monkeypatch.setenv("VLLM_LOOPED_NUM_PASSES", "2")
    assert LoopLayout.from_model_config(cfg).num_loops == 2


def test_resolve_local_adapter_checkpoint_and_config(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("VLLM_LOOPED_CKPT", raising=False)
    monkeypatch.delenv("VLLM_LOOPED_NUM_PASSES", raising=False)
    monkeypatch.delenv("VLLM_LOOPED_CD_OMEGA", raising=False)

    assert resolve_local_adapter_checkpoint(None) is None
    assert resolve_local_adapter_checkpoint("none") is None
    with pytest.raises(FileNotFoundError):
        resolve_local_adapter_checkpoint(str(tmp_path / "missing.safetensors"))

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

    assert resolve_local_adapter_checkpoint(str(adapter_dir)) == str(ckpt_file.resolve())
    cfg = resolve_looped_qwen_config(
        _make_model_config(looped_qwen={"ckpt_path": str(adapter_dir)})
    )
    assert cfg.ckpt_path == str(ckpt_file.resolve())
    assert cfg.num_passes == 3
    assert cfg.t_max == 4
    assert cfg.effective_max_slot() == 2
    assert cfg.loop_cd_omega == pytest.approx(0.15)


def test_sliced_lora_linear_fused_matches_reference():
    torch.manual_seed(0)
    base = nn.Linear(16, 24, bias=False, dtype=torch.bfloat16)
    a0 = torch.randn(16, 4, dtype=torch.bfloat16) * 0.1
    b0 = torch.randn(4, 8, dtype=torch.bfloat16) * 0.1
    a1 = torch.randn(16, 4, dtype=torch.bfloat16) * 0.1
    b1 = torch.randn(4, 10, dtype=torch.bfloat16) * 0.1
    slices = [(0, 8, a0, b0), (12, 22, a1, b1)]

    fast = SlicedLoRALinear(base, slices)
    assert fast._has_fused

    x = torch.randn(5, 16, dtype=torch.bfloat16)
    expected = base(x).float().clone()
    expected[:, 0:8] += (x.float() @ a0.float()) @ b0.float()
    expected[:, 12:22] += (x.float() @ a1.float()) @ b1.float()
    torch.testing.assert_close(fast(x), expected.to(torch.bfloat16), atol=2e-2, rtol=2e-2)


def test_fold_lora_pair_and_loopcd():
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

    m_prev = torch.randn(4, 16)
    m_ref = torch.randn(4, 16)
    mask = torch.tensor([True, False, True, False])
    out = apply_loopcd_hidden(m_prev, m_ref, omega=0.15, token_mask=mask)
    assert torch.equal(out[1], m_prev[1])
    assert torch.equal(out[3], m_prev[3])
    assert not torch.equal(out[0], m_prev[0])


class _DummyDecoderLayer(nn.Module):
    """Lightweight deterministic layer mimicking Qwen3_5DecoderLayer's (h, r) contract."""

    def __init__(self, hidden: int, scale: float) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(hidden) * scale)

    def forward(
        self,
        *,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = hidden_states if residual is None else hidden_states + residual
        pos_bias = (positions[-1] if positions.ndim == 2 else positions).to(hidden_states.dtype)
        delta = self.proj(residual) + pos_bias.unsqueeze(-1) * 1e-3
        return delta, residual


class _DummyNorm(nn.Module):
    def forward(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = hidden_states if residual is None else hidden_states + residual
        return out * 0.5, out


def _build_synthetic_loop_qwen(*, hidden: int = 16, num_passes: int = 3) -> LoopQwen3_5ForCausalLM:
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
    )
    model = object.__new__(LoopQwen3_5Model)
    nn.Module.__init__(model)
    model.loop_cfg = loop_cfg
    model.embed_tokens = nn.Embedding(64, hidden)
    model.layers = nn.ModuleList([_DummyDecoderLayer(hidden, 0.05 * (i + 1)) for i in range(6)])
    model.norm = _DummyNorm()
    model.loop_pass_layers = nn.ModuleList()
    model.workspace_entries = nn.ModuleList()
    model.cross_pass_mixers = nn.ModuleList()
    for p in range(1, num_passes):
        pass_layers = nn.ModuleList([_DummyDecoderLayer(hidden, 0.07 * (p + i)) for i in range(2)])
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


def test_stepwise_loop_ops_match_full_forward_exactly():
    model = _build_synthetic_loop_qwen(hidden=16, num_passes=3)
    input_ids = torch.tensor([3, 7, 11, 15], dtype=torch.long)
    # Use 2D MRoPE positions (3, S) to match Qwen3_5 runtime geometry.
    positions = torch.arange(4, dtype=torch.long).unsqueeze(0).expand(3, 4)

    expected = model(input_ids, positions)

    states: dict[str, dict[int, object]] = {}
    drafts: dict[str, dict[int, object]] = {}

    # Pad positions by 2 extra dummy tokens to also verify padded graph geometry.
    padded_ids = torch.cat([input_ids, torch.zeros(2, dtype=torch.long)])
    padded_pos = torch.cat([positions, torch.zeros((3, 2), dtype=torch.long)], dim=1)

    for op, depth in (
        (LoopOp.PRELUDE, 0),
        (LoopOp.CORE, 0),
        (LoopOp.CORE, 1),
        (LoopOp.CORE, 2),
        (LoopOp.CODA, 2),
    ):
        cur_span = LoopSpan("req-1", token_start=0, token_count=4, depth=depth, prefill=True)
        step = LoopExecution(op, (cur_span,), states, drafts)
        step.ordered_spans = (cur_span,)
        tok = loop_execution.set(step)
        try:
            out = model(padded_ids, padded_pos)
        finally:
            loop_execution.reset(tok)

    torch.testing.assert_close(out[:4], expected, atol=1e-6, rtol=1e-6)
    assert states == {}


def test_mixed_dynamic_depths_in_shared_coda_batch():
    model = _build_synthetic_loop_qwen(hidden=16, num_passes=3)
    ids_a = torch.tensor([5], dtype=torch.long)
    ids_b = torch.tensor([9], dtype=torch.long)
    pos_a = torch.tensor([4], dtype=torch.long)
    pos_b = torch.tensor([4], dtype=torch.long)

    ref_b = model(ids_b, pos_b)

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

    sp_a0 = LoopSpan("req-a", 4, 1, 0)
    sp_b0 = LoopSpan("req-b", 4, 1, 0)
    _run(LoopOp.PRELUDE, (sp_a0, sp_b0), torch.cat([ids_a, ids_b]), torch.cat([pos_a, pos_b]))
    _run(LoopOp.CORE, (sp_a0, sp_b0), torch.cat([ids_a, ids_b]), torch.cat([pos_a, pos_b]))
    _run(LoopOp.CORE, (LoopSpan("req-b", 4, 1, 1),), ids_b, pos_b)
    _run(LoopOp.CORE, (LoopSpan("req-b", 4, 1, 2),), ids_b, pos_b)

    coda_out = _run(
        LoopOp.CODA,
        (LoopSpan("req-a", 4, 1, 0), LoopSpan("req-b", 4, 1, 2)),
        torch.cat([ids_a, ids_b]),
        torch.cat([pos_a, pos_b]),
    )
    torch.testing.assert_close(coda_out[1:2], ref_b, atol=1e-6, rtol=1e-6)
    assert states == {}


def test_real_v31_adapter_weights_load_into_modules():
    ckpt = Path("/home/wangfuyin/hub/Looped-Qwen3.8-27B/v3.1/ckpt_200.safetensors")
    if not ckpt.is_file():
        pytest.skip("local Looped-Qwen3.8-27B v3.1 adapter checkpoint not present")
    tensors = st_torch.load_file(str(ckpt), device="cpu")
    we = PreFoldedWorkspaceEntry(5120, 128)
    we.load_from_ckpt(tensors, p_idx=0, rem_idx=1, dev=torch.device("cpu"), max_slot=2)
    assert torch.isfinite(we.gs_eff).all()
    assert we.gs_eff.abs().sum().item() > 0.0

    mx = PreFoldedCrossPassMixer(5120, 128)
    mx.load_from_ckpt(tensors, step_idx=0, p_idx=0, rem_idx=1, dev=torch.device("cpu"), max_slot=2)
    assert torch.isfinite(mx.g_eff).all()
    assert mx.mix_a_t.abs().sum().item() > 0.0


def test_prepared_batch_packed_state_matches_unpacked_and_unpacks_cleanly():
    from vllm_rlt.models.looped_qwen35.model_state import LoopQwen3_5ModelState
    from vllm_rlt.worker.loop_execution import PreparedBatch

    assert LoopQwen3_5ForCausalLM.get_model_state_cls() is LoopQwen3_5ModelState

    model = _build_synthetic_loop_qwen(hidden=16, num_passes=3)
    input_ids = torch.tensor([3, 7, 11, 15], dtype=torch.long)
    positions = torch.arange(4, dtype=torch.long)
    expected = model(input_ids, positions)

    states: dict[str, dict[int, object]] = {}
    drafts: dict[str, dict[int, object]] = {}
    prepared = PreparedBatch(
        row_keys=(("req-1", 0, 0, 4, True),),
        descriptor=SimpleNamespace(),  # type: ignore[arg-type]
        input_batch=SimpleNamespace(),  # type: ignore[arg-type]
        keep_model_state=True,
    )

    for op, depth in (
        (LoopOp.PRELUDE, 0),
        (LoopOp.CORE, 0),
        (LoopOp.CORE, 1),
        (LoopOp.CORE, 2),
        (LoopOp.CODA, 2),
    ):
        cur_span = LoopSpan("req-1", token_start=0, token_count=4, depth=depth, prefill=True)
        step = LoopExecution(op, (cur_span,), states, drafts)
        step.ordered_spans = (cur_span,)
        step.prepared_batch = prepared
        tok = loop_execution.set(step)
        try:
            out = model(input_ids, positions)
        finally:
            loop_execution.reset(tok)
        if op is LoopOp.CORE and depth == 1:
            # Simulate a mid-flight batch change that forces unpacking into states_by_request.
            prepared.unpack_state()
            assert "req-1" in states

    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
    assert states == {}


def test_packed_batch_state_reuse_and_unpack_matches_full_forward():
    from vllm_rlt.worker.loop_execution import PreparedBatch

    model = _build_synthetic_loop_qwen(hidden=16, num_passes=3)
    input_ids = torch.tensor([3, 7, 11, 15], dtype=torch.long)
    positions = torch.arange(4, dtype=torch.long)
    expected = model(input_ids, positions)

    states: dict[str, dict[int, object]] = {}
    drafts: dict[str, dict[int, object]] = {}
    prepared = PreparedBatch(
        row_keys=(),
        descriptor=SimpleNamespace(),  # type: ignore[arg-type]
        input_batch=SimpleNamespace(),  # type: ignore[arg-type]
        keep_model_state=True,
    )

    def _run_with_prepared(op: LoopOp, depth: int, use_prepared: bool) -> torch.Tensor:
        cur_span = LoopSpan("req-1", token_start=0, token_count=4, depth=depth, prefill=True)
        step = LoopExecution(op, (cur_span,), states, drafts)
        step.ordered_spans = (cur_span,)
        step.prepared_batch = prepared if use_prepared else None
        tok = loop_execution.set(step)
        try:
            return model(input_ids, positions)
        finally:
            loop_execution.reset(tok)

    _run_with_prepared(LoopOp.PRELUDE, 0, True)
    assert prepared.packed_state is not None
    assert states == {}
    _run_with_prepared(LoopOp.CORE, 0, True)
    assert prepared.packed_state is not None
    # Simulate a batch change mid-loop: unpack into per-request store, then resume without prepared.
    prepared.unpack_state()
    assert prepared.packed_state is None
    assert "req-1" in states
    _run_with_prepared(LoopOp.CORE, 1, False)
    _run_with_prepared(LoopOp.CORE, 2, False)
    out = _run_with_prepared(LoopOp.CODA, 2, False)
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
    assert states == {}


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
    )
    config.model_config.architectures = [LOOPED_QWEN_ARCH]
    config.model_config.hf_config = SimpleNamespace(
        architectures=[LOOPED_QWEN_ARCH],
        model_type="qwen3_5",
        looped_qwen={"num_passes": 3},
    )
    with pytest.raises(ValueError, match="This model does not support RLT self-speculation."):
        LoopScheduler(config, kv_config, None, 4, None)  # type: ignore[arg-type]
