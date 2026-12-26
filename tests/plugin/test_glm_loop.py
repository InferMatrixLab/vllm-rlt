"""Unit and stage-parity tests for the GLM-5.4 vLLM-RLT adapter."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.models.glm_loop.config import (
    GlmLoopStageConfig,
    is_glm_loop_text_config,
    resolve_boundary_topk_anchors,
    resolve_glm_loop_stage_config,
)
from vllm_rlt.models.glm_loop.layers import (
    apply_final_norm,
    commit_cycle_stream,
    materialize_residual_stream,
    run_stage_slots,
)
from vllm_rlt.models.glm_loop.state import (
    GlmLoopBatchState,
    GlmLoopSpanState,
    fill_empty_topk,
    pop_and_pack_stage_states,
    store_stage_states,
)
from vllm_rlt.worker.loop_execution import LoopExecution, LoopStateStore

# Exact physical 78-layer indexer_types from canada-quant/GLM-5.4-Hopper-W4A8/config.json.
_GLM54_PHYSICAL_INDEXER_TYPES: tuple[str, ...] = (
    "full",
    "full",
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
    # cycle 0: physical 26..53
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
    # coda: physical 54..77
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
)


def _glm54_expanded_pattern() -> str:
    physical = "".join("F" if k == "full" else "S" for k in _GLM54_PHYSICAL_INDEXER_TYPES)
    assert len(physical) == 78
    # P=26, L=28, K=2, C=24 -> slots 0..53 + 28*'S' + slots 54..77
    return physical[:54] + ("S" * 28) + physical[54:]


def _glm54_model_config(
    *,
    prelude: int = 26,
    loop_layers: int = 28,
    cycles: int = 2,
    coda: int = 24,
    swa_window: int = 128,
    index_topk: int = 2048,
) -> SimpleNamespace:
    text = SimpleNamespace(
        model_type="glm_loop_text",
        loop_prelude_layers=prelude,
        loop_layers=loop_layers,
        loop_cycles=cycles,
        loop_coda_layers=coda,
        loop_swa_window=swa_window,
        index_topk=index_topk,
    )
    return SimpleNamespace(hf_text_config=text)


def test_glm54_layout_and_config_validation() -> None:
    cfg = _glm54_model_config()
    assert is_glm_loop_text_config(cfg.hf_text_config)
    stage_cfg = resolve_glm_loop_stage_config(cfg.hf_text_config)
    assert stage_cfg.physical_layers == 78
    assert stage_cfg.effective_layers == 106
    assert stage_cfg.slot_range_for_op(LoopOp.PRELUDE) == (0, 26)
    assert stage_cfg.slot_range_for_op(LoopOp.CORE, 0) == (26, 54)
    assert stage_cfg.slot_range_for_op(LoopOp.CORE, 1) == (54, 82)
    assert stage_cfg.slot_range_for_op(LoopOp.CODA) == (82, 106)

    layout = LoopLayout.from_model_config(cfg)
    assert layout == LoopLayout(
        num_loops=2,
        has_prelude=True,
        has_coda=True,
        variable_depth=False,
        early_exit=False,
        self_speculation=False,
        prefer_running_core=True,
        supports_dp_stage_lockstep=True,
    )

    with pytest.raises(ValueError, match="out of range"):
        stage_cfg.slot_range_for_op(LoopOp.CORE, 2)
    with pytest.raises(ValueError, match="loop_cycles"):
        resolve_glm_loop_stage_config(_glm54_model_config(cycles=1).hf_text_config)
    with pytest.raises(ValueError, match="loop_coda_layers"):
        resolve_glm_loop_stage_config(_glm54_model_config(coda=0).hf_text_config)
    with pytest.raises(ValueError, match="loop_prelude_layers"):
        resolve_glm_loop_stage_config(_glm54_model_config(prelude=0).hf_text_config)


def test_glm54_boundary_topk_plan_matches_checkpoint() -> None:
    stage_cfg = resolve_glm_loop_stage_config(_glm54_model_config().hf_text_config)
    pattern = _glm54_expanded_pattern()
    plan = resolve_boundary_topk_anchors(stage_cfg, pattern)

    assert plan.prelude_to_core0_anchor is None
    assert plan.cycle0_anchors == (26, 30, 34, 38, 42, 46, 50)
    assert plan.cycle0_to_coda_anchor is None
    assert plan.all_boundary_anchors == (26, 30, 34, 38, 42, 46, 50)

    assert plan.anchors_for_next_stage(LoopOp.PRELUDE, 0, 2) == ()
    assert plan.anchors_consumed_by_stage(LoopOp.CORE, 0) == ()
    assert plan.anchors_for_next_stage(LoopOp.CORE, 0, 2) == (26, 30, 34, 38, 42, 46, 50)
    assert plan.anchors_consumed_by_stage(LoopOp.CORE, 1) == (26, 30, 34, 38, 42, 46, 50)
    assert plan.anchors_for_next_stage(LoopOp.CORE, 1, 2) == ()
    assert plan.anchors_consumed_by_stage(LoopOp.CODA, 0) == ()


def test_boundary_topk_plan_handles_cross_boundary_shared_slots() -> None:
    # P=2, L=4, K=2, C=2 -> 12 effective slots:
    # prelude: 0=F, 1=S | cycle0: 2=S, 3=F, 4=S, 5=S | cycle1: 6..9=S | coda: 10=S, 11=F
    stage_cfg = GlmLoopStageConfig(
        prelude_layers=2,
        loop_layers=4,
        cycles=2,
        coda_layers=2,
        loop_swa_window=4,
        index_topk=8,
    )
    pattern = "FS" + "SFSS" + "SSSS" + "SF"
    plan = resolve_boundary_topk_anchors(stage_cfg, pattern)

    assert plan.prelude_to_core0_anchor == 0
    assert plan.cycle0_anchors == (0, 3)
    assert plan.cycle0_to_coda_anchor == 3
    assert plan.anchors_for_next_stage(LoopOp.PRELUDE, 0, 2) == (0,)
    assert plan.anchors_consumed_by_stage(LoopOp.CORE, 0) == (0,)
    assert plan.anchors_for_next_stage(LoopOp.CORE, 0, 2) == (0, 3)
    assert plan.anchors_consumed_by_stage(LoopOp.CORE, 1) == (0, 3)
    assert plan.anchors_for_next_stage(LoopOp.CORE, 1, 2) == (3,)
    assert plan.anchors_consumed_by_stage(LoopOp.CODA, 0) == (3,)


def test_state_store_permutation_padding_and_unpack_isolation() -> None:
    torch.manual_seed(7)
    store: LoopStateStore = {}
    anchor_bufs = {
        26: torch.full((8, 4), 999, dtype=torch.int32),
        30: torch.full((8, 4), 888, dtype=torch.int32),
    }

    span_a = LoopSpan("req-a", token_start=0, token_count=2, depth=0, prefill=True)
    span_b = LoopSpan("req-b", token_start=5, token_count=3, depth=0, prefill=False)
    hidden_ab = torch.randn(5, 16)
    beta_ab = torch.rand(5, 1)
    topk_26_ab = torch.arange(20, dtype=torch.int32).view(5, 4)
    topk_30_ab = (torch.arange(20, dtype=torch.int32) + 100).view(5, 4)
    anchor_bufs[26][:5].copy_(topk_26_ab)
    anchor_bufs[30][:5].copy_(topk_30_ab)

    # Simulate PreparedBatch holding live refs and unpacking before mutation.
    batch_state = GlmLoopBatchState(
        stack=hidden_ab.unsqueeze(0),
        beta=beta_ab,
        spans=(span_a, span_b),
        states_by_request=store,
        anchor_buffers=anchor_bufs,
        anchor_ids=(26, 30),
        from_graph=False,
    )
    batch_state.unpack()

    # Overwrite live buffers with poison values (as if another CORE[0] batch ran in between).
    hidden_ab.fill_(-123.0)
    beta_ab.fill_(-456.0)
    anchor_bufs[26].fill_(777)
    anchor_bufs[30].fill_(666)

    # Restore in PERMUTED order [req-b, req-a] into a PADDED batch of 8 rows (3 padding rows).
    packed_h, packed_b = pop_and_pack_stage_states(
        store,
        (span_b, span_a),
        total_rows=8,
        anchor_buffers=anchor_bufs,
        restore_anchor_ids=(26, 30),
        expect_beta=True,
    )
    assert store == {}
    assert packed_b is not None
    assert packed_h.shape == (8, 16)
    assert packed_b.shape == (8, 1)

    # Padding rows 5..7 must be zeroed for hidden/beta and set to empty_topk [0, -1, -1, -1].
    assert torch.equal(packed_h[5:], torch.zeros(3, 16))
    assert torch.equal(packed_b[5:], torch.zeros(3, 1))
    expected_pad_topk = torch.tensor([[0, -1, -1, -1]] * 3, dtype=torch.int32)
    assert torch.equal(anchor_bufs[26][5:8], expected_pad_topk)
    assert torch.equal(anchor_bufs[30][5:8], expected_pad_topk)

    # Live rows 0..2 must match req-b, rows 3..4 must match req-a.
    assert torch.equal(anchor_bufs[26][:3], topk_26_ab[2:5])
    assert torch.equal(anchor_bufs[26][3:5], topk_26_ab[0:2])
    assert torch.equal(anchor_bufs[30][:3], topk_30_ab[2:5])
    assert torch.equal(anchor_bufs[30][3:5], topk_30_ab[0:2])


class _MockGlmSlotLayer(nn.Module):
    """Minimal slot layer mirroring upstream residual + Top-K anchor/later-cycle semantics."""

    def __init__(
        self,
        hidden_size: int,
        slot: int,
        *,
        is_anchor: bool,
        later_cycle: bool,
        topk_buf: torch.Tensor,
        mlp_output_reduced: bool,
        shared_proj: nn.Linear | None = None,
    ) -> None:
        super().__init__()
        self.slot = slot
        self.is_anchor = is_anchor
        self.later_cycle = later_cycle
        self.topk_buf = topk_buf
        self.mlp_output_reduced = mlp_output_reduced
        self.proj = shared_proj if shared_proj is not None else nn.Linear(hidden_size, hidden_size)
        self.norm = nn.RMSNorm(hidden_size, eps=1e-5)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        attn_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            x = attn_in if attn_in is not None else self.norm(hidden_states)
        else:
            # In-place mutation of `residual` mirrors upstream fused_add_rms_norm.
            residual = residual.add_(hidden_states)
            x = self.norm(residual)

        n = int(positions.shape[-1])
        pos_f = positions.to(x.dtype).unsqueeze(-1) * 0.01
        if self.is_anchor:
            # Deterministic logical Top-K derived from position + hidden activation.
            base = (positions.to(torch.int32).unsqueeze(-1) * 3 + self.slot) % 17
            offsets = torch.arange(self.topk_buf.shape[1], dtype=torch.int32)
            self.topk_buf[:n].copy_(base + offsets)
            out = self.proj(x) + pos_f
        elif self.later_cycle:
            # Dual-bank surrogate: prefix bank depends on restored cycle-0 logical Top-K,
            # window bank depends on current positions.
            topk_signal = self.topk_buf[:n].to(x.dtype).mean(dim=-1, keepdim=True) * 0.05
            out = self.proj(x) + topk_signal + pos_f
        else:
            out = self.proj(x) + pos_f
        return out, residual


class _MockGlmBackbone(nn.Module):
    """Toy P=2, L=4, K=cycles, C=2 GLM-5.4 backbone for monolithic vs 4-stage parity."""

    def __init__(self, *, hidden_size: int = 16, cycles: int = 2, mlp_reduced: bool = True) -> None:
        super().__init__()
        self.stage_cfg = GlmLoopStageConfig(
            prelude_layers=2,
            loop_layers=4,
            cycles=cycles,
            coda_layers=2,
            loop_swa_window=4,
            index_topk=4,
        )
        # P=2 (F,S), L=4 (F,S,F,S), K-1 later cycles (all S), C=2 (F,S)
        self.pattern = "FS" + "FSFS" + ("SSSS" * (cycles - 1)) + "FS"
        self.topk_plan = resolve_boundary_topk_anchors(self.stage_cfg, self.pattern)
        self.embed = nn.Embedding(64, hidden_size)
        self.norm = nn.RMSNorm(hidden_size, eps=1e-5)
        self.loop_damp_gates = nn.ModuleList(nn.Linear(hidden_size, 1) for _ in range(cycles))

        shared_buf = torch.zeros(16, 4, dtype=torch.int32)
        self.anchor_buffers: dict[int, torch.Tensor] = {}
        layers: list[nn.Module] = []
        cycle0_projs: dict[int, nn.Linear] = {}
        cycle0_bufs: dict[int, torch.Tensor] = {}

        cur_buf = shared_buf
        for slot in range(self.stage_cfg.effective_layers):
            is_f = self.pattern[slot] == "F"
            if slot < self.stage_cfg.first_cycle_start:
                if is_f:
                    cur_buf = shared_buf
                layers.append(
                    _MockGlmSlotLayer(
                        hidden_size,
                        slot,
                        is_anchor=is_f,
                        later_cycle=False,
                        topk_buf=cur_buf,
                        mlp_output_reduced=mlp_reduced,
                    )
                )
            elif slot < self.stage_cfg.first_loop_end:
                if is_f:
                    cur_buf = torch.zeros(16, 4, dtype=torch.int32)
                    self.anchor_buffers[slot] = cur_buf
                layer = _MockGlmSlotLayer(
                    hidden_size,
                    slot,
                    is_anchor=is_f,
                    later_cycle=False,
                    topk_buf=cur_buf,
                    mlp_output_reduced=mlp_reduced,
                )
                cycle0_projs[slot] = layer.proj
                cycle0_bufs[slot] = cur_buf
                layers.append(layer)
            elif slot < self.stage_cfg.first_coda_slot:
                offset = (slot - self.stage_cfg.first_cycle_start) % self.stage_cfg.loop_layers
                src = self.stage_cfg.first_cycle_start + offset
                layers.append(
                    _MockGlmSlotLayer(
                        hidden_size,
                        slot,
                        is_anchor=False,
                        later_cycle=True,
                        topk_buf=cycle0_bufs[src],
                        mlp_output_reduced=mlp_reduced,
                        shared_proj=cycle0_projs[src],
                    )
                )
            else:
                if is_f:
                    cur_buf = shared_buf
                layers.append(
                    _MockGlmSlotLayer(
                        hidden_size,
                        slot,
                        is_anchor=is_f,
                        later_cycle=False,
                        topk_buf=cur_buf,
                        mlp_output_reduced=mlp_reduced,
                    )
                )
        self.layers = nn.ModuleList(layers)

    @staticmethod
    def _beta(gate: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(gate(torch.nn.functional.rms_norm(x, (x.size(-1),))))

    def forward_native(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Exact monolithic upstream GlmLoopModel.forward reference."""
        cfg = self.stage_cfg
        boundaries = {cfg.first_cycle_start + k * cfg.loop_layers for k in range(cfg.cycles)}
        boundaries.add(cfg.first_coda_slot)

        h = self.embed(input_ids)
        residual: torch.Tensor | None = None
        cycle_input: torch.Tensor | None = None
        beta: torch.Tensor | None = None

        for slot in range(cfg.effective_layers):
            if slot in boundaries:
                if residual is not None:
                    h = h + residual
                is_later_boundary = (
                    slot >= cfg.first_coda_slot
                    or (slot - cfg.first_cycle_start) // cfg.loop_layers > 0
                )
                if is_later_boundary:
                    assert cycle_input is not None and beta is not None
                    h = cycle_input + beta * (h - cycle_input)
                if slot < cfg.first_coda_slot:
                    cycle = (slot - cfg.first_cycle_start) // cfg.loop_layers
                    beta = self._beta(self.loop_damp_gates[cycle], h)
                    cycle_input = h
                    h = h.clone()
                residual = None
            h, residual = self.layers[slot](positions, h, residual, None)

        assert residual is not None
        return self.norm(h + residual)

    def run_stage(
        self,
        step: LoopExecution,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        use_prepared: bool = False,
    ) -> torch.Tensor:
        """Run one stage using the exact production GLM-5.4 state + layer helpers."""
        cfg = self.stage_cfg
        prepared = step.prepared_batch if use_prepared else None
        total_rows = int(positions.shape[-1])
        live_rows = sum(s.token_count for s in step.ordered_spans)

        if step.op is LoopOp.PRELUDE:
            if prepared is not None:
                prepared.unpack_state()
            assert input_ids is not None
            h = self.embed(input_ids)
            start, end = cfg.slot_range_for_op(LoopOp.PRELUDE)
            h, res, mlp_red = run_stage_slots(self.layers, start, end, positions, h)
            x0 = materialize_residual_stream(h, res, mlp_red)
            beta0 = self._beta(self.loop_damp_gates[0], x0)
            anchors = self.topk_plan.anchors_for_next_stage(LoopOp.PRELUDE, 0, cfg.cycles)
            if prepared is not None:
                prepared.packed_state = GlmLoopBatchState(
                    x0.unsqueeze(0),
                    beta0,
                    step.ordered_spans,
                    step.states_by_request,
                    self.anchor_buffers,
                    anchors,
                )
            else:
                store_stage_states(
                    step.states_by_request,
                    step.ordered_spans,
                    x0,
                    beta0,
                    self.anchor_buffers,
                    anchors,
                    clone=bool(anchors),
                )
            return x0

        if step.op is LoopOp.CORE:
            depth = step.ordered_spans[0].depth
            restore = self.topk_plan.anchors_consumed_by_stage(LoopOp.CORE, depth)
            if prepared is not None and prepared.packed_state is not None:
                st = prepared.packed_state
                assert isinstance(st, GlmLoopBatchState)
                prepared.packed_state = None
                if live_rows < total_rows:
                    for a in restore:
                        fill_empty_topk(self.anchor_buffers[a], live_rows, total_rows)
                cycle_input, beta = st.hidden, st.beta
            else:
                cycle_input, beta = pop_and_pack_stage_states(
                    step.states_by_request,
                    step.ordered_spans,
                    total_rows,
                    self.anchor_buffers,
                    restore,
                    expect_beta=True,
                )
            assert beta is not None
            start, end = cfg.slot_range_for_op(LoopOp.CORE, depth)
            h, res, mlp_red = run_stage_slots(
                self.layers, start, end, positions, cycle_input.clone()
            )
            z = materialize_residual_stream(h, res, mlp_red)
            x_next = commit_cycle_stream(cycle_input, z, beta)
            beta_next = (
                self._beta(self.loop_damp_gates[depth + 1], x_next)
                if depth + 1 < cfg.cycles
                else None
            )
            next_anchors = self.topk_plan.anchors_for_next_stage(LoopOp.CORE, depth, cfg.cycles)
            if prepared is not None:
                prepared.packed_state = GlmLoopBatchState(
                    x_next.unsqueeze(0),
                    beta_next,
                    step.ordered_spans,
                    step.states_by_request,
                    self.anchor_buffers,
                    next_anchors,
                )
            else:
                store_stage_states(
                    step.states_by_request,
                    step.ordered_spans,
                    x_next,
                    beta_next,
                    self.anchor_buffers,
                    next_anchors,
                    clone=bool(next_anchors),
                )
            return x_next

        assert step.op is LoopOp.CODA
        restore = self.topk_plan.anchors_consumed_by_stage(LoopOp.CODA, 0)
        if prepared is not None and prepared.packed_state is not None:
            st = prepared.packed_state
            assert isinstance(st, GlmLoopBatchState)
            prepared.packed_state = None
            hidden = st.hidden
        else:
            hidden, _ = pop_and_pack_stage_states(
                step.states_by_request,
                step.ordered_spans,
                total_rows,
                self.anchor_buffers,
                restore,
                expect_beta=False,
            )
        start, end = cfg.slot_range_for_op(LoopOp.CODA)
        h, res, mlp_red = run_stage_slots(self.layers, start, end, positions, hidden)
        if res is not None and mlp_red:
            return self.norm(h + res)
        return apply_final_norm(h, res, mlp_red, self.norm)


@torch.inference_mode()
@pytest.mark.parametrize("cycles", [2, 3])
@pytest.mark.parametrize("mlp_reduced", [True, False])
def test_mock_glm54_four_stage_parity_permuted_and_padded(
    monkeypatch: pytest.MonkeyPatch,
    cycles: int,
    mlp_reduced: bool,
) -> None:
    """Verify parity vs monolithic forward under permutation, buffer overwrite, and padding."""
    if not mlp_reduced:
        pytest.importorskip("vllm.models.glm_loop")
        # Patch TP all-reduce and final_norm to identity on single-process CPU test.
        import vllm.distributed as dist_mod

        monkeypatch.setattr(dist_mod, "tensor_model_parallel_all_reduce", lambda t: t)
        import vllm.models.glm_loop.nvidia.specialized_decode.boundary as glm_boundary

        monkeypatch.setattr(
            glm_boundary,
            "final_norm",
            lambda h, r, norm: norm(h if r is None else h + r),
        )

    torch.manual_seed(42 + cycles)
    model = _MockGlmBackbone(hidden_size=16, cycles=cycles, mlp_reduced=mlp_reduced)

    ids_a = torch.tensor([3, 7, 11], dtype=torch.long)
    pos_a = torch.tensor([0, 1, 2], dtype=torch.long)
    ids_b = torch.tensor([19, 23], dtype=torch.long)
    pos_b = torch.tensor([10, 11], dtype=torch.long)

    ref_a = model.forward_native(ids_a, pos_a)
    ref_b = model.forward_native(ids_b, pos_b)

    store: LoopStateStore = {}
    span_a = LoopSpan("req-a", 0, 3, 0, prefill=True)
    span_b = LoopSpan("req-b", 10, 2, 0, prefill=False)

    # 1. PRELUDE with [A, B]
    step_pre = LoopExecution(LoopOp.PRELUDE, (span_a, span_b), store, {})
    step_pre.ordered_spans = (span_a, span_b)
    model.run_stage(step_pre, torch.cat([ids_a, ids_b]), torch.cat([pos_a, pos_b]))

    # 2. CORE[0]..CORE[cycles-1] with permuted order [B, A], padded to 8 rows,
    #    and anchor Top-K buffers poisoned between every stage!
    for depth in range(cycles):
        sa = LoopSpan("req-a", 0, 3, depth, prefill=True, last_core=(depth == cycles - 1))
        sb = LoopSpan("req-b", 10, 2, depth, prefill=False, last_core=(depth == cycles - 1))
        order = (sb, sa) if depth % 2 == 1 else (sa, sb)
        live_pos = torch.cat([pos_b, pos_a] if depth % 2 == 1 else [pos_a, pos_b])
        padded_pos = torch.cat([live_pos, torch.zeros(3, dtype=torch.long)])
        step_core = LoopExecution(LoopOp.CORE, order, store, {})
        step_core.ordered_spans = order
        model.run_stage(step_core, None, padded_pos)

        # Poison every anchor Top-K buffer between stages to prove state isolation.
        for buf in model.anchor_buffers.values():
            buf.fill_(12345)

    # 3. CODA with [B, A]
    sa_coda = LoopSpan("req-a", 0, 3, 0, prefill=True, sample=True)
    sb_coda = LoopSpan("req-b", 10, 2, 0, prefill=False, sample=True)
    step_coda = LoopExecution(LoopOp.CODA, (sb_coda, sa_coda), store, {})
    step_coda.ordered_spans = (sb_coda, sa_coda)
    out_ba = model.run_stage(step_coda, None, torch.cat([pos_b, pos_a]))

    assert store == {}
    torch.testing.assert_close(out_ba[:2], ref_b, atol=1e-6, rtol=0)
    torch.testing.assert_close(out_ba[2:5], ref_a, atol=1e-6, rtol=0)


def test_glm54_plugin_registers_both_architectures(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("vllm")
    from vllm.model_executor.models import ModelRegistry

    import vllm_rlt.plugin as plugin

    registered: dict[str, str] = {}
    monkeypatch.setattr(
        ModelRegistry,
        "register_model",
        lambda name, target: registered.__setitem__(name, target),
    )
    plugin.register()
    assert registered["GlmLoopForCausalLM"] == "vllm_rlt.models.glm_loop.model:LoopGlmForCausalLM"
    assert (
        registered["GlmLoopForConditionalGeneration"]
        == "vllm_rlt.models.glm_loop.model:LoopGlmForConditionalGeneration"
    )


def test_glm54_scheduler_stage_progression_and_num_computed_tokens(
    scheduler_factory,
) -> None:
    """Verify LoopScheduler drives PRELUDE -> CORE[0] -> CORE[1] -> CODA and only
    commits num_computed_tokens upon CODA completion."""
    from tests.plugin._scheduler_helpers import complete, request

    scheduler = scheduler_factory(
        text_config=_glm54_model_config().hf_text_config,
        sliding_window=128,
        max_num_batched_tokens=16,
    )

    req = request("glm-req-1", prompt=list(range(1, 13)), max_tokens=2)
    scheduler.add_request(req)

    # Full prefill (12 <= 16) runs 4 stages: PRELUDE -> CORE0 -> CORE1 -> CODA.
    expected_ops = [
        (LoopOp.PRELUDE, 0, False),
        (LoopOp.CORE, 0, False),
        (LoopOp.CORE, 1, False),
        (LoopOp.CODA, 1, True),
    ]
    for expected_op, expected_depth, expected_sample in expected_ops:
        out = scheduler.schedule()
        assert out.op is expected_op
        assert len(out.spans) == 1
        span = out.spans[0]
        assert span.token_start == 0
        assert span.token_count == 12
        assert span.depth == expected_depth
        assert span.sample is expected_sample
        assert req.num_computed_tokens == 0
        complete(scheduler, out, token=99)

    # Committed ONLY after CODA.
    assert req.num_computed_tokens == 12

    # First decode step runs the same 4 stages at token_start=12, token_count=1.
    for expected_op, expected_depth, expected_sample in expected_ops:
        out = scheduler.schedule()
        assert out.op is expected_op
        assert len(out.spans) == 1
        span = out.spans[0]
        assert span.token_start == 12
        assert span.token_count == 1
        assert span.depth == expected_depth
        assert span.sample is expected_sample
        assert req.num_computed_tokens == 12
        complete(scheduler, out, token=100)

    assert req.num_computed_tokens == 13


def test_glm54_scheduler_chunked_prefill_advances_only_on_coda(
    scheduler_factory,
) -> None:
    """Verify chunked prefill keeps token_start fixed across all 4 stages per chunk."""
    from tests.plugin._scheduler_helpers import complete, request

    scheduler = scheduler_factory(
        text_config=_glm54_model_config().hf_text_config,
        sliding_window=128,
        max_num_batched_tokens=8,
    )

    req = request("glm-chunk-1", prompt=list(range(1, 15)), max_tokens=1)
    scheduler.add_request(req)

    # Chunk 1: [0..8) produces no token; Chunk 2: [8..14) produces the first token.
    for expected_start, expected_count, final_samples in [(0, 8, False), (8, 6, True)]:
        for expected_op, expected_depth, expected_sample in [
            (LoopOp.PRELUDE, 0, False),
            (LoopOp.CORE, 0, False),
            (LoopOp.CORE, 1, False),
            (LoopOp.CODA, 1, final_samples),
        ]:
            out = scheduler.schedule()
            assert out.op is expected_op
            span = out.spans[0]
            assert span.token_start == expected_start
            assert span.token_count == expected_count
            assert span.depth == expected_depth
            assert span.sample is expected_sample
            assert req.num_computed_tokens == expected_start
            complete(scheduler, out, token=77)
        assert req.num_computed_tokens == expected_start + expected_count


def test_glm_loop_state_validation_and_anchor_aliasing_guards() -> None:
    """Explicit ValueError on bad beta/topk shapes and strict later-cycle aliasing check."""
    span = LoopSpan("req-a", 0, 2, 0, prefill=True)
    buf = torch.zeros((4, 4), dtype=torch.int32)
    # Missing beta raises ValueError (not AssertionError)
    store: dict[str, dict[int, Any]] = {
        "req-a": {0: GlmLoopSpanState(hidden=torch.zeros((2, 8)), beta=None, topk=None)}
    }
    with pytest.raises(ValueError, match="beta"):
        pop_and_pack_stage_states(store, (span,), 2, {26: buf}, (), expect_beta=True)

    # Wrong topk row count raises ValueError
    store2: dict[str, dict[int, Any]] = {
        "req-a": {
            0: GlmLoopSpanState(
                hidden=torch.zeros((2, 8)),
                beta=torch.zeros((2, 1)),
                topk={26: torch.zeros((3, 4), dtype=torch.int32)},
            )
        }
    }
    with pytest.raises(ValueError, match="Top-K shape mismatch"):
        pop_and_pack_stage_states(store2, (span,), 2, {26: buf}, (26,), expect_beta=True)

    # Strict later-cycle aliasing check rejects missing or non-aliased buffers
    pytest.importorskip("vllm.models.glm_loop")
    from vllm_rlt.models.glm_loop.model import LoopGlmModel

    fake = SimpleNamespace()
    fake._stage_cfg = GlmLoopStageConfig(
        prelude_layers=1,
        loop_layers=1,
        cycles=2,
        coda_layers=1,
        loop_swa_window=128,
        index_topk=2048,
    )
    fake.config = SimpleNamespace(index_topk_pattern="FFSF")
    fake._topk_plan = resolve_boundary_topk_anchors(fake._stage_cfg, fake.config.index_topk_pattern)
    fake.loop_layout = SimpleNamespace(alias_pairs=((2, 1),))
    anchor_buf = torch.zeros((4, 4), dtype=torch.int32)
    other_buf = torch.zeros((4, 4), dtype=torch.int32)

    # Missing buffer on later-cycle slot raises RuntimeError
    fake.layers = [
        SimpleNamespace(self_attn=SimpleNamespace(topk_indices_buffer=None, impl=None)),
        SimpleNamespace(self_attn=SimpleNamespace(topk_indices_buffer=anchor_buf, impl=None)),
        SimpleNamespace(self_attn=SimpleNamespace(topk_indices_buffer=None, impl=None)),
        SimpleNamespace(self_attn=SimpleNamespace(topk_indices_buffer=None, impl=None)),
    ]
    with pytest.raises(RuntimeError, match="does not expose topk_indices_buffer"):
        LoopGlmModel._resolve_anchor_topk_buffers(fake)  # type: ignore[arg-type]

    # Non-aliased buffer on later-cycle slot raises RuntimeError
    fake.layers[2] = SimpleNamespace(
        self_attn=SimpleNamespace(topk_indices_buffer=other_buf, impl=None)
    )
    with pytest.raises(RuntimeError, match="does not alias cycle-0 anchor slot 1"):
        LoopGlmModel._resolve_anchor_topk_buffers(fake)  # type: ignore[arg-type]

    # Matching alias succeeds
    fake.layers[2] = SimpleNamespace(
        self_attn=SimpleNamespace(
            topk_indices_buffer=anchor_buf, impl=SimpleNamespace(topk_indices_buffer=anchor_buf)
        )
    )
    resolved = LoopGlmModel._resolve_anchor_topk_buffers(fake)  # type: ignore[arg-type]
    assert resolved == {1: anchor_buf}


def test_glm_loop_prepared_batch_mismatch_unpacks_safely() -> None:
    """A mismatched PreparedBatch pending state unpacks before falling back to the store."""
    pytest.importorskip("vllm.models.glm_loop")
    from vllm_rlt.models.glm_loop.model import LoopGlmModel

    span_a = LoopSpan("req-a", 0, 2, 0, prefill=True)
    span_b = LoopSpan("req-b", 0, 2, 0, prefill=True)
    buf = torch.zeros((4, 4), dtype=torch.int32)
    states: dict[str, dict[int, Any]] = {
        "req-b": {
            0: GlmLoopSpanState(
                hidden=torch.ones((2, 8)),
                beta=torch.full((2, 1), 0.5),
                topk={1: torch.full((2, 4), 7, dtype=torch.int32)},
            )
        }
    }
    pending = GlmLoopBatchState(
        stack=torch.zeros((1, 2, 8)),
        beta=torch.full((2, 1), 0.25),
        spans=(span_a,),
        states_by_request=states,
        anchor_buffers={1: buf},
        anchor_ids=(1,),
        source_stage=(LoopOp.CORE.value, 0),
    )

    class _DummyPrepared:
        def __init__(self, packed):
            self.packed_state = packed
            self.keep_model_state = True

        def unpack_state(self):
            if self.packed_state is not None:
                self.packed_state.unpack()
                self.packed_state = None

    prepared = _DummyPrepared(pending)
    fake = SimpleNamespace(_anchor_topk_buffers={1: buf})
    step = LoopExecution(LoopOp.CORE, (span_b,), states, {}, None)
    step.ordered_spans = (span_b,)

    h, b = LoopGlmModel._restore_stage_state(
        fake,  # type: ignore[arg-type]
        step,
        prepared,  # type: ignore[arg-type]
        2,
        (1,),
        expected_source_stage=(LoopOp.CORE.value, 0),
        expect_beta=True,
    )
    assert prepared.packed_state is None
    assert "req-a" in states  # Unpacked rather than lost!
    assert torch.equal(h, torch.ones((1, 2, 8)))
    assert b is not None and torch.equal(b, torch.full((2, 1), 0.5))
    assert torch.equal(buf[:2], torch.full((2, 4), 7, dtype=torch.int32))


def test_glm_loop_full_graph_metadata_stager_and_from_graph_clone() -> None:
    """Verify recursive FULL metadata staging, fail-closed guards, and graph stack cloning."""
    from dataclasses import dataclass

    from vllm_rlt.models.glm_loop.graph import GlmLoopFullGraphMetadata

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @dataclass
    class _NestedDecode:
        block_table: torch.Tensor
        schedule_metadata: torch.Tensor
        requires_padding: bool = False
        decode_is_uniform: bool = True
        write_max_decode_len: int = 1

    @dataclass
    class _FakeIndexerMeta:
        seq_lens: torch.Tensor
        max_seq_len: int = 8192
        num_decode_tokens: int = 2
        decode: _NestedDecode | None = None
        prefill: object | None = None
        fp8_extra_metadata: object | None = None
        bank_scheduler_metadata: dict[Any, Any] | None = None

    seq_buf = torch.tensor([10, 20], dtype=torch.int32, device=device)
    bt_buf = torch.zeros((2, 4), dtype=torch.int32, device=device)
    sched_buf = torch.ones((4, 2), dtype=torch.int32, device=device)
    persistent = {
        seq_buf.untyped_storage().data_ptr(),
        bt_buf.untyped_storage().data_ptr(),
    }

    meta1 = _FakeIndexerMeta(
        seq_lens=seq_buf,
        max_seq_len=8192,
        num_decode_tokens=2,
        decode=_NestedDecode(block_table=bt_buf, schedule_metadata=sched_buf.clone()),
    )
    stager = GlmLoopFullGraphMetadata.try_create({"layer.0": meta1, "layer.1": meta1}, persistent)
    assert stager is not None

    # Replay with varying dynamic max_seq_len and padded-decode uniformity flags
    # (e.g. 6 real reqs padded to FULL 8: decode_lens=[1,..,1,0,0]) succeeds.
    sched_live = torch.full((4, 2), 9, dtype=torch.int32, device=device)
    meta2 = _FakeIndexerMeta(
        seq_lens=seq_buf,
        max_seq_len=17,
        num_decode_tokens=2,
        decode=_NestedDecode(
            block_table=bt_buf,
            schedule_metadata=sched_live,
            requires_padding=True,
            decode_is_uniform=False,
            write_max_decode_len=1,
        ),
    )
    staged = stager.stage({"layer.0": meta2, "layer.1": meta2})
    assert staged is not None
    if device.type == "cuda":
        assert torch.equal(staged["layer.0"].decode.schedule_metadata, sched_live)

        # Mismatched persistent view must fail closed (return None).
        bad_bt = torch.zeros((2, 4), dtype=torch.int32, device=device)
        meta_bad = _FakeIndexerMeta(
            seq_lens=seq_buf,
            decode=_NestedDecode(block_table=bad_bt, schedule_metadata=sched_live),
        )
        assert stager.stage({"layer.0": meta_bad, "layer.1": meta_bad}) is None

    # Mismatched structural scalar (top-level or nested) must fail closed.
    meta_bad_scalar = _FakeIndexerMeta(
        seq_lens=seq_buf,
        max_seq_len=17,
        num_decode_tokens=3,
        decode=_NestedDecode(block_table=bt_buf, schedule_metadata=sched_live),
    )
    assert stager.stage({"layer.0": meta_bad_scalar, "layer.1": meta_bad_scalar}) is None
    meta_bad_nested = _FakeIndexerMeta(
        seq_lens=seq_buf,
        max_seq_len=17,
        num_decode_tokens=2,
        decode=_NestedDecode(
            block_table=bt_buf, schedule_metadata=sched_live, write_max_decode_len=2
        ),
    )
    assert stager.stage({"layer.0": meta_bad_nested, "layer.1": meta_bad_nested}) is None

    # Unsupported prefill / fp8_extra_metadata / bank_scheduler_metadata fail closed.
    assert (
        GlmLoopFullGraphMetadata.try_create(
            {"layer.0": _FakeIndexerMeta(seq_lens=seq_buf, prefill=object())}, persistent
        )
        is None
    )
    assert (
        GlmLoopFullGraphMetadata.try_create(
            {"layer.0": _FakeIndexerMeta(seq_lens=seq_buf, fp8_extra_metadata=object())},
            persistent,
        )
        is None
    )
    assert (
        GlmLoopFullGraphMetadata.try_create(
            {"layer.0": _FakeIndexerMeta(seq_lens=seq_buf, bank_scheduler_metadata={(128, 2): 1})},
            persistent,
        )
        is None
    )

    # GlmLoopBatchState with from_graph=True MUST clone hidden & beta on unpack()
    # even when there are no boundary anchors.
    span = LoopSpan("req-g", 0, 2, 0, prefill=False)
    graph_stack = torch.arange(16, dtype=torch.float32).view(1, 2, 8)
    graph_beta = torch.tensor([[0.3], [0.7]], dtype=torch.float32)
    store: dict[str, dict[int, Any]] = {}
    bs = GlmLoopBatchState(
        stack=graph_stack,
        beta=graph_beta,
        spans=(span,),
        states_by_request=store,
        anchor_buffers={},
        anchor_ids=(),
        source_stage=(LoopOp.PRELUDE.value, 0),
        from_graph=True,
    )
    bs.unpack()
    # Mutating graph buffers after unpack() must not corrupt stored state.
    graph_stack.fill_(-99.0)
    graph_beta.fill_(-99.0)
    saved = store["req-g"][0]
    assert isinstance(saved, GlmLoopSpanState)
    assert torch.equal(saved.hidden, torch.arange(16, dtype=torch.float32).view(2, 8))
    assert saved.beta is not None and torch.equal(
        saved.beta, torch.tensor([[0.3], [0.7]], dtype=torch.float32)
    )


def test_glm_loop_zero_copy_graph_stack_identity() -> None:
    """PreparedBatch pending restore returns the exact step.graph_stack object (0 hidden copies)."""
    pytest.importorskip("vllm.models.glm_loop")
    from vllm_rlt.models.glm_loop.model import LoopGlmModel

    span = LoopSpan("req-z", 0, 2, 0, prefill=False)
    shared_graph_stack = torch.ones((1, 2, 8), dtype=torch.float32)
    beta = torch.full((2, 1), 0.5, dtype=torch.float32)
    states: dict[str, dict[int, Any]] = {}

    class _DummyPrepared:
        def __init__(self) -> None:
            self.packed_state: Any = None
            self.keep_model_state = True

        def unpack_state(self) -> None:
            if self.packed_state is not None:
                self.packed_state.unpack()
                self.packed_state = None

    prepared = _DummyPrepared()
    fake = SimpleNamespace(_anchor_topk_buffers={})
    step = LoopExecution(LoopOp.PRELUDE, (span,), states, {}, None)
    step.ordered_spans = (span,)
    LoopGlmModel._save_stage_state(
        fake,  # type: ignore[arg-type]
        step,
        prepared,  # type: ignore[arg-type]
        shared_graph_stack,
        beta,
        (),
        source_stage=(LoopOp.PRELUDE.value, 0),
        from_graph=True,
    )

    step2 = LoopExecution(LoopOp.CORE, (span,), states, {}, None)
    step2.ordered_spans = (span,)
    restored_stack, restored_beta = LoopGlmModel._restore_stage_state(
        fake,  # type: ignore[arg-type]
        step2,
        prepared,  # type: ignore[arg-type]
        2,
        (),
        expected_source_stage=(LoopOp.PRELUDE.value, 0),
        expect_beta=True,
    )
    assert restored_stack is shared_graph_stack
    assert restored_beta is beta


def test_glm_loop_exec_resets_step_cache_between_warmup_and_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two consecutive _exec_core calls under one ForwardContext must not share step_cache.

    Simulates LoopCudaGraphManager.run() invoking warmup (NONE) then capture (FULL)
    inside the same ForwardContext; without per-_exec reset, GlmLoopLaterCycleAttention's
    cached `"window"` tensor from warmup leaks into the captured graph and becomes a
    use-after-free once the outer forward exits.
    """
    pytest.importorskip("vllm.models.glm_loop")
    import vllm_rlt.models.glm_loop.model as glm_model_mod
    from vllm_rlt.models.glm_loop.model import LoopGlmModel

    shared_ctx = object()

    class _FakeStepCache:
        def __init__(self) -> None:
            self._context: object | None = None
            self._values: dict[str, Any] = {}

        def get(self, key: str, compute: Any) -> Any:
            if self._context is not shared_ctx:
                self._context = shared_ctx
                self._values = {}
            if key not in self._values:
                self._values[key] = compute()
            return self._values[key]

    step_cache = _FakeStepCache()
    seen_window_tensors: list[tuple[int, int]] = []
    alloc_counter = 0

    class _FakeLaterCycleLayer:
        mlp_output_reduced = True

        def __call__(self, positions, hidden_states, residual, attn_in=None):
            def _make_window():
                nonlocal alloc_counter
                alloc_counter += 1
                return torch.full((positions.shape[0], 4), alloc_counter, dtype=torch.int32)

            win = step_cache.get("window", _make_window)
            seen_window_tensors.append((id(win), int(win[0, 0].item())))
            return hidden_states, torch.zeros_like(hidden_states)

    fake = SimpleNamespace()
    fake._step_cache = step_cache
    fake._stage_cfg = GlmLoopStageConfig(
        prelude_layers=1,
        loop_layers=2,
        cycles=2,
        coda_layers=1,
        loop_swa_window=4,
        index_topk=4,
    )
    fake.layers = [
        None,  # slot 0 (prelude)
        None,
        None,  # slots 1..2 (core 0)
        _FakeLaterCycleLayer(),
        _FakeLaterCycleLayer(),  # slots 3..4 (core 1)
        None,  # slot 5 (coda)
    ]
    fake._reset_step_cache = lambda: LoopGlmModel._reset_step_cache(fake)  # type: ignore[arg-type]
    fake._reset_stage_transient_state = lambda: LoopGlmModel._reset_stage_transient_state(fake)  # type: ignore[arg-type]
    monkeypatch.setattr(glm_model_mod, "reset_glm_loop_normed_state", lambda: None)

    stack = torch.ones((1, 2, 4), dtype=torch.float32)
    positions = torch.tensor([16, 17], dtype=torch.long)
    beta = torch.full((2, 1), 0.5, dtype=torch.float32)

    # Call 1: simulates warmup under shared_ctx -> slots 3 & 4 share window #1, cleared on exit.
    LoopGlmModel._exec_core(fake, 1, False, stack, positions, beta)  # type: ignore[arg-type]
    assert step_cache._context is None
    assert step_cache._values == {}

    # Call 2: simulates FULL capture under the SAME shared_ctx -> must allocate fresh window #2!
    LoopGlmModel._exec_core(fake, 1, False, stack, positions, beta)  # type: ignore[arg-type]
    assert step_cache._context is None
    assert step_cache._values == {}

    assert len(seen_window_tensors) == 4
    # Within each call, slots 3 and 4 share the same window tensor:
    assert seen_window_tensors[0] == seen_window_tensors[1]
    assert seen_window_tensors[2] == seen_window_tensors[3]
    # Across warmup vs capture, they MUST be distinct tensors (no leaked warmup window!):
    assert seen_window_tensors[0][1] == 1
    assert seen_window_tensors[2][1] == 2
    assert seen_window_tensors[0][0] != seen_window_tensors[2][0]


def test_glm_loop_full_graph_metadata_interleaved_batch_restaging() -> None:
    """Interleaving batch Y between batch X's stages re-stages X's metadata cleanly."""
    from dataclasses import dataclass

    from vllm_rlt.models.glm_loop.graph import GlmLoopFullGraphMetadata

    @dataclass
    class _Meta:
        seq_lens: torch.Tensor
        sched: torch.Tensor
        num_decode_tokens: int = 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_buf = torch.zeros(2, dtype=torch.int32, device=device)
    persistent = {seq_buf.untyped_storage().data_ptr()}

    meta_cap = _Meta(seq_lens=seq_buf, sched=torch.tensor([1, 2], dtype=torch.int32, device=device))
    stager = GlmLoopFullGraphMetadata.try_create({"l0": meta_cap}, persistent)
    assert stager is not None

    meta_x = _Meta(seq_lens=seq_buf, sched=torch.tensor([10, 20], dtype=torch.int32, device=device))
    meta_y = _Meta(seq_lens=seq_buf, sched=torch.tensor([30, 40], dtype=torch.int32, device=device))

    staged_x1 = stager.stage({"l0": meta_x})
    assert staged_x1 is not None
    if device.type == "cuda":
        assert torch.equal(staged_x1["l0"].sched, meta_x.sched)

    staged_y = stager.stage({"l0": meta_y})
    assert staged_y is not None
    if device.type == "cuda":
        assert torch.equal(staged_y["l0"].sched, meta_y.sched)

    # Returning to batch X must detect source switch (meta_y -> meta_x) and copy X back!
    staged_x2 = stager.stage({"l0": meta_x})
    assert staged_x2 is not None
    if device.type == "cuda":
        assert torch.equal(staged_x2["l0"].sched, meta_x.sched)


def test_glm_loop_dp_dummy_forward_executes_stage_without_touching_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Idle DP ranks run PRELUDE / CORE[final] / CODA dummies without mutating loop state."""
    pytest.importorskip("vllm.models.glm_loop")
    import vllm_rlt.models.glm_loop.model as glm_model_mod
    from vllm_rlt.models.glm_loop.model import LoopGlmModel

    recorded_variants: list[tuple[Any, ...]] = []
    anchor_buf = torch.full((4, 4), 99, dtype=torch.int32)
    fake = SimpleNamespace()
    fake._stage_cfg = GlmLoopStageConfig(
        prelude_layers=1,
        loop_layers=1,
        cycles=2,
        coda_layers=1,
        loop_swa_window=4,
        index_topk=4,
    )
    fake.config = SimpleNamespace(hidden_size=8, index_topk_pattern="FFSF")
    fake._topk_plan = resolve_boundary_topk_anchors(fake._stage_cfg, fake.config.index_topk_pattern)
    fake._anchor_topk_buffers = {1: anchor_buf}
    fake.embed_tokens = SimpleNamespace(weight=torch.zeros((16, 8), dtype=torch.float32))
    fake._step_cache = None
    fake._next_norms_bound = True
    fake._reset_step_cache = lambda: None
    fake._reset_stage_transient_state = lambda: None

    def _fake_run_stage_op(
        step,
        variant,
        fn,
        stack,
        positions,
        *extra_inputs,
        stack_input_blocks,
        stack_output_blocks,
    ):
        recorded_variants.append((variant, tuple(stack.shape), len(extra_inputs)))
        return stack[0], False

    fake._run_stage_op = _fake_run_stage_op
    fake._exec_prelude_ids = lambda *a: None
    fake._exec_prelude_embeds = lambda *a: None
    fake._exec_core = lambda *a: None
    fake._exec_coda = lambda *a: None
    fake._forward_prelude = lambda *a: LoopGlmModel._forward_prelude(fake, *a)  # type: ignore[arg-type]
    fake._forward_core = lambda *a: LoopGlmModel._forward_core(fake, *a)  # type: ignore[arg-type]
    fake._forward_coda = lambda *a: LoopGlmModel._forward_coda(fake, *a)  # type: ignore[arg-type]
    monkeypatch.setattr(glm_model_mod, "reset_glm_loop_normed_state", lambda: None)

    states: LoopStateStore = {}
    positions = torch.zeros(3, dtype=torch.long)
    input_ids = torch.zeros(3, dtype=torch.long)

    for op in (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CODA):
        anchor_buf.fill_(99)
        step = LoopExecution(op, (), states, {}, None)
        step.is_dp_dummy = True
        out = (
            LoopGlmModel._forward_prelude(fake, step, input_ids, positions, None, None)  # type: ignore[arg-type]
            if op is LoopOp.PRELUDE
            else (
                LoopGlmModel._forward_core(fake, step, positions, None)  # type: ignore[arg-type]
                if op is LoopOp.CORE
                else LoopGlmModel._forward_coda(fake, step, positions, None)  # type: ignore[arg-type]
            )
        )
        assert out.shape == (3, 8)
        assert states == {}
        if op is LoopOp.CORE:
            # CORE dummy must fill rows [0:3) with empty topk (col 0 == 0, rest == -1).
            assert torch.equal(anchor_buf[:3, 0], torch.zeros(3, dtype=torch.int32))
            assert torch.equal(anchor_buf[:3, 1:], torch.full((3, 3), -1, dtype=torch.int32))
            assert torch.equal(anchor_buf[3], torch.full((4,), 99, dtype=torch.int32))

    assert recorded_variants == [
        (("prelude_ids",), (1, 3, 8), 1),
        (("core", 1, False), (1, 3, 8), 1),
        (("coda",), (1, 3, 8), 0),
    ]


def test_glm_loop_non_rlt_native_path_allows_specialized_decode_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-RLT `vllm serve` with `vllm-rlt` installed must not fail on SM100 specialized_decode."""
    pytest.importorskip("vllm.models.glm_loop")
    from vllm.models.glm_loop.nvidia.model import GlmLoopModel

    import vllm_rlt.models.glm_loop.model as glm_model_mod
    from vllm_rlt.models.glm_loop.model import LoopGlmModel
    from vllm_rlt.worker.loop_execution import loop_execution

    native_calls: list[tuple[Any, ...]] = []

    def _fake_parent_init(self: Any, *, vllm_config: Any, prefix: str = "") -> None:
        del vllm_config, prefix
        self.config = SimpleNamespace(
            loop_prelude_layers=1,
            loop_layers=1,
            loop_cycles=2,
            loop_coda_layers=1,
            loop_swa_window=128,
            index_topk=2048,
            index_topk_pattern="FFSF",
        )
        self.layers = []
        self.decode_boundaries = object()  # Simulates SM100 specialized_decode active.

    def _fake_parent_forward(
        self: Any,
        input_ids: Any,
        positions: Any,
        intermediate_tensors: Any = None,
        inputs_embeds: Any = None,
    ) -> torch.Tensor:
        native_calls.append((input_ids, positions, intermediate_tensors, inputs_embeds))
        return torch.ones((2, 4))

    monkeypatch.setattr(GlmLoopModel, "__init__", _fake_parent_init)
    monkeypatch.setattr(GlmLoopModel, "forward", _fake_parent_forward)
    monkeypatch.setattr(glm_model_mod, "get_pp_group", lambda: SimpleNamespace(world_size=1))

    # 1. Construction succeeds even when upstream specialized_decode is active.
    model = LoopGlmModel(vllm_config=SimpleNamespace())  # type: ignore[arg-type]
    assert model._anchor_topk_buffers is None

    # 2. Native non-RLT forward (`loop_execution.get() is None`) delegates cleanly to upstream.
    out = model.forward(torch.tensor([1, 2]), torch.tensor([0, 1]))
    assert len(native_calls) == 1 and out.shape == (2, 4)

    # 3. RLT startup validation and RLT stage forward fail closed on specialized_decode.
    with pytest.raises(ValueError, match="specialized_decode"):
        model.validate_rlt_runtime()

    step = LoopExecution(LoopOp.PRELUDE, (), {}, {}, None)
    tok = loop_execution.set(step)
    try:
        with pytest.raises(ValueError, match="specialized_decode"):
            model.forward(torch.tensor([1, 2]), torch.tensor([0, 1]))
    finally:
        loop_execution.reset(tok)


def test_glm_loop_non_rlt_native_path_allows_non_glm54_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-RLT `vllm serve` must construct and forward non-GLM-5.4 geometries cleanly."""
    pytest.importorskip("vllm.models.glm_loop")
    from vllm.models.glm_loop.nvidia.model import GlmLoopModel

    import vllm_rlt.models.glm_loop.model as glm_model_mod
    from vllm_rlt.models.glm_loop.model import LoopGlmModel
    from vllm_rlt.worker.loop_execution import loop_execution

    native_calls: list[int] = []

    def _fake_parent_init(self: Any, *, vllm_config: Any, prefix: str = "") -> None:
        del vllm_config, prefix
        self.config = SimpleNamespace(
            loop_prelude_layers=0,
            loop_layers=4,
            loop_cycles=1,
            loop_coda_layers=0,
            loop_swa_window=128,
            index_topk=2048,
            index_topk_pattern=None,
        )
        self.layers = []
        self.decode_boundaries = None

    def _fake_parent_forward(
        self: Any,
        input_ids: Any,
        positions: Any,
        intermediate_tensors: Any = None,
        inputs_embeds: Any = None,
    ) -> torch.Tensor:
        del input_ids, positions, intermediate_tensors, inputs_embeds
        native_calls.append(1)
        return torch.zeros((2, 4))

    monkeypatch.setattr(GlmLoopModel, "__init__", _fake_parent_init)
    monkeypatch.setattr(GlmLoopModel, "forward", _fake_parent_forward)
    monkeypatch.setattr(glm_model_mod, "get_pp_group", lambda: SimpleNamespace(world_size=1))

    # 1. Construction succeeds for non-GLM-5.4 geometry with missing index_topk_pattern.
    model = LoopGlmModel(vllm_config=SimpleNamespace())  # type: ignore[arg-type]
    assert model._rlt_stage_cfg is None and model._rlt_topk_plan is None

    # 2. Native non-RLT forward delegates cleanly to upstream without triggering RLT checks.
    out = model.forward(torch.tensor([1, 2]), torch.tensor([0, 1]))
    assert len(native_calls) == 1 and out.shape == (2, 4)

    # 3. RLT startup validation and stage forward fail closed with ValueError.
    with pytest.raises(ValueError, match="loop_prelude_layers"):
        model.validate_rlt_runtime()

    step = LoopExecution(LoopOp.PRELUDE, (), {}, {}, None)
    tok = loop_execution.set(step)
    try:
        with pytest.raises(ValueError, match="loop_prelude_layers"):
            model.forward(torch.tensor([1, 2]), torch.tensor([0, 1]))
    finally:
        loop_execution.reset(tok)


def test_glm_loop_full_graph_metadata_fp8_mixed_and_separate_modes() -> None:
    """`GlmLoopFullGraphMetadata` stages FP8 mixed-batch & separate P/D safely and fails closed."""
    from dataclasses import dataclass, field

    from vllm_rlt.models.glm_loop.graph import GlmLoopFullGraphMetadata
    from vllm_rlt.worker.cuda_graph import _metadata_layout

    class _FakeSchedMeta:
        def __init__(self) -> None:
            self.initialized_tag: str | None = None

    @dataclass
    class _FakeFP8KernelMeta:
        scheduler_metadata: _FakeSchedMeta
        dummy_block_table: torch.Tensor
        cache_lens: torch.Tensor
        chunk_scheduler_metadata: dict[int, _FakeSchedMeta] = field(default_factory=dict)

    @dataclass
    class _FakeFP8SeparateDecode:
        seq_lens: torch.Tensor
        kernel_metadata: _FakeFP8KernelMeta
        decode_query_len: int = 1

    @dataclass
    class _FakeFP8Separate:
        decode: _FakeFP8SeparateDecode | None = None
        prefill: object | None = None

    @dataclass
    class _FakeFlashMLAMeta:
        num_actual_tokens: int
        num_decodes: int
        num_decode_tokens: int
        num_prefills: int = 0
        num_prefill_tokens: int = 0
        fp8_use_mixed_batch: bool = True
        fp8_extra_metadata: Any = None
        bank_scheduler_metadata: dict[tuple[int, int], _FakeSchedMeta] = field(default_factory=dict)

    dummy_bt = torch.zeros((4, 1), dtype=torch.int32)
    cache_lens = torch.full((4,), 8192, dtype=torch.int32)
    seq_lens = torch.tensor([12, 14, 16, 18], dtype=torch.int32)
    persistent = {
        dummy_bt.untyped_storage().data_ptr(),
        cache_lens.untyped_storage().data_ptr(),
        seq_lens.untyped_storage().data_ptr(),
    }

    # 1. Mixed-batch mode (TP4/TP8): isolated FlashMLASchedMeta + bank_scheduler_metadata.
    live_sched_cap = _FakeSchedMeta()
    live_meta_cap = _FakeFlashMLAMeta(
        num_actual_tokens=4,
        num_decodes=4,
        num_decode_tokens=4,
        fp8_use_mixed_batch=True,
        fp8_extra_metadata=_FakeFP8KernelMeta(
            scheduler_metadata=live_sched_cap,
            dummy_block_table=dummy_bt[:1],
            cache_lens=cache_lens[:1],
        ),
    )
    stager = GlmLoopFullGraphMetadata.try_create({"layer.0": live_meta_cap}, persistent)
    assert stager is not None
    staged = stager.metadata["layer.0"]
    assert staged.fp8_extra_metadata.scheduler_metadata is not live_sched_cap
    assert staged.bank_scheduler_metadata is not live_meta_cap.bank_scheduler_metadata

    # Simulate FULL-mode warmup populating staged lazy scheduler & CORE[1] bank schedulers.
    staged.fp8_extra_metadata.scheduler_metadata.initialized_tag = "warmed"
    staged.bank_scheduler_metadata[(2048, 4)] = _FakeSchedMeta()
    staged.bank_scheduler_metadata[(128, 4)] = _FakeSchedMeta()

    # Live replay builds fresh uninitialized FlashMLASchedMeta + empty bank_scheduler_metadata.
    live_meta_rep = _FakeFlashMLAMeta(
        num_actual_tokens=4,
        num_decodes=4,
        num_decode_tokens=4,
        fp8_use_mixed_batch=True,
        fp8_extra_metadata=_FakeFP8KernelMeta(
            scheduler_metadata=_FakeSchedMeta(),
            dummy_block_table=dummy_bt[:1],
            cache_lens=cache_lens[:1],
        ),
    )
    out = stager.stage({"layer.0": live_meta_rep})
    assert out is stager.metadata
    assert out["layer.0"].fp8_extra_metadata.scheduler_metadata.initialized_tag == "warmed"
    assert set(out["layer.0"].bank_scheduler_metadata.keys()) == {(2048, 4), (128, 4)}

    # Non-empty chunk_scheduler_metadata on live replay fails closed.
    live_meta_chunked = _FakeFlashMLAMeta(
        num_actual_tokens=4,
        num_decodes=4,
        num_decode_tokens=4,
        fp8_use_mixed_batch=True,
        fp8_extra_metadata=_FakeFP8KernelMeta(
            scheduler_metadata=_FakeSchedMeta(),
            dummy_block_table=dummy_bt[:1],
            cache_lens=cache_lens[:1],
            chunk_scheduler_metadata={8192: _FakeSchedMeta()},
        ),
    )
    assert stager.stage({"layer.0": live_meta_chunked}) is None

    # 2. Separate P/D mode (DP4/DP8): borrows decode seq_lens + validates decode_query_len,
    #    fails closed on prefill != None or decode_query_len change.
    sep_cap = _FakeFlashMLAMeta(
        num_actual_tokens=4,
        num_decodes=4,
        num_decode_tokens=4,
        fp8_use_mixed_batch=False,
        fp8_extra_metadata=_FakeFP8Separate(
            decode=_FakeFP8SeparateDecode(
                seq_lens=seq_lens,
                kernel_metadata=_FakeFP8KernelMeta(
                    scheduler_metadata=_FakeSchedMeta(),
                    dummy_block_table=dummy_bt,
                    cache_lens=cache_lens,
                ),
                decode_query_len=1,
            ),
            prefill=None,
        ),
    )
    sep_stager = GlmLoopFullGraphMetadata.try_create({"layer.0": sep_cap}, persistent)
    assert sep_stager is not None
    assert _metadata_layout({"layer.0": live_meta_cap}) != _metadata_layout({"layer.0": sep_cap})

    sep_bad_qlen = _FakeFlashMLAMeta(
        num_actual_tokens=4,
        num_decodes=4,
        num_decode_tokens=4,
        fp8_use_mixed_batch=False,
        fp8_extra_metadata=_FakeFP8Separate(
            decode=_FakeFP8SeparateDecode(
                seq_lens=seq_lens,
                kernel_metadata=_FakeFP8KernelMeta(
                    scheduler_metadata=_FakeSchedMeta(),
                    dummy_block_table=dummy_bt,
                    cache_lens=cache_lens,
                ),
                decode_query_len=2,
            ),
            prefill=None,
        ),
    )
    assert sep_stager.stage({"layer.0": sep_bad_qlen}) is None

    sep_prefill = _FakeFlashMLAMeta(
        num_actual_tokens=4,
        num_decodes=4,
        num_decode_tokens=4,
        fp8_use_mixed_batch=False,
        fp8_extra_metadata=_FakeFP8Separate(
            decode=sep_cap.fp8_extra_metadata.decode, prefill=object()
        ),
    )
    assert GlmLoopFullGraphMetadata.try_create({"layer.0": sep_prefill}, persistent) is None

    # 3. Dataclass `scheduler_metadata` (matching FlashMLASchedMeta dataclass struct)
    #    must be isolated rather than descended into or aliased, and builtin types fail closed.
    @dataclass
    class _FakeDataclassSchedMeta:
        tile_scheduler_metadata: torch.Tensor | None = None
        have_initialized: bool = False

    @dataclass
    class _FakeFP8DataclassKernelMeta:
        scheduler_metadata: Any
        dummy_block_table: torch.Tensor
        cache_lens: torch.Tensor

    dc_sched_cap = _FakeDataclassSchedMeta()
    dc_meta_cap = _FakeFlashMLAMeta(
        num_actual_tokens=4,
        num_decodes=4,
        num_decode_tokens=4,
        fp8_use_mixed_batch=True,
        fp8_extra_metadata=_FakeFP8DataclassKernelMeta(
            scheduler_metadata=dc_sched_cap,
            dummy_block_table=dummy_bt[:1],
            cache_lens=cache_lens[:1],
        ),
    )
    dc_stager = GlmLoopFullGraphMetadata.try_create({"layer.0": dc_meta_cap}, persistent)
    assert dc_stager is not None
    dc_staged_sched = dc_stager.metadata["layer.0"].fp8_extra_metadata.scheduler_metadata
    assert isinstance(dc_staged_sched, _FakeDataclassSchedMeta)
    assert dc_staged_sched is not dc_sched_cap
    dc_staged_sched.have_initialized = True
    assert dc_sched_cap.have_initialized is False

    dc_meta_rep = _FakeFlashMLAMeta(
        num_actual_tokens=4,
        num_decodes=4,
        num_decode_tokens=4,
        fp8_use_mixed_batch=True,
        fp8_extra_metadata=_FakeFP8DataclassKernelMeta(
            scheduler_metadata=_FakeDataclassSchedMeta(),
            dummy_block_table=dummy_bt[:1],
            cache_lens=cache_lens[:1],
        ),
    )
    dc_out = dc_stager.stage({"layer.0": dc_meta_rep})
    assert dc_out is dc_stager.metadata
    assert dc_out["layer.0"].fp8_extra_metadata.scheduler_metadata.have_initialized is True

    # Builtin scalar/container `scheduler_metadata` must fail closed instead of calling `cls()`.
    bad_builtin_sched = _FakeFlashMLAMeta(
        num_actual_tokens=4,
        num_decodes=4,
        num_decode_tokens=4,
        fp8_use_mixed_batch=True,
        fp8_extra_metadata=_FakeFP8DataclassKernelMeta(
            scheduler_metadata=0,
            dummy_block_table=dummy_bt[:1],
            cache_lens=cache_lens[:1],
        ),
    )
    assert GlmLoopFullGraphMetadata.try_create({"layer.0": bad_builtin_sched}, persistent) is None


def test_prepared_batch_reused_and_promoted_from_explicit_position_prelude_to_core(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`CORE[0]` reuses and promotes `PreparedBatch` built by lookahead `PRELUDE`."""
    import vllm_rlt.worker.input_batch as ib_mod
    from vllm_rlt.worker.input_batch import LoopInputBuilder
    from vllm_rlt.worker.loop_execution import PreparedBatch, loop_execution

    builder = LoopInputBuilder()
    row_keys = (("req-1", 0, 2048, 2048, True),)
    batch_desc = SimpleNamespace(cg_mode="NONE", num_tokens=2048)
    cached_batch = SimpleNamespace(req_ids=["req-1"], num_tokens=2048)
    span_core = LoopSpan("req-1", 2048, 2048, 0, prefill=True)

    # Simulate PreparedBatch created by explicit_positions=True PRELUDE (keep_model_state=False,
    # packed_state=None because PRELUDE stored state in states_by_request).
    prepared = PreparedBatch(
        row_keys=row_keys,
        descriptor=batch_desc,  # type: ignore[arg-type]
        input_batch=cached_batch,  # type: ignore[arg-type]
        keep_model_state=False,
    )
    builder.prepared_batch = prepared

    monkeypatch.setattr(
        builder,
        "_resolve_input_rows",
        lambda runner, step, state, loras, allow_drafts=True: (row_keys, (span_core,)),
    )
    rebuilt: list[int] = []
    monkeypatch.setattr(
        ib_mod,
        "_prepare_base_inputs",
        lambda *a, **kw: rebuilt.append(1) or cached_batch,
    )

    step = LoopExecution(LoopOp.CORE, (span_core,), {}, {}, None)
    step.explicit_positions = False
    runner = SimpleNamespace(_loop_cudagraph_manager=None)
    tok = loop_execution.set(step)
    try:
        out = builder.prepare_inputs(
            runner,  # type: ignore[arg-type]
            SimpleNamespace(),  # type: ignore[arg-type]
            SimpleNamespace(),  # type: ignore[arg-type]
            batch_desc,  # type: ignore[arg-type]
            0,
        )
    finally:
        loop_execution.reset(tok)

    assert out is cached_batch
    assert rebuilt == []
    assert prepared.keep_model_state is True
    assert step.prepared_batch is prepared
    assert step.ordered_spans == (span_core,)
