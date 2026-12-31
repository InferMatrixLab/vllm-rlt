"""Unit and stage-parity tests for the GLM-5.4 vLLM-RLT adapter."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.models.glm_loop.config import (
    is_glm_loop_text_config,
    resolve_boundary_topk_anchors,
    resolve_rlt_glm_loop_layout,
    slot_range_for_op,
    validate_rlt_glm_loop_layout,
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
    architecture: str = "GlmLoopForConditionalGeneration",
    supports_multimodal_inputs: bool = False,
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
    return SimpleNamespace(
        architecture=architecture,
        hf_text_config=text,
        supports_multimodal_inputs=supports_multimodal_inputs,
    )


def _make_layout(
    *,
    prelude_layers: int = 26,
    loop_layers: int = 28,
    cycles: int = 2,
    coda_layers: int = 24,
) -> Any:
    """Build an upstream-compatible layout object for pure-Python tests."""
    cycle_starts = tuple(prelude_layers + k * loop_layers for k in range(cycles))
    first_coda_slot = prelude_layers + cycles * loop_layers
    return SimpleNamespace(
        prelude_layers=prelude_layers,
        loop_layers=loop_layers,
        cycles=cycles,
        coda_layers=coda_layers,
        physical_layers=prelude_layers + loop_layers + coda_layers,
        effective_layers=first_coda_slot + coda_layers,
        first_cycle_start=prelude_layers,
        first_loop_end=prelude_layers + loop_layers,
        cycle_starts=cycle_starts,
        first_coda_slot=first_coda_slot,
        alias_pairs=tuple(
            (cycle_starts[cycle] + offset, prelude_layers + offset)
            for cycle in range(1, cycles)
            for offset in range(loop_layers)
        ),
    )


def test_glm54_layout_and_config_validation() -> None:
    pytest.importorskip("vllm.models.glm_loop")
    from vllm.models.glm_loop.common.layout import resolve_glm_loop_layout

    cfg = _glm54_model_config()
    assert is_glm_loop_text_config(cfg.hf_text_config)
    glm_layout = resolve_rlt_glm_loop_layout(cfg.hf_text_config)
    assert glm_layout.physical_layers == 78
    assert glm_layout.effective_layers == 106
    assert slot_range_for_op(glm_layout, LoopOp.PRELUDE) == (0, 26)
    assert slot_range_for_op(glm_layout, LoopOp.CORE, 0) == (26, 54)
    assert slot_range_for_op(glm_layout, LoopOp.CORE, 1) == (54, 82)
    assert slot_range_for_op(glm_layout, LoopOp.CODA) == (82, 106)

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
        slot_range_for_op(glm_layout, LoopOp.CORE, 2)
    with pytest.raises(ValueError, match="loop_cycles"):
        resolve_rlt_glm_loop_layout(_glm54_model_config(cycles=1).hf_text_config)
    with pytest.raises(ValueError, match="index_topk"):
        resolve_rlt_glm_loop_layout(_glm54_model_config(index_topk=1024).hf_text_config)
    # Upstream allows empty Prelude/Coda; RLT explicitly rejects them.
    empty_prelude = resolve_glm_loop_layout(_glm54_model_config(prelude=0).hf_text_config)
    with pytest.raises(ValueError, match="loop_prelude_layers"):
        validate_rlt_glm_loop_layout(empty_prelude)
    empty_coda = resolve_glm_loop_layout(_glm54_model_config(coda=0).hf_text_config)
    with pytest.raises(ValueError, match="loop_coda_layers"):
        validate_rlt_glm_loop_layout(empty_coda)


def test_glm54_boundary_topk_plan_matches_checkpoint() -> None:
    glm_layout = _make_layout()
    pattern = _glm54_expanded_pattern()
    plan = resolve_boundary_topk_anchors(glm_layout, pattern)

    assert plan.prelude_to_core0_anchor is None
    assert plan.cycle0_anchors == (26, 30, 34, 38, 42, 46, 50)
    assert plan.cycle0_to_coda_anchor is None

    assert plan.anchors_for_next_stage(LoopOp.PRELUDE, 0, 2) == ()
    assert plan.anchors_consumed_by_stage(LoopOp.CORE, 0) == ()
    assert plan.anchors_for_next_stage(LoopOp.CORE, 0, 2) is plan.cycle0_anchors
    assert plan.anchors_consumed_by_stage(LoopOp.CORE, 1) is plan.cycle0_anchors
    assert plan.anchors_for_next_stage(LoopOp.CORE, 1, 2) == ()
    assert plan.anchors_consumed_by_stage(LoopOp.CODA, 0) == ()


def test_boundary_topk_plan_handles_cross_boundary_shared_slots() -> None:
    # P=2, L=4, K=2, C=2 -> 12 effective slots:
    # prelude: 0=F, 1=S | cycle0: 2=S, 3=F, 4=S, 5=S | cycle1: 6..9=S | coda: 10=S, 11=F
    glm_layout = _make_layout(prelude_layers=2, loop_layers=4, cycles=2, coda_layers=2)
    pattern = "FS" + "SFSS" + "SSSS" + "SF"
    plan = resolve_boundary_topk_anchors(glm_layout, pattern)

    assert plan.prelude_to_core0_anchor == 0
    assert plan.cycle0_anchors == (0, 3)
    assert plan.cycle0_to_coda_anchor == 3
    assert plan.anchors_for_next_stage(LoopOp.PRELUDE, 0, 2) == (0,)
    assert plan.anchors_consumed_by_stage(LoopOp.CORE, 0) == (0,)
    assert plan.anchors_for_next_stage(LoopOp.CORE, 0, 2) is plan.cycle0_anchors
    assert plan.anchors_consumed_by_stage(LoopOp.CORE, 1) is plan.cycle0_anchors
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
    expected_hidden_ab = hidden_ab.clone()
    expected_beta_ab = beta_ab.clone()
    topk_26_ab = torch.arange(20, dtype=torch.int32).view(5, 4)
    topk_30_ab = (torch.arange(20, dtype=torch.int32) + 100).view(5, 4)
    anchor_bufs[26][:5].copy_(topk_26_ab)
    anchor_bufs[30][:5].copy_(topk_30_ab)
    orig_26_ptr = anchor_bufs[26].data_ptr()
    orig_30_ptr = anchor_bufs[30].data_ptr()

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

    # Multi-span unpack stores views of one owned snapshot per field, never
    # pointing into reusable source or anchor buffers.
    st_a = store["req-a"][0]
    st_b = store["req-b"][5]
    assert isinstance(st_a, GlmLoopSpanState) and isinstance(st_b, GlmLoopSpanState)
    assert st_a.hidden.untyped_storage().data_ptr() == st_b.hidden.untyped_storage().data_ptr()
    assert st_a.hidden.untyped_storage().data_ptr() != hidden_ab.untyped_storage().data_ptr()
    assert st_a.beta is not None and st_b.beta is not None
    assert st_a.beta.untyped_storage().data_ptr() == st_b.beta.untyped_storage().data_ptr()
    assert st_a.beta.untyped_storage().data_ptr() != beta_ab.untyped_storage().data_ptr()
    assert st_a.topk is not None and st_b.topk is not None
    for anchor in (26, 30):
        assert (
            st_a.topk[anchor].untyped_storage().data_ptr()
            == st_b.topk[anchor].untyped_storage().data_ptr()
        )
        assert (
            st_a.topk[anchor].untyped_storage().data_ptr()
            != anchor_bufs[anchor].untyped_storage().data_ptr()
        )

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
    # Batched torch.cat(..., out=buf[:live_rows]) writes directly in place.
    assert anchor_bufs[26].data_ptr() == orig_26_ptr
    assert anchor_bufs[30].data_ptr() == orig_30_ptr

    # Padding rows 5..7 must be zeroed for hidden/beta and set to empty_topk [0, -1, -1, -1].
    assert torch.equal(packed_h[:3], expected_hidden_ab[2:5])
    assert torch.equal(packed_h[3:5], expected_hidden_ab[0:2])
    assert torch.equal(packed_b[:3], expected_beta_ab[2:5])
    assert torch.equal(packed_b[3:5], expected_beta_ab[0:2])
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

    # Single-span exact non-cloned fast path avoids copying hidden/beta, while
    # single-span padded restore uses copy_ + fill_empty_topk.
    single_span = LoopSpan("req-single", token_start=0, token_count=2, depth=0, prefill=False)
    single_h = torch.randn(2, 16)
    single_b = torch.rand(2, 1)
    store_single: LoopStateStore = {}
    store_stage_states(
        store_single, (single_span,), single_h, single_b, anchor_bufs, (), clone=False
    )
    saved_single = store_single["req-single"][0]
    assert isinstance(saved_single, GlmLoopSpanState)
    assert saved_single.hidden is single_h
    assert saved_single.beta is single_b

    anchor_bufs[26][:2].copy_(topk_26_ab[:2])
    store_single_topk: LoopStateStore = {}
    store_stage_states(
        store_single_topk,
        (single_span,),
        single_h,
        single_b,
        anchor_bufs,
        (26,),
        clone=True,
    )
    anchor_bufs[26].fill_(555)
    ph, pb = pop_and_pack_stage_states(
        store_single_topk,
        (single_span,),
        total_rows=4,
        anchor_buffers=anchor_bufs,
        restore_anchor_ids=(26,),
        expect_beta=True,
    )
    assert torch.equal(ph[:2], single_h) and torch.equal(ph[2:], torch.zeros(2, 16))
    assert pb is not None and torch.equal(pb[:2], single_b)
    assert torch.equal(anchor_bufs[26][:2], topk_26_ab[:2])
    assert torch.equal(anchor_bufs[26][2:4], torch.tensor([[0, -1, -1, -1]] * 2, dtype=torch.int32))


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
        if positions.ndim == 2:
            weights = torch.tensor([1.0, 0.37, 0.13], dtype=x.dtype, device=x.device).unsqueeze(-1)
            pos_scalar = (positions.to(x.dtype) * weights).sum(dim=0)
            pos_int = (
                positions[0].to(torch.int32)
                + positions[1].to(torch.int32) * 5
                + positions[2].to(torch.int32) * 11
            )
        else:
            pos_scalar = positions.to(x.dtype)
            pos_int = positions.to(torch.int32)
        pos_f = pos_scalar.unsqueeze(-1) * 0.01
        if self.is_anchor:
            # Deterministic logical Top-K derived from position + hidden activation.
            base = (pos_int.unsqueeze(-1) * 3 + self.slot) % 17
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
        self.layout = _make_layout(
            prelude_layers=2,
            loop_layers=4,
            cycles=cycles,
            coda_layers=2,
        )
        # P=2 (F,S), L=4 (F,S,F,S), K-1 later cycles (all S), C=2 (F,S)
        self.pattern = "FS" + "FSFS" + ("SSSS" * (cycles - 1)) + "FS"
        self.topk_plan = resolve_boundary_topk_anchors(self.layout, self.pattern)
        self.embed = nn.Embedding(64, hidden_size)
        self.norm = nn.RMSNorm(hidden_size, eps=1e-5)
        self.loop_damp_gates = nn.ModuleList(nn.Linear(hidden_size, 1) for _ in range(cycles))

        shared_buf = torch.zeros(16, 4, dtype=torch.int32)
        self.anchor_buffers: dict[int, torch.Tensor] = {}
        layers: list[nn.Module] = []
        cycle0_projs: dict[int, nn.Linear] = {}
        cycle0_bufs: dict[int, torch.Tensor] = {}

        cur_buf = shared_buf
        for slot in range(self.layout.effective_layers):
            is_f = self.pattern[slot] == "F"
            if slot < self.layout.first_cycle_start:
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
            elif slot < self.layout.first_loop_end:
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
            elif slot < self.layout.first_coda_slot:
                offset = (slot - self.layout.first_cycle_start) % self.layout.loop_layers
                src = self.layout.first_cycle_start + offset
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

    def forward_native(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact monolithic upstream GlmLoopModel.forward reference."""
        cfg = self.layout
        boundaries = set(cfg.cycle_starts)
        boundaries.add(cfg.first_coda_slot)

        if inputs_embeds is not None:
            h = inputs_embeds.clone()
        else:
            assert input_ids is not None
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
        inputs_embeds: torch.Tensor | None = None,
        use_prepared: bool = False,
    ) -> torch.Tensor:
        """Run one stage using the exact production GLM-5.4 state + layer helpers."""
        cfg = self.layout
        prepared = step.prepared_batch if use_prepared else None
        total_rows = int(positions.shape[-1])
        live_rows = sum(s.token_count for s in step.ordered_spans)

        if step.op is LoopOp.PRELUDE:
            if prepared is not None:
                prepared.unpack_state()
            if inputs_embeds is not None:
                h = inputs_embeds.clone()
            else:
                assert input_ids is not None
                h = self.embed(input_ids)
            start, end = slot_range_for_op(cfg, LoopOp.PRELUDE)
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
            start, end = slot_range_for_op(cfg, LoopOp.CORE, depth)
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
        start, end = slot_range_for_op(cfg, LoopOp.CODA)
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
    pytest.importorskip("vllm.models.glm_loop")
    from tests.plugin._scheduler_helpers import complete, request

    scheduler = scheduler_factory(
        architecture="GlmLoopForConditionalGeneration",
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
    pytest.importorskip("vllm.models.glm_loop")
    from tests.plugin._scheduler_helpers import complete, request

    scheduler = scheduler_factory(
        architecture="GlmLoopForConditionalGeneration",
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


def test_glm_loop_state_validation_and_anchor_buffer_binding() -> None:
    """Explicit ValueError on bad beta/topk shapes and direct anchor buffer binding."""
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

    # Anchor lookup reads `self.layers[anchor].self_attn.topk_indices_buffer` directly
    # without falling back to nested `self_attn.impl`.
    pytest.importorskip("vllm.models.glm_loop")
    from vllm_rlt.models.glm_loop.model import LoopGlmModel

    layout = _make_layout(prelude_layers=1, loop_layers=1, cycles=2, coda_layers=1)
    fake = SimpleNamespace()
    fake.loop_layout = layout
    fake._topk_plan = resolve_boundary_topk_anchors(layout, "FFSF")
    anchor_buf = torch.zeros((4, 4), dtype=torch.int32)

    fake.layers = [
        SimpleNamespace(self_attn=SimpleNamespace(topk_indices_buffer=None)),
        SimpleNamespace(
            self_attn=SimpleNamespace(
                topk_indices_buffer=None, impl=SimpleNamespace(topk_indices_buffer=anchor_buf)
            )
        ),
        SimpleNamespace(self_attn=SimpleNamespace(topk_indices_buffer=anchor_buf)),
        SimpleNamespace(self_attn=SimpleNamespace(topk_indices_buffer=None)),
    ]
    with pytest.raises(RuntimeError, match="does not expose topk_indices_buffer"):
        LoopGlmModel._resolve_anchor_topk_buffers(fake)  # type: ignore[arg-type]

    fake.layers[1] = SimpleNamespace(self_attn=SimpleNamespace(topk_indices_buffer=anchor_buf))
    resolved = LoopGlmModel._resolve_anchor_topk_buffers(fake)  # type: ignore[arg-type]
    assert resolved == {1: anchor_buf}


@pytest.mark.parametrize(
    "pattern",
    [
        "FS" + "FSFS" + "SSSS" + "FS",
        "FS" + "SFSS" + "SSSS" + "SF",
    ],
)
def test_glm_loop_upstream_slot_builder_shares_anchor_topk_buffers(
    monkeypatch: pytest.MonkeyPatch,
    pattern: str,
) -> None:
    """Verify upstream `_GlmLoopSlotBuilder` + `GlmLoopLaterCycleDecoderLayer` share each
    cycle-0 anchor Top-K tensor with every paired later-cycle layer and its backend impl."""
    pytest.importorskip("vllm.models.glm_loop")
    import vllm.models.glm_loop.nvidia.model as upstream_model_mod
    from vllm.models.glm_loop.common.layout import resolve_glm_loop_layout
    from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroupBuilder

    from vllm_rlt.models.glm_loop.model import LoopGlmModel

    text_cfg = _glm54_model_config(prelude=2, loop_layers=4, cycles=2, coda=2).hf_text_config
    text_cfg.index_topk_pattern = pattern
    layout = resolve_glm_loop_layout(text_cfg)
    shared_buffer = torch.empty((4, 8), dtype=torch.int32)
    monkeypatch.setattr(torch, "Stream", lambda **_kwargs: object())
    monkeypatch.setattr(torch, "Event", lambda **_kwargs: object())
    index_group_builder = SparseMLAIndexGroupBuilder(shared_buffer, max_decode_rows=4)
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=text_cfg))

    class _FakeAttn(nn.Module):
        def __init__(
            self,
            *,
            vllm_config: Any,
            config: Any,
            prefix: str,
            topk_indices_buffer: torch.Tensor,
            index_group_builder: SparseMLAIndexGroupBuilder,
        ) -> None:
            del vllm_config, config
            super().__init__()
            self.layer_name = prefix
            self.topk_indices_buffer = topk_indices_buffer
            slot = int(prefix.split(".")[-2])
            is_anchor = pattern[slot] == "F"
            group, _ = index_group_builder.register_layer(is_anchor)
            self.impl = SimpleNamespace(
                topk_indices_buffer=topk_indices_buffer,
                index_group=group,
            )

        def share_glm_loop_source(self, source: Any, window: int) -> None:
            self.loop_source_layer_name = source.layer_name
            self.loop_window = window

    class _FakeDecoderLayer(nn.Module):
        def __init__(
            self,
            *,
            vllm_config: Any,
            prefix: str,
            topk_indices_buffer: torch.Tensor,
            index_group_builder: SparseMLAIndexGroupBuilder,
        ) -> None:
            super().__init__()
            self.hidden_size = 16
            self.use_sequence_parallel = False
            self.routed_scaling_factor = 1.0
            self.self_attn = _FakeAttn(
                vllm_config=vllm_config,
                config=vllm_config.model_config.hf_config,
                prefix=f"{prefix}.self_attn",
                topk_indices_buffer=topk_indices_buffer,
                index_group_builder=index_group_builder,
            )
            self.input_layernorm = nn.Identity()
            self.post_attention_layernorm = nn.Identity()
            self.mlp = nn.Identity()
            self.mlp_output_reduced = False

    monkeypatch.setattr(upstream_model_mod, "GlmLoopDecoderLayer", _FakeDecoderLayer)
    monkeypatch.setattr(upstream_model_mod, "GlmLoopLaterCycleAttention", _FakeAttn)

    slot_builder = upstream_model_mod._GlmLoopSlotBuilder(
        vllm_config, layout, shared_buffer, index_group_builder
    )
    layers = [slot_builder.build(f"model.layers.{slot}") for slot in range(layout.effective_layers)]

    plan = resolve_boundary_topk_anchors(layout, pattern)
    fake_model = SimpleNamespace(layers=layers, _topk_plan=plan)
    resolved = LoopGlmModel._resolve_anchor_topk_buffers(fake_model)  # type: ignore[arg-type]
    assert tuple(resolved) == plan.cycle0_anchors

    # Every later-cycle slot must share the exact cycle-0 anchor buffer object
    # on both `self_attn` and `self_attn.impl` (and its index group).
    for later_slot, src_slot in layout.alias_pairs:
        anchor = src_slot
        while pattern[anchor] != "F":
            anchor -= 1
        expected = resolved[anchor]
        later_attn = layers[later_slot].self_attn
        assert later_attn.topk_indices_buffer is expected
        assert later_attn.impl.topk_indices_buffer is expected
        if later_attn.impl.index_group is not None:
            assert later_attn.impl.index_group.logical_topk_indices is expected

    # When coda starts on a shared ('S') slot, it must inherit cycle-0's final anchor buffer.
    if plan.cycle0_to_coda_anchor is not None:
        coda_attn = layers[layout.first_coda_slot].self_attn
        expected_coda = resolved[plan.cycle0_to_coda_anchor]
        assert coda_attn.topk_indices_buffer is expected_coda
        assert coda_attn.impl.topk_indices_buffer is expected_coda

    # Verify upstream DeepseekV32Attention -> parent MLA -> SparseMLACommonImpl
    # still accept and wire the shared `topk_indices_buffer` and `index_group_builder`.
    import inspect

    from vllm.model_executor.layers.attention.sparse_mla_attention import SparseMLACommonImpl
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention

    mla_base = DeepseekV32Attention.__bases__[0]
    for cls in (DeepseekV32Attention, mla_base, SparseMLACommonImpl):
        params = inspect.signature(cls.__init__).parameters
        assert "topk_indices_buffer" in params
        assert "index_group_builder" in params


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
    """Verify GLM graph capture rules on shared _FullGraphMetadata and builder storage."""
    from dataclasses import dataclass

    from vllm_rlt.models.glm_loop.graph import GlmLoopGraphCapture
    from vllm_rlt.worker.cuda_graph import _FullGraphMetadata, _persistent_metadata_storage

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def make_cuda(*shape: int, fill: int = 0) -> torch.Tensor:
        return torch.full(shape, fill, dtype=torch.int32).as_subclass(_FakeCudaTensor)

    @dataclass
    class _NestedDecode:
        block_table: torch.Tensor
        schedule_metadata: torch.Tensor
        requires_padding: bool = False
        decode_is_uniform: bool = True
        write_max_decode_len: int = 1
        extra_opt: torch.Tensor | None = None

    @dataclass
    class _FakeIndexerMeta:
        seq_lens: torch.Tensor
        max_seq_len: int = 8192
        num_decode_tokens: int = 2
        decode: _NestedDecode | None = None
        prefill: object | None = None
        fp8_extra_metadata: object | None = None
        bank_scheduler_metadata: dict[Any, Any] | None = None
        container_tensors: list[torch.Tensor] | None = None

    seq_buf = make_cuda(2, fill=10)
    bt_buf = make_cuda(2, 4, fill=0)
    sched_buf = make_cuda(4, 2, fill=1)

    # Verify _BUILDER_PERSISTENT_ATTRS are collected in _persistent_metadata_storage()
    # during the shared builder walk, and skipped when disabled=True.
    runner = SimpleNamespace(
        input_buffers=SimpleNamespace(query_start_loc=torch.zeros(2), seq_lens=seq_buf),
        block_tables=SimpleNamespace(slot_mappings=torch.zeros(2), input_block_tables=()),
        attn_groups=[
            [
                SimpleNamespace(
                    metadata_builders=[
                        SimpleNamespace(
                            expanded_block_table_buffer=bt_buf,
                            decode_lens_buffer=torch.zeros(2),  # CPU tensor ignored
                        )
                    ]
                )
            ]
        ],
    )
    capture = GlmLoopGraphCapture(disabled=False)
    persistent = _persistent_metadata_storage(runner, capture)
    assert seq_buf.untyped_storage().data_ptr() in persistent
    assert bt_buf.untyped_storage().data_ptr() in persistent

    disabled_capture = GlmLoopGraphCapture(disabled=True)
    disabled_persistent = _persistent_metadata_storage(runner, disabled_capture)
    assert bt_buf.untyped_storage().data_ptr() not in disabled_persistent

    meta1 = _FakeIndexerMeta(
        seq_lens=seq_buf,
        max_seq_len=8192,
        num_decode_tokens=2,
        decode=_NestedDecode(block_table=bt_buf, schedule_metadata=sched_buf.clone()),
    )
    stager = capture.full_metadata({"layer.0": meta1, "layer.1": meta1}, persistent)
    assert isinstance(stager, _FullGraphMetadata)
    assert disabled_capture.full_metadata({"layer.0": meta1}, persistent) is None

    # Replay with varying dynamic max_seq_len and padded-decode uniformity flags
    # (e.g. 6 real reqs padded to FULL 8: decode_lens=[1,..,1,0,0]) succeeds.
    sched_live = make_cuda(4, 2, fill=9)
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
    assert staged["layer.0"] is staged["layer.1"]
    assert staged["layer.0"].seq_lens is seq_buf
    assert staged["layer.0"].decode.block_table is bt_buf
    assert staged["layer.0"].decode.schedule_metadata is not sched_live
    assert torch.equal(staged["layer.0"].decode.schedule_metadata, sched_live)

    # Mismatched persistent nested view must fail closed without mutating staged temporaries.
    bad_bt = make_cuda(2, 4, fill=0)
    poison_sched = make_cuda(4, 2, fill=77)
    meta_bad = _FakeIndexerMeta(
        seq_lens=seq_buf,
        decode=_NestedDecode(block_table=bad_bt, schedule_metadata=poison_sched),
    )
    assert stager.stage({"layer.0": meta_bad, "layer.1": meta_bad}) is None
    assert torch.equal(staged["layer.0"].decode.schedule_metadata, sched_live)

    # Previously-absent optional nested tensor becoming present must fail closed.
    meta_opt_present = _FakeIndexerMeta(
        seq_lens=seq_buf,
        decode=_NestedDecode(
            block_table=bt_buf, schedule_metadata=poison_sched, extra_opt=make_cuda(2)
        ),
    )
    assert stager.stage({"layer.0": meta_opt_present, "layer.1": meta_opt_present}) is None
    assert torch.equal(staged["layer.0"].decode.schedule_metadata, sched_live)

    # Mismatched structural scalar (top-level or nested) must fail closed without copying.
    meta_bad_scalar = _FakeIndexerMeta(
        seq_lens=seq_buf,
        max_seq_len=17,
        num_decode_tokens=3,
        decode=_NestedDecode(block_table=bt_buf, schedule_metadata=poison_sched),
    )
    assert stager.stage({"layer.0": meta_bad_scalar, "layer.1": meta_bad_scalar}) is None
    meta_bad_nested = _FakeIndexerMeta(
        seq_lens=seq_buf,
        max_seq_len=17,
        num_decode_tokens=2,
        decode=_NestedDecode(
            block_table=bt_buf, schedule_metadata=poison_sched, write_max_decode_len=2
        ),
    )
    assert stager.stage({"layer.0": meta_bad_nested, "layer.1": meta_bad_nested}) is None
    assert torch.equal(staged["layer.0"].decode.schedule_metadata, sched_live)

    # Unsupported prefill / fp8_extra_metadata / bank_scheduler_metadata / container CUDA tensor.
    assert (
        capture.full_metadata(
            {"layer.0": _FakeIndexerMeta(seq_lens=seq_buf, prefill=object())}, persistent
        )
        is None
    )
    assert (
        capture.full_metadata(
            {"layer.0": _FakeIndexerMeta(seq_lens=seq_buf, fp8_extra_metadata=object())},
            persistent,
        )
        is None
    )
    assert (
        capture.full_metadata(
            {"layer.0": _FakeIndexerMeta(seq_lens=seq_buf, bank_scheduler_metadata={(128, 2): 1})},
            persistent,
        )
        is None
    )
    assert (
        capture.full_metadata(
            {"layer.0": _FakeIndexerMeta(seq_lens=seq_buf, container_tensors=[make_cuda(2)])},
            persistent,
        )
        is None
    )
    # Non-dataclass root, non-tensor opaque block_tables, and tensor-valued structural
    # scalars must all fail closed cleanly at capture time.
    assert capture.full_metadata({"layer.0": SimpleNamespace(seq_lens=seq_buf)}, persistent) is None
    assert (
        capture.full_metadata(
            {
                "layer.0": _FakeIndexerMeta(
                    seq_lens=seq_buf, decode=SimpleNamespace(block_tables=[])
                )
            },
            persistent,
        )
        is None
    )
    assert (
        capture.full_metadata(
            {"layer.0": _FakeIndexerMeta(seq_lens=seq_buf, num_decode_tokens=make_cuda(2))},  # type: ignore[arg-type]
            persistent,
        )
        is None
    )
    assert (
        capture.full_metadata(
            {
                "layer.0": _FakeIndexerMeta(
                    seq_lens=seq_buf,
                    decode=_NestedDecode(
                        block_table=bt_buf,
                        schedule_metadata=sched_buf.clone(),
                        write_max_decode_len=make_cuda(2),  # type: ignore[arg-type]
                    ),
                )
            },
            persistent,
        )
        is None
    )

    # Structural scalars (write_max_decode_len) distinguish TP/capture signatures while
    # dynamic padding flags (max_seq_len, requires_padding, decode_is_uniform) stay invariant.
    assert stager.schema.signature({"layer.0": meta1, "layer.1": meta1}) == stager.schema.signature(
        {"layer.0": meta2, "layer.1": meta2}
    )
    assert stager.schema.signature({"layer.0": meta1, "layer.1": meta1}) != stager.schema.signature(
        {"layer.0": meta_bad_nested, "layer.1": meta_bad_nested}
    )

    # Previously-absent container field becoming [CUDA_tensor] or [UnseenDataclass] at replay
    # must fail BOTH schema signature lookup and staging without mutating staged temporaries
    # or invoking dataclass field discovery.
    @dataclass
    class _UnseenPayload:
        data: int = 1

    meta_live_container = _FakeIndexerMeta(
        seq_lens=seq_buf,
        decode=_NestedDecode(block_table=bt_buf, schedule_metadata=poison_sched),
        container_tensors=[make_cuda(2)],
    )
    meta_live_dc_container = _FakeIndexerMeta(
        seq_lens=seq_buf,
        decode=_NestedDecode(block_table=bt_buf, schedule_metadata=poison_sched),
        container_tensors=[_UnseenPayload()],  # type: ignore[list-item]
    )
    for bad_container in (meta_live_container, meta_live_dc_container):
        assert stager.schema.signature({"layer.0": bad_container, "layer.1": bad_container}) is None
        assert stager.stage({"layer.0": bad_container, "layer.1": bad_container}) is None
    assert torch.equal(staged["layer.0"].decode.schedule_metadata, sched_live)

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


def test_glm_loop_run_stage_op_transient_cleanup_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_run_stage_op` consolidates transient-state resets across eager,
    warmup+capture, FULL replay, PIECEWISE replay, and exception paths."""
    pytest.importorskip("vllm.models.glm_loop")
    from vllm.config.compilation import CUDAGraphMode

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
    seen_window_tensors: list[tuple[torch.Tensor, int]] = []
    alloc_counter = 0
    reset_count = 0

    class _FakeLaterCycleLayer:
        mlp_output_reduced = True

        def __call__(self, positions, hidden_states, residual, attn_in=None):
            def _make_window():
                nonlocal alloc_counter
                alloc_counter += 1
                return torch.full((positions.shape[0], 4), alloc_counter, dtype=torch.int32)

            win = step_cache.get("window", _make_window)
            seen_window_tensors.append((win, int(win[0, 0].item())))
            return hidden_states, torch.zeros_like(hidden_states)

    fake = SimpleNamespace()
    fake._step_cache = step_cache
    fake.loop_layout = _make_layout(prelude_layers=1, loop_layers=2, cycles=2, coda_layers=1)
    fake.layers = [
        None,  # slot 0 (prelude)
        None,
        None,  # slots 1..2 (core 0)
        _FakeLaterCycleLayer(),
        _FakeLaterCycleLayer(),  # slots 3..4 (core 1)
        None,  # slot 5 (coda)
    ]
    fake._reset_step_cache = lambda: LoopGlmModel._reset_step_cache(fake)  # type: ignore[arg-type]

    def _counting_reset() -> None:
        nonlocal reset_count
        reset_count += 1
        LoopGlmModel._reset_stage_transient_state(fake)  # type: ignore[arg-type]

    fake._reset_stage_transient_state = _counting_reset
    monkeypatch.setattr(glm_model_mod, "reset_glm_loop_normed_state", lambda: None)

    stack = torch.ones((1, 2, 4), dtype=torch.float32)
    positions = torch.tensor([16, 17], dtype=torch.long)
    beta = torch.full((2, 1), 0.5, dtype=torch.float32)
    span = LoopSpan("req-0", 0, 2, 1, prefill=False)

    # 1. Eager execution runs exactly 2 resets (pre + post), not 4.
    eager_step = LoopExecution(LoopOp.CORE, (span,), {}, {}, None)
    eager_step.ordered_spans = (span,)
    _, used = LoopGlmModel._run_stage_op(
        fake,  # type: ignore[arg-type]
        eager_step,
        ("core", 1, False),
        lambda s, p, b: LoopGlmModel._exec_core(fake, 1, False, s, p, b),  # type: ignore[arg-type]
        stack,
        positions,
        beta,
        stack_input_blocks=1,
        stack_output_blocks=1,
    )
    assert not used
    assert reset_count == 2
    assert step_cache._context is None and step_cache._values == {}

    # 2. Warmup + capture under one shared ForwardContext isolates warmup vs capture.
    seen_window_tensors.clear()
    alloc_counter = 0
    reset_count = 0

    class _FakeGraphManager:
        def __init__(self, mode: CUDAGraphMode, *, warming_up: bool, replay_populates: bool):
            self._mode = mode
            self.warming_up = warming_up
            self.sizes = frozenset({2})
            self._replay_populates = replay_populates

        def mode_for(self, _step: LoopExecution, _tokens: int) -> CUDAGraphMode:
            return self._mode

        def run(self, _variant, _step, fn, *inputs, **_kwargs):
            if self.warming_up:
                fn(*inputs)  # Warmup pass under shared_ctx
                return fn(*inputs), True  # Capture pass under SAME shared_ctx
            if self._replay_populates:
                # PIECEWISE replay runs eager attention breaks without re-entering `fn`.
                step_cache.get("window", lambda: torch.zeros((2, 4), dtype=torch.int32))
            return inputs[0][0], True

    cap_mgr = _FakeGraphManager(CUDAGraphMode.FULL, warming_up=True, replay_populates=False)
    cap_step = LoopExecution(LoopOp.CORE, (span,), {}, {}, cap_mgr)
    cap_step.ordered_spans = (span,)
    _, used = LoopGlmModel._run_stage_op(
        fake,  # type: ignore[arg-type]
        cap_step,
        ("core", 1, False),
        lambda s, p, b: LoopGlmModel._exec_core(fake, 1, False, s, p, b),  # type: ignore[arg-type]
        stack,
        positions,
        beta,
        stack_input_blocks=1,
        stack_output_blocks=1,
    )
    assert used
    assert reset_count == 4  # 2 for warmup + 2 for capture
    assert step_cache._context is None and step_cache._values == {}
    assert len(seen_window_tensors) == 4
    assert seen_window_tensors[0][0] is seen_window_tensors[1][0]
    assert seen_window_tensors[2][0] is seen_window_tensors[3][0]
    assert seen_window_tensors[0][1] == 1 and seen_window_tensors[2][1] == 2
    assert seen_window_tensors[0][0] is not seen_window_tensors[2][0]

    # 3. FULL replay performs 0 Python resets.
    reset_count = 0
    full_mgr = _FakeGraphManager(CUDAGraphMode.FULL, warming_up=False, replay_populates=False)
    full_step = LoopExecution(LoopOp.CORE, (span,), {}, {}, full_mgr)
    full_step.ordered_spans = (span,)
    _, used = LoopGlmModel._run_stage_op(
        fake,  # type: ignore[arg-type]
        full_step,
        ("core", 1, False),
        lambda s, p, b: s[0],
        stack,
        positions,
        beta,
        stack_input_blocks=1,
        stack_output_blocks=1,
    )
    assert used
    assert reset_count == 0

    # 4. PIECEWISE replay resets before & after so eager attention cache is cleared.
    reset_count = 0
    pw_mgr = _FakeGraphManager(CUDAGraphMode.PIECEWISE, warming_up=False, replay_populates=True)
    pw_step = LoopExecution(LoopOp.CORE, (span,), {}, {}, pw_mgr)
    pw_step.ordered_spans = (span,)
    _, used = LoopGlmModel._run_stage_op(
        fake,  # type: ignore[arg-type]
        pw_step,
        ("core", 1, False),
        lambda s, p, b: s[0],
        stack,
        positions,
        beta,
        stack_input_blocks=1,
        stack_output_blocks=1,
    )
    assert used
    assert reset_count == 2
    assert step_cache._context is None and step_cache._values == {}

    # 5. Exceptions clean up transient state on both eager and PIECEWISE replay paths.
    def _failing_eager(s, p, b):
        del s, p, b
        step_cache.get("window", lambda: torch.zeros((2, 4), dtype=torch.int32))
        raise RuntimeError("boom eager")

    with pytest.raises(RuntimeError, match="boom eager"):
        LoopGlmModel._run_stage_op(
            fake,  # type: ignore[arg-type]
            eager_step,
            ("core", 1, False),
            _failing_eager,
            stack,
            positions,
            beta,
            stack_input_blocks=1,
            stack_output_blocks=1,
        )
    assert step_cache._context is None and step_cache._values == {}

    class _FailingPiecewiseManager(_FakeGraphManager):
        def run(self, _variant, _step, _fn, *_inputs, **_kwargs):
            step_cache.get("window", lambda: torch.zeros((2, 4), dtype=torch.int32))
            raise RuntimeError("boom piecewise")

    pw_fail_step = LoopExecution(
        LoopOp.CORE,
        (span,),
        {},
        {},
        _FailingPiecewiseManager(CUDAGraphMode.PIECEWISE, warming_up=False, replay_populates=True),
    )
    pw_fail_step.ordered_spans = (span,)
    with pytest.raises(RuntimeError, match="boom piecewise"):
        LoopGlmModel._run_stage_op(
            fake,  # type: ignore[arg-type]
            pw_fail_step,
            ("core", 1, False),
            lambda s, p, b: s[0],
            stack,
            positions,
            beta,
            stack_input_blocks=1,
            stack_output_blocks=1,
        )
    assert step_cache._context is None and step_cache._values == {}


def test_glm_loop_forward_prelude_single_exec_both_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_forward_prelude` calls `_run_stage_op` once with `_exec_prelude` for both
    `input_ids` and `inputs_embeds`, preserving both graph variant keys."""
    pytest.importorskip("vllm.models.glm_loop")
    from vllm.models.glm_loop.nvidia.model import GlmLoopModel

    import vllm_rlt.models.glm_loop.model as glm_model_mod
    from vllm_rlt.models.glm_loop.model import LoopGlmModel

    layout = _make_layout(prelude_layers=1, loop_layers=1, cycles=2, coda_layers=1)
    anchor_buf = torch.zeros((4, 4), dtype=torch.int32)

    class _SimpleLayer(nn.Module):
        mlp_output_reduced = True

        def forward(self, positions, hidden_states, residual, attn_in=None):
            del positions
            x = attn_in if attn_in is not None else hidden_states
            return x * 0.5, hidden_states if residual is None else residual

    def _fake_parent_init(self: Any, *, vllm_config: Any, prefix: str = "") -> None:
        del vllm_config, prefix
        nn.Module.__init__(self)
        self.config = SimpleNamespace(hidden_size=4, rms_norm_eps=1e-5, index_topk_pattern="FFSF")
        self.loop_layout = layout
        self.replicated_embed = False
        self.embed_tokens = nn.Embedding(16, 4)
        self.embed_input_ids = self.embed_tokens
        self.loop_damp_gates = nn.ModuleList([nn.Linear(4, 1), nn.Linear(4, 1)])
        self.layers = nn.ModuleList([_SimpleLayer() for _ in range(4)])
        self.layers[1].self_attn = SimpleNamespace(topk_indices_buffer=anchor_buf)  # type: ignore[assignment]
        self.decode_boundaries = None

    monkeypatch.setattr(GlmLoopModel, "__init__", _fake_parent_init)
    monkeypatch.setattr(glm_model_mod, "get_pp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(glm_model_mod, "reset_glm_loop_normed_state", lambda: None)

    model = LoopGlmModel(vllm_config=SimpleNamespace())  # type: ignore[arg-type]
    model.validate_rlt_runtime()

    recorded: list[tuple[tuple[Any, ...], Any, tuple[Any, ...]]] = []
    orig_run = model._run_stage_op

    def _spy_run(step, variant, fn, stack, positions, *extra_inputs, **kwargs):
        recorded.append((variant, fn, extra_inputs))
        return orig_run(step, variant, fn, stack, positions, *extra_inputs, **kwargs)

    monkeypatch.setattr(model, "_run_stage_op", _spy_run)

    span = LoopSpan("req-p", 0, 2, 0, prefill=True)
    positions = torch.tensor([0, 1], dtype=torch.long)

    store_ids: LoopStateStore = {}
    step_ids = LoopExecution(LoopOp.PRELUDE, (span,), store_ids, {}, None)
    step_ids.ordered_spans = (span,)
    ids = torch.tensor([1, 2], dtype=torch.long)
    out_ids = model._forward_prelude(step_ids, ids, positions, None, None)

    store_emb: LoopStateStore = {}
    step_emb = LoopExecution(LoopOp.PRELUDE, (span,), store_emb, {}, None)
    step_emb.ordered_spans = (span,)
    embeds = model.embed_tokens(ids)
    out_emb = model._forward_prelude(step_emb, None, positions, embeds, None)

    assert len(recorded) == 2
    assert recorded[0][0] == ("prelude_ids",)
    assert recorded[0][1] == model._exec_prelude
    assert recorded[0][2] == (ids, None)
    assert recorded[1][0] == ("prelude_embeds",)
    assert recorded[1][1] == model._exec_prelude
    assert recorded[1][2] == (None, embeds)
    torch.testing.assert_close(out_ids, out_emb)


def test_glm_loop_forward_skips_revalidation_after_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once `validate_rlt_runtime()` binds buffers at startup, `forward()` skips
    per-stage validation; direct calls without startup lazily validate once."""
    pytest.importorskip("vllm.models.glm_loop")
    from vllm.models.glm_loop.nvidia.model import GlmLoopModel

    import vllm_rlt.models.glm_loop.model as glm_model_mod
    from vllm_rlt.models.glm_loop.model import LoopGlmModel
    from vllm_rlt.worker.loop_execution import loop_execution

    layout = _make_layout(prelude_layers=1, loop_layers=1, cycles=2, coda_layers=1)
    anchor_buf = torch.zeros((4, 4), dtype=torch.int32)

    def _fake_parent_init(self: Any, *, vllm_config: Any, prefix: str = "") -> None:
        del vllm_config, prefix
        nn.Module.__init__(self)
        self.config = SimpleNamespace(hidden_size=4, rms_norm_eps=1e-5, index_topk_pattern="FFSF")
        self.loop_layout = layout
        self.layers = [
            SimpleNamespace(self_attn=SimpleNamespace(topk_indices_buffer=None)),
            SimpleNamespace(self_attn=SimpleNamespace(topk_indices_buffer=anchor_buf)),
            SimpleNamespace(self_attn=SimpleNamespace(topk_indices_buffer=anchor_buf)),
            SimpleNamespace(self_attn=SimpleNamespace(topk_indices_buffer=None)),
        ]
        self.decode_boundaries = None
        self.aux_hidden_state_layers = ()
        self._next_norms_bound = True

    monkeypatch.setattr(GlmLoopModel, "__init__", _fake_parent_init)
    monkeypatch.setattr(glm_model_mod, "get_pp_group", lambda: SimpleNamespace(world_size=1))

    model = LoopGlmModel(vllm_config=SimpleNamespace())  # type: ignore[arg-type]
    validate_calls = 0
    orig_validate = model.validate_rlt_runtime

    def _counting_validate() -> None:
        nonlocal validate_calls
        validate_calls += 1
        orig_validate()

    monkeypatch.setattr(model, "validate_rlt_runtime", _counting_validate)
    monkeypatch.setattr(model, "_forward_prelude", lambda *args: torch.zeros((2, 4)))

    step = LoopExecution(LoopOp.PRELUDE, (), {}, {}, None)
    tok = loop_execution.set(step)
    try:
        # First direct forward lazily validates once.
        model.forward(torch.tensor([1, 2]), torch.tensor([0, 1]))
        assert validate_calls == 1
        # Subsequent stage forwards reuse bound buffers without re-validating.
        model.forward(torch.tensor([1, 2]), torch.tensor([0, 1]))
        model.forward(torch.tensor([1, 2]), torch.tensor([0, 1]))
        assert validate_calls == 1
    finally:
        loop_execution.reset(tok)


def test_glm_loop_non_rlt_native_path_allows_specialized_decode_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-RLT `vllm serve` with `vllm-rlt` installed must not fail on SM100 specialized_decode."""
    pytest.importorskip("vllm.models.glm_loop")
    from vllm.models.glm_loop.common.layout import resolve_glm_loop_layout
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
        self.loop_layout = resolve_glm_loop_layout(self.config)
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
    from vllm.models.glm_loop.common.layout import resolve_glm_loop_layout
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
            loop_cycles=2,
            loop_coda_layers=0,
            loop_swa_window=128,
            index_topk=2048,
            index_topk_pattern=None,
        )
        self.loop_layout = resolve_glm_loop_layout(self.config)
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

    # 1. Construction succeeds for non-GLM-5.4 geometry (empty Prelude/Coda).
    model = LoopGlmModel(vllm_config=SimpleNamespace())  # type: ignore[arg-type]
    assert model._topk_plan is None and model._anchor_topk_buffers is None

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


def test_glm_loop_supports_graph_padding_is_model_specific() -> None:
    """`LoopGlmModelState.supports_graph_padding` checks only model-specific constraints
    while `parallel_graph` handles TP/EP/DP/PP topology automatically."""
    pytest.importorskip("vllm.models.glm_loop")
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseBackend
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend

    from tests.plugin.test_cuda_graph_execution import _tp_runner
    from vllm_rlt.models.glm_loop.model_state import LoopGlmModelState
    from vllm_rlt.worker.parallel_graph import _supports_tp_graphs

    assert not hasattr(LoopGlmModelState, "supports_tp_ep_graph_padding")

    model_state = object.__new__(LoopGlmModelState)
    model_state.supports_mm_inputs = False

    runner = _tp_runner(tp=4)
    runner.parallel_config.enable_expert_parallel = True
    runner.model_state = model_state
    runner.attn_groups = [
        [SimpleNamespace(backend=FlashMLASparseBackend)],
        [SimpleNamespace(backend=DeepseekV32IndexerBackend)],
    ]
    assert model_state.supports_graph_padding(runner)
    assert _supports_tp_graphs(runner)

    # Topology restrictions stay in parallel_graph.py, not LoopGlmModelState.
    runner.parallel_config.data_parallel_size = 2
    assert model_state.supports_graph_padding(runner)
    assert not _supports_tp_graphs(runner)
    runner.parallel_config.data_parallel_size = 1

    # Model-specific constraints (multimodal or unsupported backend) reject directly.
    model_state.supports_mm_inputs = True
    assert not model_state.supports_graph_padding(runner)
    assert not _supports_tp_graphs(runner)
    model_state.supports_mm_inputs = False

    runner.attn_groups = [[SimpleNamespace(backend=object)]]
    assert not model_state.supports_graph_padding(runner)
    assert not _supports_tp_graphs(runner)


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
    fake.loop_layout = _make_layout(prelude_layers=1, loop_layers=1, cycles=2, coda_layers=1)
    fake.config = SimpleNamespace(hidden_size=8, index_topk_pattern="FFSF")
    fake._topk_plan = resolve_boundary_topk_anchors(
        fake.loop_layout, fake.config.index_topk_pattern
    )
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
    fake._exec_prelude = lambda *a: None
    fake._exec_core = lambda *a: None
    fake._exec_coda = lambda *a: None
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
        (("prelude_ids",), (1, 3, 8), 2),
        (("core", 1, False), (1, 3, 8), 1),
        (("coda",), (1, 3, 8), 0),
    ]


def test_glm_loop_full_graph_metadata_interleaved_batch_restaging() -> None:
    """Interleaving batch Y between batch X's stages re-stages X's metadata cleanly."""
    from dataclasses import dataclass

    from vllm_rlt.models.glm_loop.graph import GlmLoopGraphCapture

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def make_cuda(vals: list[int]) -> torch.Tensor:
        return torch.tensor(vals, dtype=torch.int32).as_subclass(_FakeCudaTensor)

    @dataclass
    class _Meta:
        seq_lens: torch.Tensor
        sched: torch.Tensor
        num_decode_tokens: int = 2

    seq_buf = make_cuda([0, 0])
    persistent = {seq_buf.untyped_storage().data_ptr()}
    capture = GlmLoopGraphCapture(disabled=False)

    meta_cap = _Meta(seq_lens=seq_buf, sched=make_cuda([1, 2]))
    stager = capture.full_metadata({"l0": meta_cap}, persistent)
    assert stager is not None

    meta_x = _Meta(seq_lens=seq_buf, sched=make_cuda([10, 20]))
    meta_y = _Meta(seq_lens=seq_buf, sched=make_cuda([30, 40]))

    staged_x1 = stager.stage({"l0": meta_x})
    assert staged_x1 is not None
    assert torch.equal(staged_x1["l0"].sched, meta_x.sched)

    staged_y = stager.stage({"l0": meta_y})
    assert staged_y is not None
    assert torch.equal(staged_y["l0"].sched, meta_y.sched)

    # Returning to batch X must detect source switch (meta_y -> meta_x) and copy X back.
    staged_x2 = stager.stage({"l0": meta_x})
    assert staged_x2 is not None
    assert torch.equal(staged_x2["l0"].sched, meta_x.sched)


def test_glm_loop_full_graph_metadata_fp8_mixed_and_separate_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`GlmLoopGraphCapture` stages FP8 mixed-batch & separate P/D safely and fails closed."""
    from dataclasses import dataclass, field

    import vllm_rlt.models.glm_loop.graph as graph_mod
    from vllm_rlt.models.glm_loop.graph import GlmLoopGraphCapture
    from vllm_rlt.worker.cuda_graph import _FullGraphMetadata, _metadata_layout

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def make_cuda(*shape: int, fill: int = 0) -> torch.Tensor:
        return torch.full(shape, fill, dtype=torch.int32).as_subclass(_FakeCudaTensor)

    class _FakeSchedMeta:
        def __init__(self) -> None:
            self.initialized_tag: str | None = None

    @dataclass
    class _FakeDataclassSchedMeta:
        tile_scheduler_metadata: torch.Tensor | None = None
        have_initialized: bool = False

    # Production `_new_isolated_sched_meta` must fail closed on unknown arbitrary types.
    assert graph_mod._new_isolated_sched_meta(_FakeSchedMeta()) is None
    assert graph_mod._new_isolated_sched_meta(_FakeDataclassSchedMeta()) is None
    assert graph_mod._new_isolated_sched_meta(0) is None

    def _fake_sched_factory(val: Any) -> Any | None:
        if type(val) in (_FakeSchedMeta, _FakeDataclassSchedMeta):
            return type(val)()
        return None

    monkeypatch.setattr(graph_mod, "_new_isolated_sched_meta", _fake_sched_factory)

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
        bank_scheduler_metadata: dict[tuple[int, int], _FakeSchedMeta] | None = field(
            default_factory=dict
        )

    @dataclass
    class _FakeTensorSchedMeta:
        scheduler_metadata: torch.Tensor
        num_decode_tokens: int = 4

    capture = GlmLoopGraphCapture(disabled=False)
    dummy_bt = make_cuda(4, 1, fill=0)
    cache_lens = make_cuda(4, fill=8192)
    seq_lens = make_cuda(4, fill=16)
    sched_tensor = make_cuda(4, 2, fill=3)
    persistent = {
        dummy_bt.untyped_storage().data_ptr(),
        cache_lens.untyped_storage().data_ptr(),
        seq_lens.untyped_storage().data_ptr(),
        sched_tensor.untyped_storage().data_ptr(),
    }

    # 0. Synthetic tensor-valued `scheduler_metadata` (distinct from indexer's
    #    `schedule_metadata` tensor) stays a borrowed tensor instead of invoking the
    #    lazy `FlashMLASchedMeta` isolator.
    tensor_stager = capture.full_metadata(
        {"indexer.0": _FakeTensorSchedMeta(scheduler_metadata=sched_tensor)}, persistent
    )
    assert isinstance(tensor_stager, _FullGraphMetadata)
    assert tensor_stager.metadata["indexer.0"].scheduler_metadata is sched_tensor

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
    stager = capture.full_metadata({"layer.0": live_meta_cap}, persistent)
    assert isinstance(stager, _FullGraphMetadata)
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
    sep_stager = capture.full_metadata({"layer.0": sep_cap}, persistent)
    assert isinstance(sep_stager, _FullGraphMetadata)
    assert _metadata_layout({"layer.0": live_meta_cap}) != _metadata_layout({"layer.0": sep_cap})
    assert sep_stager.schema.signature({"layer.0": sep_cap}) != stager.schema.signature(
        {"layer.0": live_meta_cap}
    )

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
    assert capture.full_metadata({"layer.0": sep_prefill}, persistent) is None

    # 3. Dataclass `scheduler_metadata` (matching FlashMLASchedMeta dataclass struct)
    #    must be isolated rather than descended into or aliased, and builtin types fail closed.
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
    dc_stager = capture.full_metadata({"layer.0": dc_meta_cap}, persistent)
    assert isinstance(dc_stager, _FullGraphMetadata)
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
    assert capture.full_metadata({"layer.0": bad_builtin_sched}, persistent) is None

    # 4. `metadata is self.source` identity cache hit, X -> Y(fail) -> X(recover),
    #    and independent `None -> non-None` fail-closed guards on optional attributes.
    none_cap = _FakeFlashMLAMeta(
        num_actual_tokens=4,
        num_decodes=4,
        num_decode_tokens=4,
        fp8_use_mixed_batch=True,
        fp8_extra_metadata=None,
        bank_scheduler_metadata=None,
    )
    cap_dict = {"layer.0": none_cap}
    none_stager = capture.full_metadata(cap_dict, persistent)
    assert isinstance(none_stager, _FullGraphMetadata)
    assert none_stager.stage(cap_dict) is none_stager.metadata
    # Transitioning `fp8_extra_metadata` from None -> non-None (holding
    # `bank_scheduler_metadata=None` constant) fails closed and caches None.
    bad_dict = {
        "layer.0": _FakeFlashMLAMeta(
            num_actual_tokens=4,
            num_decodes=4,
            num_decode_tokens=4,
            fp8_use_mixed_batch=True,
            fp8_extra_metadata=live_meta_cap.fp8_extra_metadata,
            bank_scheduler_metadata=None,
        )
    }
    assert none_stager.stage(bad_dict) is None
    assert none_stager.stage(bad_dict) is None
    # Transitioning `bank_scheduler_metadata` from None -> {} or {} -> None fails closed
    # in both schema lookup (`layout()`) and staging (`_validate_and_collect_copies()`).
    bad_bank_dict = {
        "layer.0": _FakeFlashMLAMeta(
            num_actual_tokens=4,
            num_decodes=4,
            num_decode_tokens=4,
            fp8_use_mixed_batch=True,
            fp8_extra_metadata=None,
            bank_scheduler_metadata={},
        )
    }
    assert none_stager.schema.signature(bad_bank_dict) is None
    assert none_stager.stage(bad_bank_dict) is None
    none_bank_rep = {
        "layer.0": _FakeFlashMLAMeta(
            num_actual_tokens=4,
            num_decodes=4,
            num_decode_tokens=4,
            fp8_use_mixed_batch=True,
            fp8_extra_metadata=live_meta_rep.fp8_extra_metadata,
            bank_scheduler_metadata=None,
        )
    }
    assert stager.schema.signature(none_bank_rep) is None
    assert stager.stage(none_bank_rep) is None
    # Passing a fresh valid dict recovers cleanly (`X -> Y(fail) -> X(recover)`).
    assert none_stager.stage(cap_dict) is none_stager.metadata

    # 5. Tensor-valued dict fields and opaque nested `decode` / `kernel_metadata`
    #    must fail closed rather than bypassing schema discovery or dict isolation.
    bad_bank_tensor = _FakeFlashMLAMeta(
        num_actual_tokens=4,
        num_decodes=4,
        num_decode_tokens=4,
        bank_scheduler_metadata=torch.zeros(1),  # type: ignore[arg-type]
    )
    assert capture.full_metadata({"layer.0": bad_bank_tensor}, persistent) is None

    bad_chunk_tensor = _FakeFlashMLAMeta(
        num_actual_tokens=4,
        num_decodes=4,
        num_decode_tokens=4,
        fp8_extra_metadata=_FakeFP8KernelMeta(
            scheduler_metadata=_FakeSchedMeta(),
            dummy_block_table=dummy_bt[:1],
            cache_lens=cache_lens[:1],
            chunk_scheduler_metadata=torch.zeros(1),  # type: ignore[arg-type]
        ),
    )
    assert capture.full_metadata({"layer.0": bad_chunk_tensor}, persistent) is None

    bad_opaque_decode = _FakeFlashMLAMeta(
        num_actual_tokens=4,
        num_decodes=4,
        num_decode_tokens=4,
        fp8_use_mixed_batch=False,
        fp8_extra_metadata=_FakeFP8Separate(
            decode=SimpleNamespace(seq_lens=seq_lens),  # type: ignore[arg-type]
            prefill=None,
        ),
    )
    assert capture.full_metadata({"layer.0": bad_opaque_decode}, persistent) is None

    bad_opaque_kernel = _FakeFlashMLAMeta(
        num_actual_tokens=4,
        num_decodes=4,
        num_decode_tokens=4,
        fp8_use_mixed_batch=False,
        fp8_extra_metadata=_FakeFP8Separate(
            decode=_FakeFP8SeparateDecode(
                seq_lens=seq_lens,
                kernel_metadata=SimpleNamespace(scheduler_metadata=_FakeSchedMeta()),  # type: ignore[arg-type]
            ),
            prefill=None,
        ),
    )
    assert capture.full_metadata({"layer.0": bad_opaque_kernel}, persistent) is None


@torch.inference_mode()
def test_glm54_multimodal_config_gate_and_mrope_parity() -> None:
    """Verify GLM-5.4 multimodal layout gate and non-contiguous 3D MRoPE stage parity."""
    pytest.importorskip("vllm.models.glm_loop")

    # 1. Layout gate: only GlmLoopForConditionalGeneration with supports_multimodal_inputs=True.
    mm_layout = LoopLayout.from_model_config(
        _glm54_model_config(
            architecture="GlmLoopForConditionalGeneration",
            supports_multimodal_inputs=True,
        )
    )
    assert mm_layout.supports_multimodal is True
    assert mm_layout.supports_dp_stage_lockstep is False

    causal_layout = LoopLayout.from_model_config(
        _glm54_model_config(
            architecture="GlmLoopForCausalLM",
            supports_multimodal_inputs=True,
        )
    )
    assert causal_layout.supports_multimodal is False
    assert causal_layout.supports_dp_stage_lockstep is True

    text_only_layout = LoopLayout.from_model_config(
        _glm54_model_config(
            architecture="GlmLoopForConditionalGeneration",
            supports_multimodal_inputs=False,
        )
    )
    assert text_only_layout.supports_multimodal is False
    assert text_only_layout.supports_dp_stage_lockstep is True

    # 2. Non-contiguous (3, T) MRoPE parity + NaN-poisoned non-PRELUDE embeds.
    torch.manual_seed(7)
    model = _MockGlmBackbone(hidden_size=16, cycles=2, mlp_reduced=True)
    embeds_a, embeds_b = torch.randn(3, 16), torch.randn(2, 16)
    pos_a_3d = torch.tensor([[0, 1, 1], [0, 1, 2], [0, 2, 1]], dtype=torch.long)
    pos_b_3d = torch.tensor([[10, 11], [10, 11], [10, 11]], dtype=torch.long)
    ref_a = model.forward_native(None, pos_a_3d, inputs_embeds=embeds_a)
    ref_b = model.forward_native(None, pos_b_3d, inputs_embeds=embeds_b)

    def _nc3d(p: torch.Tensor) -> torch.Tensor:
        buf = torch.full((3, p.shape[1] + 4), -999, dtype=torch.long)
        buf[:, : p.shape[1]] = p
        return buf[:, : p.shape[1]]

    store: LoopStateStore = {}
    sa, sb = LoopSpan("req-mm", 0, 3, 0, prefill=True), LoopSpan("req-txt", 10, 2, 0, prefill=False)
    step_pre = LoopExecution(LoopOp.PRELUDE, (sa, sb), store, {})
    step_pre.ordered_spans = (sa, sb)
    model.run_stage(
        step_pre,
        None,
        _nc3d(torch.cat([pos_a_3d, pos_b_3d], dim=1)),
        inputs_embeds=torch.cat([embeds_a, embeds_b], dim=0),
    )
    poison = torch.full((8, 16), float("nan"))
    for depth in range(2):
        sa_c = LoopSpan("req-mm", 0, 3, depth, prefill=True, last_core=(depth == 1))
        sb_c = LoopSpan("req-txt", 10, 2, depth, prefill=False, last_core=(depth == 1))
        order = (sb_c, sa_c) if depth == 1 else (sa_c, sb_c)
        live = torch.cat([pos_b_3d, pos_a_3d] if depth == 1 else [pos_a_3d, pos_b_3d], dim=1)
        padded = _nc3d(torch.cat([live, torch.zeros((3, 3), dtype=torch.long)], dim=1))
        step_core = LoopExecution(LoopOp.CORE, order, store, {})
        step_core.ordered_spans = order
        model.run_stage(step_core, None, padded, inputs_embeds=poison)
    sa_d = LoopSpan("req-mm", 0, 3, 0, prefill=True, sample=True)
    sb_d = LoopSpan("req-txt", 10, 2, 0, prefill=False, sample=True)
    step_coda = LoopExecution(LoopOp.CODA, (sb_d, sa_d), store, {})
    step_coda.ordered_spans = (sb_d, sa_d)
    out_ba = model.run_stage(
        step_coda, None, _nc3d(torch.cat([pos_b_3d, pos_a_3d], dim=1)), inputs_embeds=poison[:5]
    )
    assert store == {}
    torch.testing.assert_close(out_ba[:2], ref_b, atol=1e-6, rtol=0)
    torch.testing.assert_close(out_ba[2:5], ref_a, atol=1e-6, rtol=0)


def test_glm54_multimodal_scheduler_and_model_state_guards(
    monkeypatch: pytest.MonkeyPatch, scheduler_factory: Any
) -> None:
    """Verify GLM-5.4 LoopLayout, LoopEncoder chunked prefill, and LoopGlmModelState guards."""
    pytest.importorskip("vllm.models.glm_loop")
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from tests.plugin._scheduler_helpers import complete, request
    from vllm_rlt.core.encoder import LoopEncoder
    from vllm_rlt.models.glm_loop.model_state import LoopGlmModelState
    from vllm_rlt.worker.loop_execution import loop_execution

    mm_cfg = _glm54_model_config(supports_multimodal_inputs=True)
    mm_layout = LoopLayout.from_model_config(mm_cfg)
    assert mm_layout.supports_multimodal is True
    assert mm_layout.supports_dp_stage_lockstep is False

    # Scheduler + LoopEncoder chunked image prefill, uses_mrope, and shutdown cleanup.
    text_cfg = mm_cfg.hf_text_config
    sched = scheduler_factory(
        architecture="GlmLoopForConditionalGeneration",
        text_config=text_cfg,
        sliding_window=128,
        block_size=4,
        num_kv_blocks=64,
        max_num_batched_tokens=6,
        max_num_seqs=4,
        max_model_len=64,
    )
    sched.model_uses_mrope = True
    sched._encoder = LoopEncoder(cache_size=16, compute_budget=16)
    req = request("mm-req", prompt=[1] * 10, max_tokens=1)
    req.mm_features = [
        MultiModalFeatureSpec(
            data=None,
            modality="image",
            identifier="img-0",
            mm_position=PlaceholderRange(offset=2, length=6),
        )
    ]
    sched.add_request(req)
    out0 = sched.schedule()
    assert out0.op is LoopOp.PRELUDE and out0.scheduled_encoder_inputs == {"mm-req": [0]}
    assert out0.scheduled_new_reqs and out0.scheduled_new_reqs[0].req_id == "mm-req"
    complete(sched, out0)
    for _ in range(12):
        if not sched.get_num_unfinished_requests():
            break
        out = sched.schedule()
        if out.op is not LoopOp.PRELUDE:
            assert not out.scheduled_encoder_inputs
        complete(sched, out)
    assert not sched.get_num_unfinished_requests()
    sched.shutdown()

    # LoopGlmModelState rejects scheduled_encoder_inputs on non-PRELUDE stages.
    state = object.__new__(LoopGlmModelState)
    state.supports_mm_inputs = True
    calls: list[dict[str, list[int]]] = []
    monkeypatch.setattr(
        DefaultModelState,
        "prepare_inputs_embeds",
        lambda _s, enc, _b, _r: (calls.append(dict(enc)), torch.ones((4, 8)))[1],
    )
    monkeypatch.setattr(state, "dummy_inputs_embeds", lambda n: torch.zeros((n, 8)))
    batch = SimpleNamespace(num_tokens_after_padding=4)
    tok = loop_execution.set(LoopExecution(LoopOp.PRELUDE, (), {}, {}))
    try:
        out = state.prepare_inputs_embeds({}, batch, None)  # type: ignore[arg-type]
        assert out.shape == (4, 8) and calls == [{}]
    finally:
        loop_execution.reset(tok)
    tok = loop_execution.set(LoopExecution(LoopOp.CORE, (), {}, {}))
    try:
        out = state.prepare_inputs_embeds({}, batch, None)  # type: ignore[arg-type]
        assert out.shape == (4, 8)
        with pytest.raises(RuntimeError, match="core stage must not receive"):
            state.prepare_inputs_embeds({"mm-req": [0]}, batch, None)  # type: ignore[arg-type]
    finally:
        loop_execution.reset(tok)
