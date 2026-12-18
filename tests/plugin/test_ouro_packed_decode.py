"""Focused CPU tests for Ouro Cross-Depth Batching (packed decode)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.plugin._scheduler_helpers import CORE, aborted, complete, request, seed
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.core.scheduling_policy import ScheduleOp as Op
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution


def _enable_packed(scheduler):
    scheduler._packed_cross_depth_decode = True
    return scheduler


def test_ouro_packed_decode_packs_mixed_and_adaptive_but_skips_fixed_and_mixed_priority(
    batch_scheduler_factory,
):
    # 1. Mixed budgets pack across depths in both best-effort and full modes.
    s = _enable_packed(batch_scheduler_factory(ouro=True, slots=4, tokens=16))
    for rid, d, loops in (("r0", 0, 2), ("r1", 1, 3), ("r2", 2, 4), ("r3", 3, 4)):
        seed(s, rid, CORE, 1, depth=d, decode=True, loops=loops)
    out = s.schedule()
    assert s.last_selected_op is Op.CROSS_DEPTH_CORE_FULL
    assert {sp.request_id: sp.depth for sp in out.spans} == {"r0": 0, "r1": 1, "r2": 2, "r3": 3}

    # 2. Learned gate packs across depths even with identical max_loops=4.
    s_gate = _enable_packed(batch_scheduler_factory(ouro=True, slots=8, tokens=16))
    for rid, d in (("g0", 0), ("g1", 1), ("g2", 2)):
        seed(s_gate, rid, CORE, 1, depth=d, decode=True, prompt=[1, 2], max_tokens=4, threshold=0.8)
    out_gate = s_gate.schedule()
    assert s_gate.last_selected_op is Op.CORE_BEST_EFFORT
    assert {sp.request_id: sp.depth for sp in out_gate.spans} == {"g0": 0, "g1": 1, "g2": 2}

    # 3. Homogeneous fixed depth stays same-depth; full same-depth decode keeps precedence.
    s_fix = _enable_packed(batch_scheduler_factory(ouro=True, slots=8, tokens=16))
    seed(s_fix, "f0", CORE, 1, depth=0, decode=True, loops=4)
    seed(s_fix, "f1", CORE, 1, depth=1, decode=True, loops=4)
    assert {sp.request_id: sp.depth for sp in s_fix.schedule().spans} == {"f1": 1}

    s_same_full = _enable_packed(batch_scheduler_factory(ouro=True, slots=8, tokens=2))
    seed(s_same_full, "s0", CORE, 1, depth=0, decode=True, loops=2)
    seed(s_same_full, "s1", CORE, 1, depth=0, decode=True, loops=3)
    seed(s_same_full, "s2", CORE, 1, depth=1, decode=True, loops=2)
    out_same = s_same_full.schedule()
    assert s_same_full.last_selected_op is Op.SAME_DEPTH_CORE_FULL
    assert {sp.request_id: sp.depth for sp in out_same.spans} == {"s0": 0, "s1": 0}

    # 4. Priority scheduling packs high-priority mixed decodes without letting a low-priority
    # prompt displace them, while a higher-priority prompt still runs ahead of lower-priority work.
    s_prio = _enable_packed(
        batch_scheduler_factory(ouro=True, slots=4, tokens=16, policy="priority")
    )
    seed(s_prio, "p0", CORE, 1, depth=0, decode=True, loops=2, priority=-10)
    seed(s_prio, "p1", CORE, 1, depth=1, decode=True, loops=4, priority=-10)
    s_prio.add_request(request("w_low", prompt=list(range(15)), max_tokens=4, priority=10))
    out_prio = s_prio.schedule()
    assert {sp.request_id: sp.depth for sp in out_prio.spans} == {"p0": 0, "p1": 1}

    s_prio_hi = _enable_packed(
        batch_scheduler_factory(ouro=True, slots=4, tokens=16, policy="priority")
    )
    seed(s_prio_hi, "low0", CORE, 1, depth=0, decode=True, loops=2, priority=10)
    seed(s_prio_hi, "low1", CORE, 1, depth=1, decode=True, loops=4, priority=10)
    s_prio_hi.add_request(request("w_hi", prompt=[1, 2], max_tokens=4, priority=-10))
    out_hi = s_prio_hi.schedule()
    assert any(sp.request_id == "w_hi" for sp in out_hi.spans)

    # A high-priority running prefill must not promote a lower-priority waiter at depth 0.
    for prompt_len in (15, 2):
        s_inv = _enable_packed(
            batch_scheduler_factory(ouro=True, slots=8, tokens=16, policy="priority")
        )
        seed(s_inv, "d0", CORE, 1, depth=0, decode=True, loops=2, priority=-10)
        seed(s_inv, "d1", CORE, 1, depth=1, decode=True, loops=4, priority=-10)
        seed(s_inv, "p1", CORE, 2, depth=1, decode=False, loops=4, priority=-10)
        s_inv.add_request(
            request("w_low", prompt=list(range(prompt_len)), max_tokens=4, priority=10)
        )
        out_inv = s_inv.schedule()
        ids = {sp.request_id for sp in out_inv.spans}
        assert "p1" in ids and "w_low" not in ids

    # A higher-priority prompt keeps precedence over full lower-priority same-depth decodes.
    s_fall = _enable_packed(
        batch_scheduler_factory(ouro=True, slots=8, tokens=2, policy="priority")
    )
    seed(s_fall, "l1a", CORE, 1, depth=1, decode=True, loops=2, priority=10)
    seed(s_fall, "l2", CORE, 1, depth=2, decode=True, loops=4, priority=10)
    seed(s_fall, "l1b", CORE, 1, depth=1, decode=True, loops=2, priority=10)
    s_fall.add_request(request("hi_p", prompt=[1], max_tokens=4, priority=-10))
    out_fall = s_fall.schedule()
    assert [sp.request_id for sp in out_fall.spans] == ["hi_p"]

    # An intermediate- or equal-priority prompt that disables packing still blocks a full
    # lower-priority decode batch from bypassing higher-priority work.
    for prompt_prio in (0, -10):
        s_mid = _enable_packed(
            batch_scheduler_factory(ouro=True, slots=8, tokens=2, policy="priority")
        )
        seed(s_mid, "hi_d", CORE, 1, depth=1, decode=True, loops=2, priority=-10)
        seed(s_mid, "low_a", CORE, 1, depth=2, decode=True, loops=4, priority=10)
        seed(s_mid, "low_b", CORE, 1, depth=2, decode=True, loops=4, priority=10)
        s_mid.add_request(request("mid_p", prompt=[1], max_tokens=4, priority=prompt_prio))
        out_mid = s_mid.schedule()
        ids_mid = {sp.request_id for sp in out_mid.spans}
        assert ids_mid != {"low_a", "low_b"}
        assert "hi_d" in ids_mid or "mid_p" in ids_mid


def test_ouro_packed_decode_waiter_coalescing_aging_and_prefill_priority(batch_scheduler_factory):
    # Small waiting prefill (< tokens) coalesces while mixed decodes stay packed.
    s = _enable_packed(batch_scheduler_factory(ouro=True, slots=8, tokens=8))
    seed(s, "r0", CORE, 1, depth=0, decode=True, loops=2)
    seed(s, "r1", CORE, 1, depth=1, decode=True, loops=4)
    s.add_request(request("w1", prompt=[1, 2, 3], max_tokens=4))
    out = s.schedule()
    assert {sp.request_id: sp.depth for sp in out.spans} == {"r0": 0, "r1": 1}

    # Reaching the token budget admits the coalesced waiters immediately.
    s2 = _enable_packed(batch_scheduler_factory(ouro=True, slots=8, tokens=8))
    seed(s2, "r0", CORE, 1, depth=0, decode=True, loops=2)
    seed(s2, "r1", CORE, 1, depth=1, decode=True, loops=4)
    s2.add_request(request("w1", prompt=[1, 2, 3, 4], max_tokens=4))
    s2.add_request(request("w2", prompt=[1, 2, 3, 4], max_tokens=4))
    out2 = s2.schedule()
    assert all(sp.depth == 0 for sp in out2.spans)
    assert {sp.request_id for sp in out2.spans if sp.prefill} == {"w1", "w2"}

    # Reaching scheduler_aging_steps also forces admission via AGING_SUBMIT.
    s3 = _enable_packed(batch_scheduler_factory(ouro=True, slots=8, tokens=16))
    seed(s3, "r0", CORE, 1, depth=0, decode=True, loops=2)
    seed(s3, "r1", CORE, 1, depth=1, decode=True, loops=4)
    s3.add_request(request("aged", prompt=[1, 2], max_tokens=4))
    s3._request_states["aged"].ready_since_dispatch = (
        s3._num_dispatches - s3.options.scheduler_aging_steps
    )
    out3 = s3.schedule()
    assert s3.last_selected_op is Op.AGING_SUBMIT
    assert any(sp.request_id == "aged" for sp in out3.spans)

    # An older eligible waiter beats a newer overdue running span in AGING_SUBMIT.
    s3b = _enable_packed(batch_scheduler_factory(ouro=True, slots=8, tokens=2))
    seed(s3b, "r0", CORE, 1, depth=0, decode=True, loops=2)
    seed(s3b, "r1", CORE, 1, depth=1, decode=True, loops=4)
    s3b._num_dispatches = s3b.options.scheduler_aging_steps + 20
    next(iter(s3b._request_states["r1"].spans.values())).ready_since_dispatch = 15
    s3b.add_request(request("older_w", prompt=[1, 2], max_tokens=4))
    s3b._request_states["older_w"].ready_since_dispatch = 5
    out3b = s3b.schedule()
    assert s3b.last_selected_op is Op.AGING_SUBMIT
    assert "older_w" in {sp.request_id for sp in out3b.spans}
    assert "r1" not in {sp.request_id for sp in out3b.spans}

    # If the older aged waiter cannot reserve KV, AGING_SUBMIT still runs the overdue running span.
    s3c = _enable_packed(
        batch_scheduler_factory(ouro=True, slots=8, tokens=64, max_model_len=256, num_kv_blocks=4)
    )
    seed(s3c, "r0", CORE, 1, depth=0, decode=True, loops=2)
    seed(s3c, "r1", CORE, 1, depth=1, decode=True, loops=4)
    s3c._num_dispatches = s3c.options.scheduler_aging_steps + 20
    next(iter(s3c._request_states["r1"].spans.values())).ready_since_dispatch = 15
    s3c.add_request(request("huge_w", prompt=list(range(200)), max_tokens=4))
    s3c._request_states["huge_w"].ready_since_dispatch = 5
    out3c = s3c.schedule()
    assert s3c.last_selected_op is Op.AGING_SUBMIT
    assert "r1" in {sp.request_id for sp in out3c.spans}
    assert "huge_w" not in {sp.request_id for sp in out3c.spans}

    # Blocked prefill window (prefill_capacity == 0) with no waiters keeps cross-depth full active.
    from vllm_rlt.core.batch_builder import LoopBatchBuilder
    from vllm_rlt.core.ready_queue import ReadyQueueView

    s4 = _enable_packed(batch_scheduler_factory(ouro=True, slots=4, tokens=16))
    for rid, d, loops in (("r0", 0, 2), ("r1", 1, 3), ("r2", 2, 4), ("r3", 3, 4)):
        seed(s4, rid, CORE, 1, depth=d, decode=True, loops=loops)
    b4 = LoopBatchBuilder(s4, ReadyQueueView(s4, s4._collect_ready_work(False, 0)), 0)
    assert b4.packed_decode.enabled is True
    assert b4.packed_decode.prefer_prefill is False
    assert b4.packed_decode.eligible_decode_count == 4
    cross_candidates = list(b4.candidates(Op.CROSS_DEPTH_CORE_FULL))
    assert cross_candidates
    assert {i.request_id for i in cross_candidates[0].batch_work} == {"r0", "r1", "r2", "r3"}


def test_packed_decode_skips_underfilled_full_cross_depth_and_reuses_queue_summary(
    batch_scheduler_factory, monkeypatch
):
    from vllm_rlt.core.batch_builder import LoopBatchBuilder
    from vllm_rlt.core.ready_queue import ReadyQueueView

    # 1. FCFS repro: A (loops=2) and B (loops=3) advance two passes so A starts its next token
    #    at depth 0 and B is on pass 3 (depth 2) while two 2-token prompts wait. q.core_stats has
    #    4 spans (full), but only 2 eligible decodes, so CROSS_DEPTH_CORE_FULL is skipped and
    #    [B, A] is dispatched after yielding a single candidate from _core_packs().
    s = _enable_packed(batch_scheduler_factory(ouro=True, slots=4, tokens=16))
    seed(s, "A", CORE, 1, depth=0, decode=True, loops=2, max_tokens=4)
    seed(s, "B", CORE, 1, depth=0, decode=True, loops=3, max_tokens=4)
    for _ in range(2):
        complete(s, s.schedule())
    s.add_request(request("w1", prompt=[1, 2], max_tokens=4))
    s.add_request(request("w2", prompt=[1, 2], max_tokens=4))

    yielded_packs: list[list[str]] = []
    orig_core_packs = LoopBatchBuilder._core_packs

    def _trace_core_packs(self, *args, **kwargs):
        for work in orig_core_packs(self, *args, **kwargs):
            yielded_packs.append([item.request_id for item in work])
            yield work

    monkeypatch.setattr(LoopBatchBuilder, "_core_packs", _trace_core_packs)
    out = s.schedule()
    assert s.last_selected_op is Op.CORE_BEST_EFFORT
    assert [(sp.request_id, sp.depth) for sp in out.spans] == [("B", 2), ("A", 0)]
    assert yielded_packs == [["B", "A"]]

    # 2. Priority scheduling: 5 total CORE spans (== 5 slots), but only 2 decodes pass priority
    #    filtering; CROSS_DEPTH_CORE_FULL is skipped and [A, B] yields once in best-effort.
    sp = _enable_packed(batch_scheduler_factory(ouro=True, slots=5, tokens=16, policy="priority"))
    seed(sp, "A", CORE, 1, depth=0, decode=True, loops=2, priority=0)
    seed(sp, "B", CORE, 1, depth=1, decode=True, loops=3, priority=0)
    sp.add_request(request("w", prompt=[1, 2], max_tokens=4, priority=0))
    seed(sp, "C", CORE, 1, depth=0, decode=True, loops=2, priority=10)
    seed(sp, "D", CORE, 1, depth=1, decode=True, loops=3, priority=10)
    yielded_packs.clear()
    out_p = sp.schedule()
    assert sp.last_selected_op is Op.CORE_BEST_EFFORT
    assert [(spn.request_id, spn.depth) for spn in out_p.spans] == [("A", 0), ("B", 1)]
    assert yielded_packs == [["A", "B"]]

    # 3. ReadyQueueView collects packed_core_summary in one pass, LoopBatchBuilder reuses it
    #    without scanning ready_core_work, and non-packed layouts skip summary collection.
    for policy in ("fcfs", "priority"):
        sq = _enable_packed(batch_scheduler_factory(ouro=True, slots=4, tokens=16, policy=policy))
        seed(sq, "d0", CORE, 1, depth=0, decode=True, loops=2, priority=0)
        seed(sq, "d1", CORE, 1, depth=1, decode=True, loops=3, priority=0)
        sq.add_request(request("w", prompt=[1, 2], max_tokens=4, priority=0))
        q = ReadyQueueView(sq, sq._collect_ready_work(False, sq._prefill_capacity()))
        assert q.packed_core_summary is not None
        assert q.packed_core_summary.eligible_decode_count == 2
        if policy == "fcfs":
            assert not q.packed_core_summary.all_decode_depths
            assert not q.packed_core_summary.all_decode_limits
        else:
            assert q.packed_core_summary.all_decode_depths == {0, 1}
            assert q.packed_core_summary.all_decode_limits == {2, 3}

        class _NoScanList(list):
            def __iter__(self):
                raise AssertionError("LoopBatchBuilder should not scan ready_core_work")

        q.ready_core_work = _NoScanList(q.ready_core_work)
        builder = LoopBatchBuilder(sq, q, sq._prefill_capacity())
        assert builder.packed_decode.enabled is True
        assert builder.packed_decode.eligible_decode_count == 2
        assert list(builder.candidates(Op.CROSS_DEPTH_CORE_FULL)) == []

    # Non-packed layouts and disabled cross-depth skip ReadyQueueView packed summary work.
    s_non_packed = batch_scheduler_factory(ouro=False, slots=4, tokens=16)
    seed(s_non_packed, "i0", CORE, 1, depth=0, decode=True, loops=2)
    q_non_packed = ReadyQueueView(
        s_non_packed, s_non_packed._collect_ready_work(False, s_non_packed._prefill_capacity())
    )
    assert q_non_packed.packed_core_summary is None

    s_disabled = _enable_packed(
        batch_scheduler_factory(
            ouro=True, slots=4, tokens=16, runtime_overrides={"scheduler_enable_cross_depth": False}
        )
    )
    seed(s_disabled, "x0", CORE, 1, depth=0, decode=True, loops=2)
    q_disabled = ReadyQueueView(
        s_disabled, s_disabled._collect_ready_work(False, s_disabled._prefill_capacity())
    )
    assert q_disabled.packed_core_summary is None

    # Config-layer capability gates packed cross-depth decode and respects cross_depth_decode=False.
    from tests.plugin.test_ouro_adaptive_fast_path import _make_config
    from vllm_rlt.config import supports_packed_cross_depth_decode

    assert supports_packed_cross_depth_decode(_make_config())
    assert not supports_packed_cross_depth_decode(_make_config(backend="FLASH_ATTN"))
    non_ouro_cfg = _make_config()
    non_ouro_cfg.model_config.hf_text_config.model_type = "llama"
    assert not supports_packed_cross_depth_decode(non_ouro_cfg)
    s_opt_off = batch_scheduler_factory(
        ouro=True, slots=4, tokens=16, runtime_overrides={"cross_depth_decode": False}
    )
    assert s_opt_off._packed_cross_depth_decode is False

    # ReadyQueueView.aging_candidates preserves both distinct candidates oldest-first, keeps the
    # existing _overdue candidate first on ties, and omits aged_waiting_prefill unless promoted.
    s_tie = _enable_packed(batch_scheduler_factory(ouro=True, slots=8, tokens=16))
    seed(s_tie, "r0", CORE, 1, depth=0, decode=True, loops=2)
    seed(s_tie, "r1", CORE, 1, depth=1, decode=True, loops=4)
    s_tie._num_dispatches = s_tie.options.scheduler_aging_steps + 20
    next(iter(s_tie._request_states["r1"].spans.values())).ready_since_dispatch = 10
    s_tie.add_request(request("w_tie", prompt=[1, 2], max_tokens=4))
    s_tie._request_states["w_tie"].ready_since_dispatch = 10
    q_tie = ReadyQueueView(s_tie, s_tie._collect_ready_work(False, s_tie._prefill_capacity()))
    assert [i.request_id for i in q_tie.aging_candidates(promote_waiter=False)] == ["r1"]
    assert [i.request_id for i in q_tie.aging_candidates(promote_waiter=True)] == ["r1", "w_tie"]
    s_tie._request_states["w_tie"].ready_since_dispatch = 8
    q_older = ReadyQueueView(s_tie, s_tie._collect_ready_work(False, s_tie._prefill_capacity()))
    assert [i.request_id for i in q_older.aging_candidates(promote_waiter=True)] == ["w_tie", "r1"]

    # SAME_DEPTH_CORE_FULL compares candidate priorities pairwise against the first N entries of
    # ready_core_work, accepting full same-depth batches that already match the top-N priorities
    # (including equal-priority ties where a same-depth full batch avoids cross-depth packing).
    for prios, expected_op, expected_ids, expected_calls in (
        ((0, 1, 2), Op.SAME_DEPTH_CORE_FULL, ["A", "B"], 1),
        ((0, 2, 1), Op.CROSS_DEPTH_CORE_FULL, ["A", "C"], 2),
        ((0, 1, 1), Op.SAME_DEPTH_CORE_FULL, ["A", "B"], 1),
    ):
        s_top = _enable_packed(
            batch_scheduler_factory(ouro=True, slots=4, tokens=2, policy="priority")
        )
        seed(s_top, "A", CORE, 1, depth=0, decode=True, loops=3, priority=prios[0])
        # Seed C before B so C arrives earlier on the equal-priority (0, 1, 1) tie.
        seed(s_top, "C", CORE, 1, depth=1, decode=True, loops=4, priority=prios[2])
        seed(s_top, "B", CORE, 1, depth=0, decode=True, loops=3, priority=prios[1])
        yielded_packs.clear()
        out_top = s_top.schedule()
        assert s_top.last_selected_op is expected_op
        assert [sp.request_id for sp in out_top.spans] == expected_ids
        assert len(yielded_packs) == expected_calls

    # Pure eligible decode batches skip per-row filtering and slice directly without _pack_in_order.
    s_pure = _enable_packed(batch_scheduler_factory(ouro=True, slots=4, tokens=16))
    for rid, d, loops in (("p0", 0, 2), ("p1", 1, 3), ("p2", 2, 4), ("p3", 3, 4)):
        seed(s_pure, rid, CORE, 1, depth=d, decode=True, loops=loops)
    b_pure = LoopBatchBuilder(
        s_pure, ReadyQueueView(s_pure, s_pure._collect_ready_work(False, 16)), 16
    )
    monkeypatch.setattr(
        b_pure,
        "_eligible_packed_decode",
        lambda item: (_ for _ in ()).throw(
            AssertionError("pure eligible decode batch should skip per-row filtering")
        ),
    )
    monkeypatch.setattr(
        b_pure,
        "_pack_in_order",
        lambda items: (_ for _ in ()).throw(
            AssertionError("packed decode without required_work should slice directly")
        ),
    )
    pure_pack = next(b_pure._core_packs(cross=True, full_only=True))
    assert {i.request_id for i in pure_pack} == {"p0", "p1", "p2", "p3"}

    # CORE_BEST_EFFORT prefill fallback skips decode-only depth queues before packing.
    s_pf = _enable_packed(batch_scheduler_factory(ouro=True, slots=8, tokens=8))
    for rid, d, loops in (("d1", 1, 2), ("d2", 2, 3), ("d3", 3, 4)):
        seed(s_pf, rid, CORE, 1, depth=d, decode=True, loops=loops)
    s_pf.add_request(request("w_full", prompt=list(range(8)), max_tokens=4))
    b_pf = LoopBatchBuilder(s_pf, ReadyQueueView(s_pf, s_pf._collect_ready_work(False, 8)), 8)
    yielded_packs.clear()
    pf_cand = next(b_pf.candidates(Op.CORE_BEST_EFFORT))
    assert [i.request_id for i in pf_cand.batch_work] == ["w_full"]
    assert yielded_packs == [["w_full"]]


@pytest.mark.parametrize(
    ("mode", "packed", "expected"),
    [("PIECEWISE", True, 2), ("PIECEWISE", False, 64), ("FULL_AND_PIECEWISE", True, 4)],
)
def test_ouro_decode_pads_only_for_replayable_modes(mode, packed, expected):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
    from vllm_rlt.worker.input_batch import LoopInputBuilder

    graphs = object.__new__(LoopCudaGraphManager)
    graphs.mode = CUDAGraphMode[mode]
    graphs.piecewise_sizes = (1, 64)
    graphs.full_decode_sizes = (1, 4)
    runner = SimpleNamespace(_loop_cudagraph_manager=graphs)
    spans = (LoopSpan("a", 8, 1, 0), LoopSpan("b", 12, 1, int(packed)))
    step = LoopExecution(LoopOp.CORE, spans, {}, {})
    step.packed_core = packed
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, 2, 2)
    rows = (("a", 0, 8, 1, False), ("b", 1, 12, 1, False))
    result = LoopInputBuilder()._pad_graph_inputs(
        runner, step, SimpleNamespace(num_tokens=2, has_prefill=False), desc, rows
    )
    assert result.num_tokens == expected
    assert step.is_uniform_decode
    if expected == 2:
        assert result is desc and step.cudagraph_mode_override is None
    else:
        assert step.cudagraph_mode_override is graphs.mode.decode_mode()


@pytest.mark.parametrize("fixed_terminal", [True, False])
def test_packed_terminal_gate_skips_threshold_copy_and_readback(monkeypatch, fixed_terminal):
    from vllm_rlt.models.ouro_packed import OuroPackedDecode, _OuroState

    model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=4),
        model=SimpleNamespace(embed_tokens=SimpleNamespace(params_dtype=torch.float32), layers=()),
    )
    packed = OuroPackedDecode(model, max_num_reqs=2)
    spans = (
        LoopSpan("gate", 8, 1, 3, last_core=True, sample=True, exit_threshold=0.5),
        LoopSpan("fixed", 5, 1, 0, last_core=fixed_terminal, sample=fixed_terminal),
    )
    states = {"gate": {8: _OuroState(None, slot=1)}}
    step = LoopExecution(LoopOp.CORE, spans, states, {})
    step.ordered_spans = spans
    step.prepared_batch = SimpleNamespace(
        row_keys=(("gate", 1, 8, 1, False), ("fixed", 0, 5, 1, False))
    )

    def execute(step, ids, positions, meta, thresholds, *args):
        assert meta.shape == (2, 2)
        assert thresholds.data_ptr() == packed._ring.no_exit_thresholds.data_ptr()
        return torch.empty(2, 4), None  # No device mask can be read back.

    monkeypatch.setattr(packed, "_execute", execute)
    packed.run(step, torch.tensor([1, 2]), torch.tensor([8, 5]))
    assert step.exit_depths == {"gate": 3}
    assert ("fixed" in states) == (not fixed_terminal)

    # Non-terminal adaptive row below min_loops also reuses no_exit_thresholds and skips readback.
    early_spans = (
        LoopSpan("min_gate", 9, 1, 0, exit_threshold=0.1, min_loops=2),
        LoopSpan("fixed2", 6, 1, 0, last_core=True, sample=True),
    )
    early_step = LoopExecution(LoopOp.CORE, early_spans, {}, {})
    early_step.ordered_spans = early_spans
    early_step.prepared_batch = SimpleNamespace(
        row_keys=(("min_gate", 1, 9, 1, False), ("fixed2", 0, 6, 1, False))
    )
    packed.run(early_step, torch.tensor([1, 2]), torch.tensor([9, 6]))
    assert early_step.exit_depths == {}
    assert "min_gate" in early_step.states_by_request


def test_ouro_packed_decode_slots_migration_and_adaptive_exits(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.models import ouro, ouro_packed

    hidden_size = 4
    shared_kv = torch.zeros((4 * 3, 1, 2, 4), dtype=torch.float32)

    class _FakeLayer:
        def __init__(self):
            self.calls = 0
            self.self_attn = SimpleNamespace(
                attn=SimpleNamespace(layer_name="l0.d0", kv_cache=shared_kv[0:3], impl=None)
            )
            self.pass_caches = [
                SimpleNamespace(
                    layer_name=f"l0.d{d}", kv_cache=shared_kv[d * 3 : (d + 1) * 3], impl=None
                )
                for d in range(1, 4)
            ]

        def __call__(self, positions, hidden_states, residual, depth, *, packed=None):
            self.calls += 1
            if packed is not None:
                _view, metadata = packed
                return hidden_states + (metadata.depths + 1).unsqueeze(-1).float() * 10.0, residual
            return hidden_states + (depth + 1) * 10.0, residual, hidden_states, hidden_states

    fake_layer = _FakeLayer()
    model = ouro.LoopOuroForCausalLM.__new__(ouro.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=4, hidden_size=hidden_size)
    model.packed_decode = ouro_packed.OuroPackedDecode(model, max_num_reqs=6)
    model.model = SimpleNamespace(
        # Quantized embeddings expose params_dtype without a dense .weight tensor.
        embed_tokens=SimpleNamespace(params_dtype=torch.float32),
        embed_input_ids=lambda ids: (ids.float() + 1.0).unsqueeze(-1).expand(-1, hidden_size),
        layers=[fake_layer],
        norm=lambda h, r: (h, r),
        early_exit_gate=lambda h: torch.zeros((h.shape[0], 1), dtype=h.dtype),
    )
    monkeypatch.setattr(
        ouro_packed,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={
                f"l0.d{d}": SimpleNamespace(query_start_loc=torch.arange(5)) for d in range(4)
            }
        ),
    )
    monkeypatch.setattr(
        ouro_packed,
        "route_kv_pages",
        lambda view, entries, depths, *args, **kwargs: SimpleNamespace(depths=depths),
    )

    assert model.can_pack_decode([[SimpleNamespace(layer_names=[f"l0.d{d}" for d in range(4)])]])
    assert not model.can_pack_decode(
        [
            [SimpleNamespace(layer_names=["l0.d0", "l0.d1"])],
            [SimpleNamespace(layer_names=["l0.d2", "l0.d3"])],
        ]
    )

    states: dict[str, dict[int, object]] = {}
    # Step 1: same-depth depth 0 for r0 (embed(2)=3.0 -> +10 = 13.0).
    s1 = LoopExecution(LoopOp.CORE, (LoopSpan("r0", 4, 1, 0),), states, {})
    s1.ordered_spans = s1.spans
    ctx = loop_execution.set(s1)
    try:
        out1 = model(torch.tensor([2]), torch.tensor([4]))
    finally:
        loop_execution.reset(ctx)
    assert torch.allclose(out1, torch.full((1, hidden_size), 13.0))

    # Step 2: packed decode mixes r0 (d=1, slot=4, migrated) and r1 (d=0, slot=1, adaptive exit),
    # padded to 4 rows so padding writes only to pad_slot=6.
    s2 = LoopExecution(
        LoopOp.CORE,
        (
            LoopSpan("r0", 4, 1, 1),
            LoopSpan("r1", 5, 1, 0, exit_threshold=0.4, min_loops=1),
        ),
        states,
        {},
    )
    s2.ordered_spans = s2.spans
    s2.packed_core = True
    s2.prepared_batch = SimpleNamespace(row_keys=(("r0", 4, 4, 1, False), ("r1", 1, 5, 1, False)))
    ctx = loop_execution.set(s2)
    try:
        out2 = model(torch.tensor([9, 4, 0, 0]), torch.tensor([4, 5, 0, 0]))
    finally:
        loop_execution.reset(ctx)
    assert torch.allclose(out2[0], torch.full((hidden_size,), 33.0))
    assert torch.allclose(out2[1], torch.full((hidden_size,), 15.0))
    assert s2.exit_depths == {"r1": 0}
    assert states["r0"][4].hidden_states is None and states["r0"][4].slot == 4
    assert torch.all(model.packed_decode._slot_hidden[0] == 0.0)

    # Step 3: same-depth depth 2 resumes r0 directly from _slot_hidden[4].
    s3 = LoopExecution(LoopOp.CORE, (LoopSpan("r0", 4, 1, 2, last_core=True),), states, {})
    s3.ordered_spans = s3.spans
    ctx = loop_execution.set(s3)
    try:
        out3 = model(torch.tensor([0]), torch.tensor([4]))
    finally:
        loop_execution.reset(ctx)
    assert torch.allclose(out3, torch.full((1, hidden_size), 63.0))
    assert fake_layer.calls == 3


def test_packed_decode_non_contiguous_sampling():
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_rlt.worker.input_batch import LoopInputBuilder

    idx = torch.tensor([10, 20, 30, 40], dtype=torch.int64)
    batch = InputBatch(
        req_ids=["r0", "r1", "r2", "r3"],
        num_reqs=4,
        num_reqs_after_padding=6,
        idx_mapping=idx,
        idx_mapping_np=np.array([10, 20, 30, 40], dtype=np.intp),
        expanded_idx_mapping=idx,
        expanded_local_pos=torch.zeros(4, dtype=torch.int32),
        num_scheduled_tokens=np.ones(4, dtype=np.int32),
        num_tokens=4,
        num_tokens_after_padding=6,
        num_draft_tokens=0,
        num_draft_tokens_per_req=None,
        query_start_loc=torch.tensor([0, 1, 2, 3, 4, 4, 4], dtype=torch.int32),
        query_start_loc_np=np.array([0, 1, 2, 3, 4, 4, 4], dtype=np.int32),
        seq_lens=torch.tensor([11, 22, 33, 44, 0, 0], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([11, 22, 33, 44, 0, 0], dtype=torch.int32),
        dcp_local_seq_lens=None,
        num_computed_tokens_np=np.array([10, 21, 32, 43], dtype=np.int32),
        prefill_len_np=np.array([5, 6, 7, 8], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([5, 6, 7, 8], dtype=np.int32),
        is_prefilling_np=np.zeros(4, dtype=bool),
        has_prefill=False,
        decode_graph_eligible=True,
        input_ids=torch.tensor([100, 101, 102, 103, 0, 0], dtype=torch.int32),
        positions=torch.tensor([10, 21, 32, 43, 0, 0], dtype=torch.int64),
        is_padding=torch.tensor([False, False, False, False, True, True]),
        logits_indices=torch.arange(4, dtype=torch.int64),
        cu_num_logits=torch.arange(5, dtype=torch.int32),
        cu_num_logits_np=np.arange(5, dtype=np.int32),
        has_structured_output_reqs=False,
        prompt_lens=None,
        prefill_runs_as_decode_np=np.zeros(4, dtype=bool),
        max_seq_len_np=np.full(4, 100, dtype=np.int32),
    )
    assert LoopInputBuilder.packed_decode_sample_rows(batch, [0, 1, 2, 3]) is batch
    contig = LoopInputBuilder.packed_decode_sample_rows(batch, [1, 2])
    assert contig.req_ids == ["r1", "r2"]
    assert contig.logits_indices.tolist() == [1, 2]
    assert contig.idx_mapping.tolist() == [20, 30]
    assert contig.expanded_idx_mapping is contig.idx_mapping
    assert contig.input_ids[contig.logits_indices].tolist() == [101, 102]
    sampled = LoopInputBuilder.packed_decode_sample_rows(batch, [1, 3])
    assert sampled.req_ids == ["r1", "r3"]
    assert sampled.logits_indices.tolist() == [1, 3]
    assert sampled.idx_mapping.tolist() == [20, 40]
    assert sampled.expanded_idx_mapping is sampled.idx_mapping
    assert sampled.input_ids[sampled.logits_indices].tolist() == [101, 103]


def test_ouro_aged_waiter_guarded_by_running_prefill_and_inflight_window(batch_scheduler_factory):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    # 1. Active running prefill prevents an overdue waiter from hijacking AGING_SUBMIT.
    s = _enable_packed(batch_scheduler_factory(ouro=True, slots=8, tokens=16))
    seed(s, "d0", CORE, 1, depth=0, decode=True, loops=2)
    seed(s, "d1", CORE, 1, depth=1, decode=True, loops=4)
    seed(s, "p_run", CORE, 8, depth=1, decode=False, prompt=list(range(8)), loops=4)
    s._num_dispatches = s.options.scheduler_aging_steps + 5
    s.add_request(request("w_aged", prompt=list(range(8)), max_tokens=4))
    s._request_states["w_aged"].ready_since_dispatch = 0
    out = s.schedule()
    assert s.last_selected_op is not Op.AGING_SUBMIT
    assert "p_run" in {sp.request_id for sp in out.spans}
    assert "w_aged" not in {sp.request_id for sp in out.spans}

    # 2. When an in-flight prefill span saturates prefill_window so prefill_capacity < waiter_chunk,
    #    the overdue waiter is not Zeno-sliced; packed decodes run until the window refills.
    s2 = _enable_packed(
        batch_scheduler_factory(
            ouro=True, slots=8, tokens=16, async_scheduling=True, prefill_window=64
        )
    )
    seed(s2, "p_if", CORE, 12, depth=3, decode=False, prompt=list(range(12)), loops=4)
    out_p = s2.schedule()
    assert [sp.request_id for sp in out_p.spans] == ["p_if"]
    # p_if is in flight at final depth (outstanding = 12 * 1 = 12 -> available = (64 - 12) // 4 = 13
    # < waiter_chunk 16).
    assert s2._prefill_capacity() == 13
    seed(s2, "d0", CORE, 1, depth=0, decode=True, loops=2)
    seed(s2, "d1", CORE, 1, depth=1, decode=True, loops=4)
    s2._num_dispatches = s2.options.scheduler_aging_steps + 5
    s2.add_request(request("w_big", prompt=list(range(16)), max_tokens=4))
    s2._request_states["w_big"].ready_since_dispatch = 0
    out2 = s2.schedule()
    assert all(not sp.prefill for sp in out2.spans)
    assert {"d0", "d1"} <= {sp.request_id for sp in out2.spans}
    assert "w_big" not in {sp.request_id for sp in out2.spans}

    # 3. Once the in-flight prefill completes and the window refills, the aged waiter runs without
    #    starvation at its full chunk size.
    s2.update_from_output(out_p, LoopModelRunnerOutput(req_ids=["p_if"], sampled_token_ids=[[9]]))
    s2.finish_requests(["p_if"], aborted())
    s2.update_from_output(
        out2,
        LoopModelRunnerOutput(
            req_ids=[sp.request_id for sp in out2.spans],
            sampled_token_ids=[[] for _ in out2.spans],
        ),
    )
    out3 = s2.schedule()
    assert s2.last_selected_op is Op.AGING_SUBMIT
    w_spans = [sp for sp in out3.spans if sp.request_id == "w_big"]
    assert len(w_spans) == 1 and w_spans[0].token_count == 16

    # 4. Transient same-depth mixed-budget decode also defers a window-clipped waiter instead of
    #    emitting a fragmented prefill chunk.
    s3 = _enable_packed(
        batch_scheduler_factory(
            ouro=True, slots=8, tokens=16, async_scheduling=True, prefill_window=64
        )
    )
    seed(s3, "p_if", CORE, 12, depth=3, decode=False, prompt=list(range(12)), loops=4)
    s3.schedule()
    seed(s3, "d0", CORE, 1, depth=0, decode=True, loops=2)
    seed(s3, "d1", CORE, 1, depth=0, decode=True, loops=4)
    s3.add_request(request("w_clip", prompt=list(range(16)), max_tokens=4))
    out_clip = s3.schedule()
    assert {"d0", "d1"} <= {sp.request_id for sp in out_clip.spans}
    assert "w_clip" not in {sp.request_id for sp in out_clip.spans}
    assert all(not sp.prefill for sp in out_clip.spans)


def test_ouro_incremental_chunk_reservation_bounds_queue_scans(
    batch_scheduler_factory, monkeypatch
):
    from unittest.mock import Mock

    from tests.plugin._scheduler_helpers import complete

    # Eight pages. The first two prompts each take one now and need two more later.
    s = batch_scheduler_factory(
        ouro=True, slots=8, tokens=32, block_size=4, long_prefill_token_threshold=4, num_kv_blocks=9
    )
    scan = Mock(wraps=s._inflight_prefill_reserved_blocks)
    monkeypatch.setattr(s, "_inflight_prefill_reserved_blocks", scan)
    for name, length in (("a", 12), ("b", 12), ("c", 4), ("d", 4), ("blocked", 4)):
        s.add_request(request(name, prompt=list(range(length)), max_tokens=1))

    first = s.schedule()
    assert first.num_scheduled_tokens == {"a": 4, "b": 4, "c": 4, "d": 4}
    assert scan.call_count == 1
    assert s._kv_cache_manager.block_pool.get_num_free_blocks() == 4
    complete(s, first)
    for _ in range(3):
        complete(s, s.schedule())

    # The two short prompts have finished. The continuing chunks spend their reserved
    # pages, and the previously blocked waiter can now be admitted.
    scan.reset_mock()
    second = s.schedule()
    assert second.num_scheduled_tokens == {"a": 4, "b": 4, "blocked": 4}
    assert scan.call_count == 1


def test_ouro_kv_blocked_waiter_falls_back_to_packed_decode_and_reserves_inflight_blocks(
    batch_scheduler_factory,
):
    # 1. When a waiting prefill cannot fit in KV, CORE_BEST_EFFORT rejects the depth-0-only
    #    prefill candidate and falls back to full packed cross-depth decode instead of emitting
    #    an unpacked depth-0-only decode batch.
    s = _enable_packed(
        batch_scheduler_factory(ouro=True, slots=8, tokens=32, max_model_len=256, num_kv_blocks=6)
    )
    s._reserve_full_input = True
    seed(s, "d0", CORE, 1, depth=0, decode=True, loops=2, max_tokens=20)
    seed(s, "d1", CORE, 1, depth=1, decode=True, loops=4, max_tokens=20)
    # 5 usable blocks total; d0 & d1 hold 2 blocks -> 3 free blocks.
    # w_huge needs 96 tokens -> full_sequence_must_fit fails.
    s.add_request(request("w_huge", prompt=list(range(96)), max_tokens=4))
    out = s.schedule()
    assert {sp.request_id: sp.depth for sp in out.spans} == {"d0": 0, "d1": 1}

    # 2. In-flight prefill reserved_blocks prevents admitting a second chunked prompt whose
    #    full sequence would oversubscribe KV alongside the first running prompt's remaining chunks.
    s2 = _enable_packed(
        batch_scheduler_factory(ouro=True, slots=8, tokens=32, max_model_len=256, num_kv_blocks=7)
    )
    s2._reserve_full_input = True
    bs = s2._kv_cache_manager.coordinator.single_type_managers[0].block_size
    s2.prefill_chunk_size = 2 * bs
    # 6 usable blocks (6 * bs tokens). p1 (4 * bs tokens = 4 blocks) takes 2 blocks for chunk 0,
    # leaving 4 free blocks while committing 2 unallocated blocks for chunk 1.
    s2.add_request(request("p1", prompt=list(range(4 * bs)), max_tokens=4))
    out_p1 = s2.schedule()
    assert [sp.request_id for sp in out_p1.spans] == ["p1"]
    assert s2._inflight_prefill_reserved_blocks() == 2

    # p2 (3 * bs tokens = 3 blocks): 3 + 2 reserved = 5 > 4 free blocks -> rejected!
    s2.add_request(request("p2", prompt=list(range(3 * bs)), max_tokens=4))
    p2_state = s2._request_states["p2"]
    assert s2._reserve_span(p2_state, 2 * bs, [], allow_preemption=False) is None
    # p3 (2 * bs tokens = 2 blocks): 2 + 2 reserved = 4 <= 4 free blocks -> admitted!
    s2.add_request(request("p3", prompt=list(range(2 * bs)), max_tokens=4))
    p3_state = s2._request_states["p3"]
    assert s2._reserve_span(p3_state, 2 * bs, [], allow_preemption=False) is not None


def test_predict_incoming_waiter_work_draining_horizon_and_priority_backlog(
    batch_scheduler_factory,
):
    from vllm.v1.request import RequestStatus

    # 1. Closed-loop horizon counts draining slots and running decodes finishing within horizon,
    #    while ignoring long-remaining decodes and running prefills.
    s = _enable_packed(batch_scheduler_factory(ouro=True, slots=8, tokens=16))
    seed(s, "fin_soon", CORE, 1, depth=0, decode=True, loops=2, max_tokens=2)
    seed(s, "long_run", CORE, 1, depth=1, decode=True, loops=4, max_tokens=20)
    seed(s, "run_pref", CORE, 4, depth=0, decode=False, prompt=[1, 2, 3, 4], loops=2, max_tokens=1)
    drain_state = seed(s, "draining", CORE, 1, depth=1, decode=True, loops=2, max_tokens=2)
    drain_state.request.status = RequestStatus.FINISHED_LENGTH_CAPPED
    drain_state.num_in_flight_spans = 1

    # fin_soon has remaining_tokens=1, limit=2 -> 2 passes <= horizon=4; draining adds 1.
    assert s.predict_incoming_waiter_work(8, horizon=4) == (2, 8)
    # With horizon=1, only the draining slot qualifies.
    assert s.predict_incoming_waiter_work(8, horizon=1) == (1, 8)

    # 2. Priority backlog: when queued waiters beyond available slots all have strictly lower
    #    priority than max_priority, return (0, 0) instead of falling back to closed-loop estimate.
    sp = _enable_packed(batch_scheduler_factory(ouro=True, slots=4, tokens=16, policy="priority"))
    seed(sp, "r0", CORE, 1, depth=0, decode=True, loops=2, max_tokens=2, priority=-10)
    seed(sp, "r1", CORE, 1, depth=1, decode=True, loops=4, max_tokens=20, priority=-10)
    sp.add_request(request("w_hi", prompt=[1, 2], max_tokens=4, priority=-10))
    sp.add_request(request("w_low1", prompt=[1, 2, 3], max_tokens=4, priority=10))
    sp.add_request(request("w_low2", prompt=[1, 2, 3, 4], max_tokens=4, priority=10))
    # available = 4 - 2 = 2 -> waiting[2:] = [w_low2] (priority 10 > -10) -> no high-prio incoming.
    assert sp.predict_incoming_waiter_work(2, horizon=4, max_priority=-10) == (0, 0)
    # Allowing priority <= 10 sees w_low2 (4 prompt tokens) constrained by soon_free_slots=1.
    assert sp.predict_incoming_waiter_work(2, horizon=4, max_priority=10) == (1, 4)


def test_ouro_predictive_waiter_coalescing_horizon_transient_sync_and_limits(
    batch_scheduler_factory,
):
    from vllm_rlt.core.batch_builder import LoopBatchBuilder
    from vllm_rlt.core.ready_queue import ReadyQueueView

    # 1. No near-term completions (inc_slots == 0): small waiter admits immediately instead of
    #    idling until scheduler_aging_steps.
    s_imm = _enable_packed(batch_scheduler_factory(ouro=True, slots=8, tokens=8))
    seed(s_imm, "r0", CORE, 1, depth=0, decode=True, loops=2, max_tokens=50)
    seed(s_imm, "r1", CORE, 1, depth=1, decode=True, loops=4, max_tokens=50)
    s_imm.add_request(request("w_lone", prompt=[1, 2, 3], max_tokens=4))
    out_imm = s_imm.schedule()
    assert "w_lone" in {sp.request_id for sp in out_imm.spans if sp.prefill}

    # 2. Transient same-depth alignment in mixed-budget decode: when a running decode finishes
    #    within horizon and merging saves a dispatch, defer the partial waiter instead of firing
    #    a fragmented prefill.
    s_sync = _enable_packed(batch_scheduler_factory(ouro=True, slots=8, tokens=8))
    seed(s_sync, "r0", CORE, 1, depth=0, decode=True, loops=2, max_tokens=2)
    seed(s_sync, "r1", CORE, 1, depth=0, decode=True, loops=4, max_tokens=50)
    s_sync.add_request(request("w_part", prompt=[1, 2, 3], max_tokens=4))
    out_sync = s_sync.schedule()
    assert {sp.request_id for sp in out_sync.spans} == {"r0", "r1"}
    assert all(not sp.prefill for sp in out_sync.spans)

    # Reaching scheduler_aging_steps overrides transient deferral so waiters cannot starve.
    s_sync._num_dispatches += s_sync.options.scheduler_aging_steps
    out_aged = s_sync.schedule()
    assert "w_part" in {sp.request_id for sp in out_aged.spans if sp.prefill}

    # 3. Non-mergeable waiter (5 + 5 > 8 -> estimate_dispatches_saved == 0) admits immediately even
    #    when another slot is finishing within horizon.
    s_nomerge = _enable_packed(batch_scheduler_factory(ouro=True, slots=8, tokens=8))
    seed(s_nomerge, "r0", CORE, 1, depth=0, decode=True, loops=2, max_tokens=2)
    seed(s_nomerge, "r1", CORE, 1, depth=1, decode=True, loops=4, max_tokens=50)
    s_nomerge.add_request(request("w_big", prompt=[1, 2, 3, 4, 5], max_tokens=4))
    out_nomerge = s_nomerge.schedule()
    assert "w_big" in {sp.request_id for sp in out_nomerge.spans if sp.prefill}

    # 4. Priority fairness: a high-priority waiter is not deferred when queued backlog is strictly
    #    lower priority.
    s_prio = _enable_packed(
        batch_scheduler_factory(ouro=True, slots=4, tokens=8, policy="priority")
    )
    seed(s_prio, "r0", CORE, 1, depth=0, decode=True, loops=2, max_tokens=2, priority=-10)
    seed(s_prio, "r1", CORE, 1, depth=1, decode=True, loops=4, max_tokens=50, priority=-10)
    s_prio.add_request(request("w_hi", prompt=[1, 2, 3], max_tokens=4, priority=-10))
    s_prio.add_request(request("w_low1", prompt=[1, 2], max_tokens=4, priority=10))
    s_prio.add_request(request("w_low2", prompt=[1, 2], max_tokens=4, priority=10))
    out_prio = s_prio.schedule()
    assert "w_hi" in {sp.request_id for sp in out_prio.spans if sp.prefill}

    # 5. Inkling (packed decode disabled) keeps packed_decode disabled and defer_waiters False.
    s_ink = batch_scheduler_factory(ouro=False, slots=8, tokens=8)
    seed(s_ink, "i0", CORE, 1, depth=0, decode=True, loops=2, max_tokens=2)
    seed(s_ink, "i1", CORE, 1, depth=0, decode=True, loops=3, max_tokens=50)
    s_ink.add_request(request("iw", prompt=[1, 2, 3], max_tokens=4))
    b_ink = LoopBatchBuilder(s_ink, ReadyQueueView(s_ink, s_ink._collect_ready_work(False, 8)), 8)
    assert b_ink.packed_decode.enabled is False
    assert b_ink.packed_decode.defer_waiters is False
