"""Focused CPU tests for Ouro adaptive fast path and shared KV view."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from tests.plugin._scheduler_helpers import CORE, aborted, request, seed
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution


def _make_config(
    *,
    backend="TRITON_ATTN",
    backend_per_kind=None,
    cache_dtype="auto",
    block_outermost=False,
    extensible=False,
    sliding_window=None,
    world_size=1,
    lora=False,
):
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    layout = SimpleNamespace(
        is_block_outermost=block_outermost, is_block_compact=not block_outermost
    )
    overrides = {k: getattr(AttentionBackendEnum, v) for k, v in (backend_per_kind or {}).items()}
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="OuroForCausalLM",
            hf_text_config=SimpleNamespace(
                model_type="ouro", total_ut_steps=4, sliding_window=sliding_window
            ),
        ),
        attention_config=SimpleNamespace(
            backend=getattr(AttentionBackendEnum, backend), backend_per_kind=overrides
        ),
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype,
            kv_cache_layout="LBNHC",
            enable_extensible_kv_cache=extensible,
            get_resolved_kv_cache_layout=lambda: layout,
        ),
        parallel_config=SimpleNamespace(
            world_size=world_size,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        kv_transfer_config=None,
        lora_config=object() if lora else None,
        speculative_config=None,
    )


def test_coalesce_adaptive_batches_gates_backend_dtype_layout_and_groups():
    pytest.importorskip("vllm")
    from vllm_rlt.config import coalesce_adaptive_batches

    assert coalesce_adaptive_batches(_make_config())
    assert coalesce_adaptive_batches(_make_config(cache_dtype="fp8_per_token_head"))
    assert not coalesce_adaptive_batches(_make_config(backend="FLASH_ATTN"))
    assert not coalesce_adaptive_batches(_make_config(cache_dtype="fp8"))
    assert not coalesce_adaptive_batches(_make_config(cache_dtype="fp8_e5m2"))
    assert not coalesce_adaptive_batches(_make_config(cache_dtype="nvfp4"))
    assert not coalesce_adaptive_batches(_make_config(block_outermost=True))
    assert not coalesce_adaptive_batches(_make_config(extensible=True))
    assert not coalesce_adaptive_batches(
        _make_config(), SimpleNamespace(kv_cache_groups=[object(), object()])
    )
    assert not coalesce_adaptive_batches(
        _make_config(),
        SimpleNamespace(kv_cache_groups=[SimpleNamespace(distinct_specs=(object(), object()))]),
    )
    assert not coalesce_adaptive_batches(
        _make_config(
            backend="TRITON_ATTN",
            backend_per_kind={"sliding_window": "FLASH_ATTN"},
            sliding_window=1024,
        )
    )
    assert coalesce_adaptive_batches(
        _make_config(
            backend="FLASH_ATTN",
            backend_per_kind={"sliding_window": "TRITON_ATTN"},
            sliding_window=1024,
        )
    )
    assert not coalesce_adaptive_batches(_make_config(world_size=2))
    assert not coalesce_adaptive_batches(_make_config(lora=True))


def test_ouro_async_scheduler_holds_peer_adaptive_but_runs_independent_work(
    batch_scheduler_factory,
):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    s = batch_scheduler_factory(ouro=True, slots=8, tokens=16, async_scheduling=True)
    s._coalesce_adaptive_batches = True
    # Hold filter applies when optimistic adaptive advance is disabled (e.g. trace_steps=True).
    s.trace_steps = True
    seed(s, "a0", CORE, 1, depth=0, decode=True, prompt=[1, 2], max_tokens=4, threshold=0.5)
    seed(s, "a1", CORE, 1, depth=0, decode=True, prompt=[1, 2], max_tokens=4, threshold=0.5)
    assert s.should_schedule() is True
    out = s.schedule()
    assert {sp.request_id for sp in out.spans} == {"a0", "a1"}

    # Peer adaptive work is held while the adaptive pass is in flight.
    s.add_request(request("a2", prompt=[1, 2], max_tokens=4, threshold=0.5))
    assert s.should_schedule() is False

    # Independent deterministic work immediately uses the free async slot.
    s.add_request(request("det", prompt=[1, 2], max_tokens=4))
    assert s.should_schedule() is True
    det_out = s.schedule()
    assert [sp.request_id for sp in det_out.spans] == ["det"]

    # Completing the adaptive pass re-enables peer adaptive scheduling.
    s.update_from_output(
        out, LoopModelRunnerOutput(req_ids=["a0", "a1"], sampled_token_ids=[[], []])
    )
    assert s.should_schedule() is True


def test_ouro_async_scheduler_continues_running_prefill_and_skips_held_head_for_slots(
    batch_scheduler_factory,
):
    from vllm.v1.request import RequestStatus

    # 1. Continuing a running adaptive request's prefill chunk (work is not None) is not held.
    s = batch_scheduler_factory(ouro=True, slots=4, tokens=16, async_scheduling=True)
    s._coalesce_adaptive_batches = True
    s.trace_steps = True
    seed(s, "a0", CORE, 1, depth=0, decode=True, prompt=[1, 2], max_tokens=4, threshold=0.5)
    out = s.schedule()
    assert [sp.request_id for sp in out.spans] == ["a0"]
    seed(s, "pf", CORE, 2, depth=1, decode=False, prompt=[1, 2, 3, 4], max_tokens=4, threshold=0.5)
    assert s.should_schedule() is True
    pf_out = s.schedule()
    assert [(sp.request_id, sp.depth, sp.prefill) for sp in pf_out.spans] == [("pf", 1, True)]

    # 2. With 1 free slot, held adaptive head B does not hide fixed-depth C behind it, and
    #    WAITING/PREEMPTED requests are not checked a second time after _iter_schedulable_requests.
    s2 = batch_scheduler_factory(ouro=True, slots=2, tokens=16, async_scheduling=True)
    s2._coalesce_adaptive_batches = True
    s2.trace_steps = True
    seed(s2, "a0", CORE, 1, depth=0, decode=True, prompt=[1, 2], max_tokens=4, threshold=0.5)
    assert [sp.request_id for sp in s2.schedule().spans] == ["a0"]
    b_req = request("b_held", prompt=[1, 2], max_tokens=4, threshold=0.5)
    b_req.arrival_time = 1.0
    c_req = request("c_fixed", prompt=[1, 2], max_tokens=4)
    c_req.arrival_time = 2.0
    s2.add_request(b_req)
    s2.add_request(c_req)
    checked_ids: list[str] = []
    orig_is_held = s2._is_held_adaptive

    def _trace_is_held(state, work, prefill, in_flight_prio):
        checked_ids.append(state.request.request_id)
        return orig_is_held(state, work, prefill, in_flight_prio)

    s2._is_held_adaptive = _trace_is_held
    # Read-only probe finds C without mutating ready_since_dispatch and checks C once.
    assert s2.should_schedule() is True
    assert checked_ids.count("c_fixed") == 1
    assert s2._request_states["c_fixed"].ready_since_dispatch is None
    checked_ids.clear()
    admitted = s2.schedule()
    assert checked_ids.count("c_fixed") == 1
    assert [sp.request_id for sp in admitted.spans] == ["c_fixed"]
    assert s2._request_states["b_held"].request.status == RequestStatus.WAITING

    # Running adaptive request starting a fresh decode entry (work is None) is still filtered.
    s_run = batch_scheduler_factory(ouro=True, slots=4, tokens=16, async_scheduling=True)
    s_run._coalesce_adaptive_batches = True
    s_run.trace_steps = True
    seed(s_run, "a0", CORE, 1, depth=0, decode=True, prompt=[1, 2], max_tokens=4, threshold=0.5)
    assert [sp.request_id for sp in s_run.schedule().spans] == ["a0"]
    run_dec = request("a_run_dec", prompt=[1, 2], max_tokens=4, threshold=0.5)
    s_run.add_request(run_dec)
    run_dec.append_output_token_ids(11)
    run_dec.num_computed_tokens = run_dec.num_prompt_tokens
    run_dec.status = RequestStatus.RUNNING
    assert s_run.should_schedule() is False

    # 3. Priority mode takes the minimum across in-flight adaptive spans.
    sp = batch_scheduler_factory(
        ouro=True, slots=4, tokens=16, async_scheduling=True, policy="priority"
    )
    sp._coalesce_adaptive_batches = True
    sp.trace_steps = True
    seed(
        sp,
        "p5",
        CORE,
        1,
        depth=0,
        decode=True,
        prompt=[1, 2],
        max_tokens=4,
        threshold=0.5,
        priority=5,
    )
    seed(
        sp,
        "p2",
        CORE,
        1,
        depth=0,
        decode=True,
        prompt=[1, 2],
        max_tokens=4,
        threshold=0.5,
        priority=2,
    )
    assert {r.request_id for r in sp.schedule().spans} == {"p5", "p2"}
    assert sp._in_flight_adaptive_priority() == (True, 2)
    sp.add_request(request("p3_wait", prompt=[1, 2], max_tokens=4, threshold=0.5, priority=3))
    assert sp.should_schedule() is False
    sp.add_request(request("p1_high", prompt=[1, 2], max_tokens=4, threshold=0.5, priority=1))
    assert sp.should_schedule() is True
    assert [r.request_id for r in sp.schedule().spans] == ["p1_high"]


def test_ouro_vectorized_adaptive_exits_and_final_loop_early_return():
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro import model as ouro

    hidden_size = 4

    class _FakeLayer:
        def __call__(self, positions, hidden_states, residual, depth):
            return hidden_states + (depth + 1) * 1.0, residual, hidden_states, hidden_states

    gate_calls = []

    def _gate(h):
        gate_calls.append(h.shape[0])
        return torch.zeros((h.shape[0], 1), dtype=h.dtype)

    model = ouro.LoopOuroForCausalLM.__new__(ouro.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=4, hidden_size=hidden_size)
    model.packed_decode = SimpleNamespace(try_same_depth_backfill=lambda *args: False)
    model.model = SimpleNamespace(
        embed_input_ids=lambda ids: (ids.float() + 1.0).unsqueeze(-1).expand(-1, hidden_size),
        layers=[_FakeLayer()],
        norm=lambda h, r: (h, r),
        early_exit_gate=_gate,
    )

    states: dict[str, dict[int, object]] = {}
    # Depth 0 with heterogeneous thresholds: r0 (thresh=0.4, min_loops=1) exits; r1 continues.
    s0 = LoopExecution(
        LoopOp.CORE,
        (
            LoopSpan("r0", 2, 1, 0, exit_threshold=0.4, min_loops=1),
            LoopSpan("r1", 2, 1, 0, exit_threshold=0.6, min_loops=1),
        ),
        states,
        {},
    )
    s0.ordered_spans = s0.spans
    ctx = loop_execution.set(s0)
    try:
        model._backfill = lambda *args, **kwargs: None
        model(torch.tensor([1, 2]), torch.tensor([2, 2]))
    finally:
        loop_execution.reset(ctx)
    assert s0.exit_depths == {"r0": 0}
    assert "r1" in states and "r0" not in states
    assert gate_calls == [2]

    # Depth 0 below min_loops=2: updates survival_probability and skips readback.
    s_min = LoopExecution(
        LoopOp.CORE,
        (LoopSpan("r_min", 2, 1, 0, exit_threshold=0.1, min_loops=2),),
        states,
        {},
    )
    s_min.ordered_spans = s_min.spans
    ctx = loop_execution.set(s_min)
    try:
        model(torch.tensor([1]), torch.tensor([2]))
    finally:
        loop_execution.reset(ctx)
    assert s_min.exit_depths == {}
    assert states["r_min"][2].survival_probability is not None
    assert torch.allclose(states["r_min"][2].survival_probability, torch.tensor(0.5))

    # Final loop (d=3, last_core=True): returns directly without running early_exit_gate or
    # populating exit_depths so single-group execution keeps the native async sampling receipt.
    s_last = LoopExecution(
        LoopOp.CORE,
        (LoopSpan("r1", 2, 1, 3, last_core=True, exit_threshold=0.6, min_loops=1),),
        states,
        {},
    )
    s_last.ordered_spans = s_last.spans
    ctx = loop_execution.set(s_last)
    try:
        model(torch.tensor([0]), torch.tensor([2]))
    finally:
        loop_execution.reset(ctx)
    assert s_last.exit_depths == {}
    assert gate_calls == [2, 1]


def test_ouro_final_loop_adaptive_preserves_native_async_receipt_and_commits(
    monkeypatch, batch_scheduler_factory
):
    from unittest.mock import MagicMock

    from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from tests.plugin._runner_helpers import _make_runner
    from vllm_rlt.models.ouro import model as ouro

    hidden_size = 4

    class _FakeLayer:
        def __call__(self, positions, hidden_states, residual, depth):
            return hidden_states + 1.0, residual, hidden_states, hidden_states

    model = ouro.LoopOuroForCausalLM.__new__(ouro.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=4, hidden_size=hidden_size)
    model.packed_decode = SimpleNamespace(try_same_depth_backfill=lambda *args: False)
    model.model = SimpleNamespace(
        embed_input_ids=lambda ids: ids.float().unsqueeze(-1).expand(-1, hidden_size),
        layers=[_FakeLayer()],
        norm=lambda h, r: (h, r),
        early_exit_gate=MagicMock(side_effect=AssertionError("final loop must not run gate")),
    )

    # Schedule a final-loop (depth=3, last_core=True) adaptive decode span.
    sched = batch_scheduler_factory(ouro=True, slots=4, tokens=16, async_scheduling=True)
    seed(sched, "r1", CORE, 1, depth=3, decode=True, prompt=[1, 2], max_tokens=4, threshold=0.6)
    plan = sched.schedule()
    assert len(plan.spans) == 1
    assert plan.spans[0].last_core and plan.spans[0].check_exit

    runner = _make_runner()
    runner.model = SimpleNamespace(
        rlt_loop_ops=True, rlt_core_samples=True, rlt_core_fast_path=True
    )
    runner._pending_loop_output = None
    runner._loop_states = {"r1": {plan.spans[0].token_start: ouro._OuroState(torch.zeros((1, 4)))}}
    runner._draft_states = {}
    runner._loop_cudagraph_manager = None
    runner._prefill_pipeline = runner._trace_steps = False

    def _run_group(step, *args, single_group):
        assert single_group
        step.ordered_spans = step.spans
        ctx = loop_execution.set(step)
        try:
            model(torch.tensor([0]), torch.tensor([plan.spans[0].token_start]))
        finally:
            loop_execution.reset(ctx)
        return None

    receipt = MagicMock(spec=AsyncModelRunnerOutput)
    native_out = ModelRunnerOutput(req_ids=["r1"], sampled_token_ids=[[77]])
    receipt.get_output.return_value = native_out
    monkeypatch.setattr(runner, "_execute_loop_group", _run_group)
    monkeypatch.setattr(GPUModelRunner, "sample_tokens", lambda self, grammar: receipt)

    runner.execute_model(plan)

    # Single-group final-loop adaptive batch must forward the native async receipt without waiting.
    assert runner.sample_tokens(None) is receipt
    receipt.get_output.assert_not_called()

    # Scheduler commits the token from the native receipt once it resolves.
    sched.update_from_output(plan, receipt.get_output())
    req = sched._request_states["r1"].request
    assert req.output_token_ids[-1] == 77
    assert req.num_computed_tokens == plan.spans[0].token_end


def test_shared_kv_cache_view_route_clamp(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import kv_cache_view

    launched = []

    class _FakeKernel:
        def __getitem__(self, grid):
            return lambda *args: launched.append(grid)

    monkeypatch.setattr(kv_cache_view, "_route_pages", _FakeKernel())
    view = kv_cache_view._PagedView(torch.zeros((8, 1, 4, 2)), (0, 4))

    @dataclass
    class _Meta:
        block_table: torch.Tensor
        slot_mapping: torch.Tensor

    entries = tuple(
        _Meta(
            block_table=torch.zeros((2, 3), dtype=torch.int32),
            slot_mapping=torch.zeros(6, dtype=torch.int64),
        )
        for _ in range(2)
    )
    routed = kv_cache_view.route_kv_pages(
        view, entries, torch.zeros(6, dtype=torch.long), torch.arange(3), 6, 1, padded=True
    )
    assert launched == [(2, 1)]
    assert routed.block_table.shape == (2, 3)
    assert routed.slot_mapping.tolist() == [-1] * 6


def test_backfill_kv_pages_supports_scalar_and_tensor_depths(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro import packed as ouro_packed
    from vllm_rlt.worker import kv_cache_view

    calls: list[tuple[tuple[int, ...], tuple[object, ...]]] = []

    class _FakeKernel:
        def __getitem__(self, grid):
            return lambda *args: calls.append((grid, args))

    monkeypatch.setattr(kv_cache_view, "_backfill_kv_pages", _FakeKernel())
    if not hasattr(kv_cache_view.triton, "next_power_of_2"):
        monkeypatch.setattr(
            kv_cache_view.triton,
            "next_power_of_2",
            lambda n: 1 << (n - 1).bit_length(),
            raising=False,
        )

    view = kv_cache_view._PagedView(torch.zeros((16, 2, 4, 8), dtype=torch.bfloat16), (0, 4, 8, 12))
    layer_ptrs = torch.tensor([100, 200, 300], dtype=torch.int64)
    base_slots = torch.tensor([0, 1, 2], dtype=torch.int64)
    exited = torch.tensor([True, False, True], dtype=torch.bool)

    # 1. Scalar depth selects constexpr scalar path with grid row count = exited.numel().
    kv_cache_view.backfill_kv_pages(layer_ptrs, view, base_slots, 1, exited)
    assert len(calls) == 1
    grid_s, args_s = calls[0]
    assert grid_s == (3, 3, 2)
    assert args_s[2] == 1 and isinstance(args_s[2], int)
    assert args_s[-1] is True

    # 2. Per-row tensor depths retains the tensor path for mixed-depth decode (#263).
    row_depths = torch.tensor([0, 2, 1], dtype=torch.long)
    kv_cache_view.backfill_kv_pages(layer_ptrs, view, base_slots, row_depths, exited)
    assert len(calls) == 2
    grid_t, args_t = calls[1]
    assert grid_t == (3, 3, 2)
    assert args_t[2] is row_depths
    assert args_t[-1] is False

    # 3. try_same_depth_backfill passes scalar depth directly without torch.full().
    packed = ouro_packed.OuroPackedDecode.__new__(ouro_packed.OuroPackedDecode)
    packed._get_layers = lambda: (((view, ("l0",)),), layer_ptrs)
    monkeypatch.setattr(
        ouro_packed, "get_forward_context", lambda: SimpleNamespace(attn_metadata={})
    )
    monkeypatch.setattr(ouro_packed, "_shared_triton_slot_mapping", lambda layers, meta: base_slots)
    seen_depths: list[object] = []
    monkeypatch.setattr(
        ouro_packed,
        "backfill_kv_pages",
        lambda ptrs, vw, slots, dep, ex: seen_depths.append((dep, ex.tolist())),
    )
    assert packed.try_same_depth_backfill(2, [True, False], [1, 1]) is True
    assert seen_depths == [(2, [True, False, False])]
    assert isinstance(seen_depths[0][0], int)


def test_ouro_async_optimistic_adaptive_advance_supersede_and_lookahead(batch_scheduler_factory):
    from vllm.v1.outputs import ModelRunnerOutput

    s = batch_scheduler_factory(ouro=True, slots=8, tokens=16, async_scheduling=True)
    s._packed_cross_depth_decode = True
    total_blocks = s._kv_cache_manager.block_pool.num_gpu_blocks - 1

    # 1. Pure 1-token adaptive decode advances optimistically (d=0 -> d=1); both passes
    #    require GPU masking, and d=0 exit supersedes d=1 and defers release until d=1 drains.
    seed(s, "a0", CORE, 1, depth=0, decode=True, prompt=[1, 2], max_tokens=2, threshold=0.5)
    out0, out1 = s.schedule(), s.schedule()
    assert out0.requires_async_masking is True and out1.requires_async_masking is True
    assert [(sp.request_id, sp.depth) for sp in out1.spans] == [("a0", 1)]
    res0 = s.update_from_output(out0, ModelRunnerOutput(req_ids=["a0"], sampled_token_ids=[[99]]))
    assert res0[0].outputs[0].new_token_ids == [99] and "a0" in s._request_states
    assert s._submissions_by_output_id[id(out1)][0].superseded is True
    s.update_from_output(out1, ModelRunnerOutput(req_ids=["a0"], sampled_token_ids=[[]]))
    assert "a0" not in s._request_states
    assert s._kv_cache_manager.block_pool.get_num_free_blocks() == total_blocks

    # 2. Early exit at d=2 with unconfirmed last_core d=3 in flight keeps masking required on d=3,
    #    blocks lookahead while unconfirmed, resolves placeholders (1 -> 0), and supersedes d=3.
    seed(s, "b0", CORE, 1, depth=2, decode=True, prompt=[1, 2], max_tokens=5, threshold=0.5)
    b_d2, b_d3 = s.schedule(), s.schedule()
    assert b_d2.requires_async_masking is True and b_d3.requires_async_masking is True
    assert b_d3.spans[0].last_core is True
    assert s._request_states["b0"].request.num_output_placeholders == 1
    assert s._get_pending_span_for_lookahead(s._request_states["b0"]) is None
    s.update_from_output(b_d2, ModelRunnerOutput(req_ids=["b0"], sampled_token_ids=[[77]]))
    assert s._request_states["b0"].request.num_output_placeholders == 0
    assert s._submissions_by_output_id[id(b_d3)][0].superseded is True
    s.update_from_output(b_d3, ModelRunnerOutput(req_ids=["b0"], sampled_token_ids=[[]]))
    s.finish_requests(["b0"], aborted())

    # 3. Confirmed non-exit at d=2 unlocks cross-token lookahead while d=3 is in flight.
    seed(s, "c0", CORE, 1, depth=2, decode=True, prompt=[1, 2], max_tokens=5, threshold=0.5)
    c_d2, c_d3 = s.schedule(), s.schedule()
    s.update_from_output(c_d2, ModelRunnerOutput(req_ids=["c0"], sampled_token_ids=[[]]))
    c_next = s.schedule()
    assert [(sp.request_id, sp.token_start, sp.depth) for sp in c_next.spans] == [("c0", 3, 0)]
    s.finish_requests(["c0"], aborted())
    s.update_from_output(c_d3, ModelRunnerOutput(req_ids=["c0"], sampled_token_ids=[[55]]))
    s.update_from_output(c_next, ModelRunnerOutput(req_ids=["c0"], sampled_token_ids=[[]]))
    assert s._kv_cache_manager.block_pool.get_num_free_blocks() == total_blocks


def test_ouro_optimistic_adaptive_decode_isolated_from_prefill(batch_scheduler_factory):
    from vllm.v1.outputs import ModelRunnerOutput

    from vllm_rlt.core.scheduling_policy import ScheduleOp

    # 1. Unconfirmed optimistic decode (d=1) stays out of same-depth prefill until confirmed.
    s = batch_scheduler_factory(ouro=True, slots=8, tokens=16, async_scheduling=True)
    s._packed_cross_depth_decode = True
    seed(s, "a0", CORE, 1, depth=0, decode=True, prompt=[1, 2], max_tokens=5, threshold=0.5)
    out0 = s.schedule()
    seed(s, "pf", CORE, 2, depth=1, prompt=[1, 2, 3, 4], max_tokens=5, threshold=0.5)
    out1 = s.schedule()
    assert [sp.request_id for sp in out1.spans] == ["pf"]
    s.finish_requests(["pf"], aborted())
    s.update_from_output(out1, ModelRunnerOutput(req_ids=["pf"], sampled_token_ids=[[]]))
    s.update_from_output(out0, ModelRunnerOutput(req_ids=["a0"], sampled_token_ids=[[]]))
    seed(s, "pf2", CORE, 2, depth=1, prompt=[1, 2, 3, 4], max_tokens=5, threshold=0.5)
    assert set(s.schedule().num_scheduled_tokens) == {"a0", "pf2"}

    # 2. AGING_SUBMIT on an aged unconfirmed optimistic decode strips same-depth prefill.
    s_age = batch_scheduler_factory(ouro=True, slots=8, tokens=16, async_scheduling=True)
    s_age._packed_cross_depth_decode = True
    seed(s_age, "a_aged", CORE, 1, depth=0, decode=True, prompt=[1, 2], max_tokens=5, threshold=0.5)
    s_age.schedule()
    s_age._num_dispatches = s_age.options.scheduler_aging_steps + 20
    next(iter(s_age._request_states["a_aged"].spans.values())).ready_since_dispatch = 1
    seed(s_age, "pf_d1", CORE, 2, depth=1, prompt=[1, 2, 3, 4], max_tokens=5, threshold=0.5)
    seed(s_age, "d_other", CORE, 1, depth=2, decode=True, max_tokens=5, threshold=0.5)
    out_age = s_age.schedule()
    assert s_age.last_selected_op is ScheduleOp.AGING_SUBMIT
    assert all(not sp.prefill for sp in out_age.spans) and "a_aged" in out_age.num_scheduled_tokens


def _make_ouro_block_scheduler(scheduler_config_factory, *, trace_steps: bool = False, **kwargs):
    from types import SimpleNamespace

    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_rlt.core.async_scheduler import LoopAsyncScheduler

    cfg, kv = scheduler_config_factory(
        async_scheduling=True,
        ouro=True,
        speculate=True,
        additional_config={"rlt_speculative_tokens": 2, "rlt_trace_steps": trace_steps},
        **kwargs,
    )
    cfg.parallel_config.world_size = 1
    cfg.attention_config = SimpleNamespace(
        backend=AttentionBackendEnum.TRITON_ATTN, backend_per_kind={}
    )
    return LoopAsyncScheduler(cfg, kv, None, 4, 4)


def test_ouro_mixed_adaptive_and_block_decode_waits_for_exit(scheduler_config_factory):
    from tests.plugin._scheduler_helpers import complete, request

    s = _make_ouro_block_scheduler(scheduler_config_factory)
    s.add_request(request("A", threshold=0.0, max_tokens=8))
    s.add_request(request("B", loops=4, max_tokens=8))
    for _ in range(4):
        complete(s, s.schedule())

    first = s.schedule()
    assert any(x.request_id == "A" and x.check_exit for x in first.spans)
    assert any(x.request_id == "B" and x.propose_draft for x in first.spans)
    assert not first.requires_async_masking
    # Before the mixed batch's receipt arrives, A must wait rather than advance to CORE[1].
    assert all(x.request_id != "A" for x in s.schedule().spans)


def test_ouro_optimistic_masking_tracing_confirmed_and_kv_block_fallback(
    scheduler_config_factory, monkeypatch
):
    from tests.plugin._scheduler_helpers import complete, request
    from vllm_rlt.core import scheduler as scheduler_mod

    # 1. Confirmed final pass (no unconfirmed predecessor) does not require async masking.
    s_conf = _make_ouro_block_scheduler(scheduler_config_factory)
    s_conf.add_request(request("C", threshold=0.5, max_tokens=8))
    for _ in range(7):
        complete(s_conf, s_conf.schedule())
    c_last = s_conf.schedule()
    assert c_last.spans[0].depth == 3 and c_last.spans[0].last_core
    assert c_last.requires_async_masking is False

    # 2. Tracing disables optimistic advancement and leaves requires_async_masking False.
    s_trace = _make_ouro_block_scheduler(scheduler_config_factory, trace_steps=True)
    s_trace.add_request(request("T", threshold=0.5, max_tokens=8))
    for _ in range(4):
        complete(s_trace, s_trace.schedule())
    t0 = s_trace.schedule()
    assert not t0.requires_async_masking
    assert not s_trace.schedule().spans

    # 3. When KV pressure drops B's speculative block to a 1-token ordinary decode, B stays
    #    in the batch and A keeps optimistic advancement + masking.
    s_kv = _make_ouro_block_scheduler(scheduler_config_factory)
    s_kv.add_request(request("A", threshold=0.5, max_tokens=8))
    s_kv.add_request(request("B", loops=4, max_tokens=8))
    for _ in range(4):
        complete(s_kv, s_kv.schedule())
    real_reserve_slots = scheduler_mod.reserve_slots

    def drop_block_reserve(kv, req, tokens, *args, **kwargs):
        if req.request_id == "B" and tokens > 1:
            return None
        return real_reserve_slots(kv, req, tokens, *args, **kwargs)

    monkeypatch.setattr(scheduler_mod, "reserve_slots", drop_block_reserve)
    kv_d0 = s_kv.schedule()
    assert kv_d0.num_scheduled_tokens == {"A": 1, "B": 1}
    assert all(sp.block_start is None and not sp.propose_draft for sp in kv_d0.spans)
    assert kv_d0.requires_async_masking is True
    kv_d1 = s_kv.schedule()
    assert any(sp.request_id == "A" and sp.depth == 1 for sp in kv_d1.spans)
    assert kv_d1.requires_async_masking is True


@pytest.mark.parametrize("via_fast_path", [True, False], ids=["fast_path", "builder"])
def test_ouro_optimistic_adaptive_isolated_from_multi_token_decode(
    batch_scheduler_factory, via_fast_path
):
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import RequestStatus

    from tests.plugin._scheduler_helpers import request
    from vllm_rlt.core.scheduling_policy import ScheduleOp

    def seed_recompute_decode(name: str, depth: int) -> None:
        req = request(name, prompt=[1, 2], max_tokens=5, loops=4)
        req.append_output_token_ids([11, 12])
        req.num_computed_tokens = req.num_prompt_tokens
        req.status = RequestStatus.RUNNING
        s.add_request(req)
        state = s._request_states[name]
        work = s._reserve_span(state, 2, [], allow_preemption=False)
        assert work is not None and not work.prefill and work.token_count == 2
        work.next_op = CORE
        work.next_depth = depth
        work.completed_depth = depth - 1

    s = batch_scheduler_factory(
        ouro=True, slots=8, tokens=16, async_scheduling=True, policy="priority"
    )
    s._packed_cross_depth_decode = True
    # Seed an unconfirmed optimistic adaptive decode at d=1 (d=0 in flight).
    seed(s, "a0", CORE, 1, depth=0, decode=True, prompt=[1, 2], max_tokens=5, threshold=0.5)
    out0 = s.schedule()
    assert out0.requires_async_masking is True
    # Seed a preempted-recompute multi-token decode (prefill=False, token_count=2) at d=1.
    seed_recompute_decode("b_multi", depth=1)
    if not via_fast_path:
        # Add a waiting request so select_fast_path_op returns None and _core_packs runs.
        s.add_request(request("waiter", prompt=[1, 2, 3], max_tokens=5, priority=10))

    out1 = s.schedule()
    # Unconfirmed a0 must not share a batch with multi-token decode b_multi.
    assert set(out1.num_scheduled_tokens) == {"b_multi"}
    assert out1.requires_async_masking is False

    # Aging an unconfirmed optimistic decode strips the multi-token decode and keeps masking.
    s._num_dispatches = s.options.scheduler_aging_steps + 20
    next(iter(s._request_states["a0"].spans.values())).ready_since_dispatch = 1
    seed_recompute_decode("b_multi2", depth=1)
    out_age = s.schedule()
    assert s.last_selected_op is ScheduleOp.AGING_SUBMIT
    assert out_age.num_scheduled_tokens == {"a0": 1}
    assert out_age.requires_async_masking is True

    # Once a0's predecessor confirms, confirmed adaptive decode can batch with multi-token decode.
    s.finish_requests(["b_multi2", *(("waiter",) if not via_fast_path else ())], aborted())
    s.update_from_output(out0, ModelRunnerOutput(req_ids=["a0"], sampled_token_ids=[[]]))
    s.update_from_output(out_age, ModelRunnerOutput(req_ids=["a0"], sampled_token_ids=[[]]))
    out_confirmed = s.schedule()
    assert set(out_confirmed.num_scheduled_tokens) == {"a0", "b_multi"}
    assert out_confirmed.requires_async_masking is False
