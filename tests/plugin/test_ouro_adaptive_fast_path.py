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
            hf_text_config=SimpleNamespace(
                model_type="ouro", total_ut_steps=4, sliding_window=sliding_window
            )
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
    seed(s2, "a0", CORE, 1, depth=0, decode=True, prompt=[1, 2], max_tokens=4, threshold=0.5)
    assert [sp.request_id for sp in s2.schedule().spans] == ["a0"]
    b_req = request("b_held", prompt=[1, 2], max_tokens=4, threshold=0.5)
    b_req.arrival_time = 1.0
    c_req = request("c_fixed", prompt=[1, 2], max_tokens=4)
    c_req.arrival_time = 2.0
    s2.add_request(b_req)
    s2.add_request(c_req)
    checked_ids: list[str] = []
    orig_hold_filter = s2._ready_work_hold_filter

    def _trace_hold_filter(prefill_capacity=0):
        fn = orig_hold_filter(prefill_capacity)
        if fn is None:
            return None

        def _wrapped(state, work, prefill, next_waiter):
            checked_ids.append(state.request.request_id)
            return fn(state, work, prefill, next_waiter)

        return _wrapped

    s2._ready_work_hold_filter = _trace_hold_filter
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
    assert sp._in_flight_adaptive_context() == (True, 2, False)
    sp.add_request(request("p3_wait", prompt=[1, 2], max_tokens=4, threshold=0.5, priority=3))
    assert sp.should_schedule() is False
    sp.add_request(request("p1_high", prompt=[1, 2], max_tokens=4, threshold=0.5, priority=1))
    assert sp.should_schedule() is True
    assert [r.request_id for r in sp.schedule().spans] == ["p1_high"]


def test_ouro_async_scheduler_overlaps_non_mergeable_prefill_on_mixed_depth_decode(
    batch_scheduler_factory,
):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    # 1. Same-depth in-flight adaptive decode preserves lockstep: peer adaptive prefill stays held.
    s_same = batch_scheduler_factory(ouro=True, slots=8, tokens=16, async_scheduling=True)
    s_same._coalesce_adaptive_batches = True
    s_same._packed_cross_depth_decode = True
    seed(s_same, "a0", CORE, 1, depth=0, decode=True, prompt=[1, 2], max_tokens=20, threshold=0.8)
    seed(s_same, "a1", CORE, 1, depth=0, decode=True, prompt=[1, 2], max_tokens=20, threshold=0.8)
    out_same = s_same.schedule()
    assert {sp.request_id for sp in out_same.spans} == {"a0", "a1"}
    s_same.add_request(request("w_lock", prompt=[1, 2, 3, 4], max_tokens=20, threshold=0.8))
    assert s_same.should_schedule() is False

    # 2. Mixed-depth in-flight adaptive decode releases non-mergeable prefill work (both running
    #    prefill continuation and lone waiting prefill) into async slot 2, while still holding
    #    peer adaptive decode work.
    s = batch_scheduler_factory(ouro=True, slots=8, tokens=16, async_scheduling=True)
    s._coalesce_adaptive_batches = True
    s._packed_cross_depth_decode = True
    seed(s, "d0", CORE, 1, depth=0, decode=True, prompt=[1, 2], max_tokens=20, threshold=0.5)
    seed(s, "d1", CORE, 1, depth=1, decode=True, prompt=[1, 2], max_tokens=20, threshold=0.5)
    out_mix = s.schedule()
    assert {sp.request_id: sp.depth for sp in out_mix.spans} == {"d0": 0, "d1": 1}

    # Peer adaptive decode stays held to avoid splitting decode into half-batches.
    seed(s, "d_peer", CORE, 1, depth=2, decode=True, prompt=[1, 2], max_tokens=20, threshold=0.5)
    assert s.should_schedule() is False

    # Running adaptive prefill continuation overlaps immediately into async slot 2.
    seed(
        s,
        "p_run",
        CORE,
        4,
        depth=1,
        decode=False,
        prompt=[1, 2, 3, 4],
        max_tokens=20,
        threshold=0.5,
    )
    assert s.should_schedule() is True
    out_run_pref = s.schedule()
    assert [sp.request_id for sp in out_run_pref.spans] == ["p_run"]
    s.update_from_output(
        out_run_pref, LoopModelRunnerOutput(req_ids=["p_run"], sampled_token_ids=[[]])
    )
    s.finish_requests(["p_run"], aborted())

    # Lone waiting adaptive prefill (no slot finishing within horizon) overlaps immediately.
    s.add_request(request("w_lone", prompt=[1, 2, 3, 4], max_tokens=20, threshold=0.5))
    assert s.should_schedule() is True
    out_pref = s.schedule()
    assert [sp.request_id for sp in out_pref.spans] == ["w_lone"]
    assert all(sp.prefill for sp in out_pref.spans)

    # Cancel in-flight requests and drain outputs cleanly with zero KV leak.
    total_blocks = s._kv_cache_manager.block_pool.num_gpu_blocks - 1
    s.finish_requests(["d0", "d1", "d_peer", "w_lone"], aborted())
    s.update_from_output(
        out_mix, LoopModelRunnerOutput(req_ids=["d0", "d1"], sampled_token_ids=[[], []])
    )
    s.update_from_output(
        out_pref, LoopModelRunnerOutput(req_ids=["w_lone"], sampled_token_ids=[[]])
    )
    assert s._kv_cache_manager.block_pool.get_num_free_blocks() == total_blocks

    # 3. Mergeable waiting prefill stays held during mixed-depth decode when another slot is about
    #    to finish within num_loops, unless it reaches aging or full chunk size.
    s_merge = batch_scheduler_factory(ouro=True, slots=8, tokens=16, async_scheduling=True)
    s_merge._coalesce_adaptive_batches = True
    s_merge._packed_cross_depth_decode = True
    seed(s_merge, "d0", CORE, 1, depth=0, decode=True, prompt=[1, 2], max_tokens=2, threshold=0.5)
    seed(s_merge, "d1", CORE, 1, depth=1, decode=True, prompt=[1, 2], max_tokens=20, threshold=0.5)
    s_merge.schedule()
    s_merge.add_request(request("w_small", prompt=[1, 2, 3], max_tokens=20, threshold=0.5))
    # d0 has remaining_tokens=1, limit=4 -> 4 <= num_loops=4 -> mergeable -> stays held.
    assert s_merge.should_schedule() is False
    # Aging overrides hold so no waiter can starve.
    s_merge._request_states["w_small"].ready_since_dispatch = (
        s_merge._num_dispatches - s_merge.options.scheduler_aging_steps
    )
    assert s_merge.should_schedule() is True


@pytest.mark.parametrize(("policy", "released"), [("fcfs", "w31"), ("priority", "w0")])
def test_mixed_depth_hold_scans_backlog_once(
    batch_scheduler_factory, monkeypatch, policy, released
):
    from unittest.mock import Mock

    s = batch_scheduler_factory(ouro=True, slots=3, tokens=16, async_scheduling=True, policy=policy)
    s._coalesce_adaptive_batches = True
    s._packed_cross_depth_decode = True
    seed(s, "soon", CORE, depth=0, decode=True, max_tokens=2, threshold=0.5)
    seed(s, "long", CORE, depth=1, decode=True, max_tokens=20, threshold=0.5)
    s.schedule()
    # One open slot, one finishing decode. The first overflow prompt is four tokens.
    # FCFS can merge every small prompt. Under priority only w0 outranks the backlog.
    for i in range(32):
        req = request(
            f"w{i}", prompt=[1] * (14 if i == 31 else 4), threshold=0.5, priority=int(i > 0)
        )
        req.arrival_time = float(i)
        s.add_request(req)

    states = Mock(wraps=s._request_states)
    sort_key = Mock(wraps=s._waiter_sort_key)
    limits = Mock(wraps=s._decode_limits)
    monkeypatch.setattr(s, "_request_states", states)
    monkeypatch.setattr(s, "_waiter_sort_key", sort_key)
    monkeypatch.setattr(s, "_decode_limits", limits)
    ready = s._collect_ready_work(False, 16)
    assert [item.request_id for item in ready] == [released]
    assert sort_key.call_count == 32
    assert states.values.call_count <= 2  # Readiness plus at most one horizon scan.
    assert sum(call.args[0].request_id == released for call in limits.call_args_list) == 1


def test_ouro_vectorized_adaptive_exits_and_final_loop_early_return():
    pytest.importorskip("vllm")
    from vllm_rlt.models import ouro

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
    from vllm_rlt.models import ouro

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

    def _run_group(step, *args):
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
    from vllm_rlt.models import ouro_packed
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
