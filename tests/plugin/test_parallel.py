from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.parallel import (
    DPStageCoordinator,
    DummyLoopStep,
    choose_op,
    dummy_for_idle_rank,
    validate_dp_parallel_config,
)


def _make_barrier_all_reduce(dp_size: int):
    """Simulate a blocking Gloo CPU SUM all-reduce across `dp_size` rank threads."""
    barrier_in = Barrier(dp_size)
    barrier_out = Barrier(dp_size)
    slots: list[torch.Tensor | None] = [None] * dp_size

    def make_fn(rank: int):
        def _all_reduce(buf: torch.Tensor) -> None:
            slots[rank] = buf.clone()
            barrier_in.wait(timeout=5.0)
            total = sum(t for t in slots if t is not None)
            assert isinstance(total, torch.Tensor)
            buf.copy_(total)
            barrier_out.wait(timeout=5.0)

        return _all_reduce

    return [make_fn(r) for r in range(dp_size)]


def test_choose_op_sums_rank_rows_and_retains_fixed_tie_break():
    assert choose_op([]) is None
    assert choose_op([(LoopOp.CORE, 0)]) is None
    assert choose_op([(LoopOp.CORE, 2), (LoopOp.CODA, 3), (LoopOp.CORE, 2)]) is LoopOp.CORE
    assert choose_op([(LoopOp.CODA, 3), (LoopOp.PRELUDE, 3)]) is LoopOp.PRELUDE


def test_idle_rank_uses_agreed_op_and_padded_rows():
    chosen = choose_op([(LoopOp.CORE, 32), (LoopOp.CODA, 4)])
    dummy = dummy_for_idle_rank(chosen, ready_rows=0, padded_rows=32)
    assert dummy == DummyLoopStep(LoopOp.CORE, 32)
    assert dummy_for_idle_rank(chosen, ready_rows=4, padded_rows=32) is None
    assert dummy_for_idle_rank(None, ready_rows=0, padded_rows=0) is None


@pytest.mark.parametrize("dp_size", [4, 8])
def test_dp_stage_coordinator_agreement_aging_and_pending_dummy(dp_size: int):
    """Verify multi-rank stage agreement, aged anti-starvation, idle dummy, and all-idle None."""
    fns = _make_barrier_all_reduce(dp_size)
    coords = [DPStageCoordinator(r, dp_size, all_reduce_fn=fns[r]) for r in range(dp_size)]

    # 1. Mixed proposals + idle ranks: highest total weight wins; ties break PRELUDE>CORE>CODA.
    proposals = [
        (LoopOp.PRELUDE, 2, None, 0),
        (LoopOp.CORE, 4, None, 0),
        (LoopOp.CODA, 3, None, 0),
    ] + [(None, 0, None, 0)] * (dp_size - 3)
    with ThreadPoolExecutor(max_workers=dp_size) as pool:
        results = list(
            pool.map(
                lambda args: args[0].negotiate_op(
                    args[1][0], args[1][1], aged_op=args[1][2], aged_weight=args[1][3]
                ),
                zip(coords, proposals, strict=True),
            )
        )
    assert results == [LoopOp.CORE] * dp_size

    # 2. Aged anti-starvation: 1 aged CODA rank preempts heavy unaged PRELUDE/CORE ranks.
    aged_proposals = [(LoopOp.CODA, 1, LoopOp.CODA, 1)] + [
        (LoopOp.PRELUDE, 32, None, 0) for _ in range(dp_size - 1)
    ]
    with ThreadPoolExecutor(max_workers=dp_size) as pool:
        results = list(
            pool.map(
                lambda args: args[0].negotiate_op(
                    args[1][0], args[1][1], aged_op=args[1][2], aged_weight=args[1][3]
                ),
                zip(coords, aged_proposals, strict=True),
            )
        )
    assert results == [LoopOp.CODA] * dp_size

    # 3. Pending dummy op handoff: rank 0 sets pending_dummy_op and consumes it without
    #    calling all_reduce a second time; double-setting raises RuntimeError.
    coords[0].set_pending_dummy_op(LoopOp.CORE)
    with pytest.raises(RuntimeError, match="already has pending dummy op"):
        coords[0].set_pending_dummy_op(LoopOp.CODA)
    assert coords[0].take_or_negotiate_dummy_op() is LoopOp.CORE
    assert coords[0].pending_dummy_op is None

    # 4. All idle ranks return None cleanly.
    with ThreadPoolExecutor(max_workers=dp_size) as pool:
        results = list(pool.map(lambda c: c.take_or_negotiate_dummy_op(), coords))
    assert results == [None] * dp_size


@pytest.mark.parametrize("dp_size", [4, 8])
@pytest.mark.parametrize("async_sched", [False, True])
def test_dp_glm54_scheduler_lockstep_cross_depth_idle_and_cancel(
    scheduler_factory, dp_size: int, async_sched: bool
):
    """Simulate a DP=4/8 DPEngineCoreProc loop with LoopScheduler/LoopAsyncScheduler.

    Verifies:
      - Every active step agrees on exactly ONE global LoopOp across all DP ranks
        (including idle 0-request ranks and stage-mismatched ranks running dummies).
      - Cross-rank CORE[0] + CORE[1] coexistence occurs in the same lockstep step.
      - Mid-flight request cancellation on one rank never deadlocks peer ranks.
      - All non-cancelled requests complete exact max_tokens with zero starvation.
    """
    pytest.importorskip("vllm")
    from tests.plugin._scheduler_helpers import aborted, complete, request

    text_cfg = SimpleNamespace(
        model_type="glm_loop_text",
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
        loop_swa_window=128,
        index_topk=2048,
    )
    fns = _make_barrier_all_reduce(dp_size)
    coords = [DPStageCoordinator(r, dp_size, all_reduce_fn=fns[r]) for r in range(dp_size)]

    schedulers = []
    for r in range(dp_size):
        s = scheduler_factory(
            text_config=text_cfg,
            sliding_window=128,
            max_num_batched_tokens=16,
            async_scheduling=async_sched,
        )
        s._dp_coordinator = coords[r]
        schedulers.append(s)

    # Stagger arrivals & leave the last rank completely idle throughout!
    # Rank 0 starts at step 0, Rank 1 arrives at step 1 (forcing CORE[0]/CORE[1] skew!),
    # Rank 2 arrives at step 2 with a long chunked prompt + one cancelled request.
    r0_req = request("r0-a", prompt=[1, 2, 3, 4], max_tokens=3)
    schedulers[0].add_request(r0_req)
    r1_req = request("r1-a", prompt=[5, 6, 7], max_tokens=3)
    r2_req = request("r2-long", prompt=list(range(1, 21)), max_tokens=2)
    r2_cancel = request("r2-cancel", prompt=[9, 10, 11], max_tokens=5)

    saw_cross_rank_core0_core1 = False
    saw_idle_dummy = False
    saw_mismatch_dummy = False
    steps_run = 0

    for step_idx in range(60):
        if step_idx == 1:
            schedulers[1].add_request(r1_req)
        if step_idx == 2:
            schedulers[2].add_request(r2_req)
            schedulers[2].add_request(r2_cancel)
        if step_idx == 6:
            schedulers[2].finish_requests(["r2-cancel"], aborted())

        any_unfinished = any(s.has_unfinished_requests() for s in schedulers)
        if not any_unfinished and step_idx > 2:
            break

        def _run_rank(r: int):
            s = schedulers[r]
            coord = coords[r]
            if s.has_requests() and (not async_sched or s.should_schedule()):
                out = s.schedule()
            else:
                out = None
            if out is not None and out.total_num_scheduled_tokens > 0:
                depths = {sp.depth for sp in out.spans}
                assert len(depths) == 1, f"rank {r} emitted mixed depths {depths}"
                return ("real", out.op, next(iter(depths)), out)
            # Mirrors DPEngineCoreProc calling execute_dummy_batch() when executed=False.
            was_pending = coord.pending_dummy_op is not None
            dummy_op = coord.take_or_negotiate_dummy_op()
            return ("mismatch_dummy" if was_pending else "idle_dummy", dummy_op, None, out)

        with ThreadPoolExecutor(max_workers=dp_size) as pool:
            step_results = list(pool.map(_run_rank, range(dp_size)))

        steps_run += 1
        ops = {res[1] for res in step_results}
        assert len(ops) == 1, f"DP stage divergence at step {step_idx}: {step_results}"
        agreed_op = next(iter(ops))
        if agreed_op is None:
            continue

        core_depths = {res[2] for res in step_results if res[0] == "real" and res[1] is LoopOp.CORE}
        if core_depths == {0, 1}:
            saw_cross_rank_core0_core1 = True
        if any(res[0] == "idle_dummy" for res in step_results):
            saw_idle_dummy = True
        if any(res[0] == "mismatch_dummy" for res in step_results):
            saw_mismatch_dummy = True

        # Acknowledge all real outputs for this lockstep step.
        for r, (kind, _op, _depth, out) in enumerate(step_results):
            if kind == "real" and out is not None:
                complete(schedulers[r], out, token=100 + step_idx)

    assert steps_run < 60, "DP lockstep loop failed to drain within 60 steps"
    assert not any(s.has_unfinished_requests() for s in schedulers)
    assert len(r0_req.output_token_ids) == 3
    assert len(r1_req.output_token_ids) == 3
    assert len(r2_req.output_token_ids) == 2
    assert saw_idle_dummy
    assert saw_cross_rank_core0_core1 or saw_mismatch_dummy
    assert all(c.pending_dummy_op is None for c in coords)


@pytest.mark.parametrize("case", ["agree", "local_veto", "peer_veto", "mode_mismatch", "all_veto"])
def test_coordinate_dp_graphs_intersects_inventories(monkeypatch: pytest.MonkeyPatch, case: str):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.worker import parallel_graph
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution
    from vllm_rlt.worker.parallel_graph import LoopDPCudaGraphProxy

    mode = CUDAGraphMode.FULL_AND_PIECEWISE
    inv_full = {(CUDAGraphMode.FULL, 2): {"sig"}, (CUDAGraphMode.PIECEWISE, 4): {"sig"}}
    inv_peer = (
        None
        if case in ("peer_veto", "all_veto")
        else (
            CUDAGraphMode.PIECEWISE if case == "mode_mismatch" else mode,
            {(CUDAGraphMode.FULL, 2): {"sig"}, (CUDAGraphMode.PIECEWISE, 4): {"sig"}},
        )
    )
    graphs = SimpleNamespace(
        mode=mode,
        warmed_up=True,
        full_decode_sizes=(2, 8),
        piecewise_sizes=(4, 16),
        sizes=frozenset({2, 4, 8, 16}),
        capture_inventory=lambda _layout: inv_full,
        get_padded_num_reqs=lambda n: next((s for s in graphs.full_decode_sizes if s >= n), None),
        padded_piecewise_size=lambda n: next((s for s in graphs.piecewise_sizes if s >= n), None),
    )
    runner = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=2))
    monkeypatch.setattr(
        parallel_graph, "_supports_dp_graphs", lambda _r: case not in ("local_veto", "all_veto")
    )
    monkeypatch.setattr(parallel_graph, "get_dp_group", lambda: SimpleNamespace(cpu_group="dp"))

    def _gather(out_list, local_obj, group=None):
        assert group == "dp"
        out_list[0] = local_obj
        out_list[1] = inv_peer

    monkeypatch.setattr(torch.distributed, "all_gather_object", _gather)
    layout = LoopLayout(2, True, True, False, supports_dp_stage_lockstep=True)
    ok = parallel_graph.coordinate_dp_graphs(runner, graphs, layout)  # type: ignore[arg-type]
    if case == "agree":
        assert ok is True
        assert graphs.full_decode_sizes == (2,)
        assert graphs.piecewise_sizes == (4,)
        assert graphs.sizes == frozenset({2, 4})
    elif case == "all_veto":
        assert ok is False
        assert graphs.full_decode_sizes == ()
        assert graphs.piecewise_sizes == ()
        assert graphs.sizes == frozenset()
    else:
        # Partial veto / mode mismatch must still install proxy fail-closed with empty sizes.
        assert ok is True
        assert graphs.full_decode_sizes == ()
        assert graphs.piecewise_sizes == ()
        assert graphs.sizes == frozenset()
        proxy = LoopDPCudaGraphProxy(runner, graphs)  # type: ignore[arg-type]
        step = LoopExecution(LoopOp.CORE, (), {}, {}, None)
        step.is_dp_dummy = True
        tok = loop_execution.set(step)
        try:
            assert proxy.dispatch(1, 2, 1).cg_mode is CUDAGraphMode.NONE
            assert proxy.dispatch(1, 4, None).cg_mode is CUDAGraphMode.NONE
        finally:
            loop_execution.reset(tok)

        # Even if a caller leaves cudagraph_mode_override unset on a prefill width
        # that originally existed in `sizes`, `_run_stage_op` must stay eager.
        import importlib.util

        if importlib.util.find_spec("vllm.models.glm_loop") is not None:
            from vllm_rlt.models.glm_loop.model import LoopGlmModel

            graphs.mode_for = lambda _step, _toks=None: CUDAGraphMode.PIECEWISE
            graphs.run = lambda *a, **kw: (_ for _ in ()).throw(
                AssertionError("unexpected graph run")
            )
            prefill_step = LoopExecution(LoopOp.PRELUDE, (), {}, {}, graphs)  # type: ignore[arg-type]
            dummy_model = object.__new__(LoopGlmModel)
            out, used_graph = dummy_model._run_stage_op(
                prefill_step,
                ("prelude_ids",),
                lambda s, _p: s,
                torch.zeros(1, 4, 2),
                torch.zeros(4, dtype=torch.long),
                stack_input_blocks=0,
                stack_output_blocks=1,
            )
            assert used_graph is False and out.shape == (1, 4, 2)


def test_dp_proxy_dispatch_consistent_on_1tok_prefill_tail_with_asymmetric_buckets(
    monkeypatch: pytest.MonkeyPatch,
):
    """P0-1 regression: 1-token prefill tail + dummy rank must agree across asymmetric buckets."""
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu import dp_utils as gpu_dp_utils

    from vllm_rlt.core.loop_types import LoopSpan
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution
    from vllm_rlt.worker.parallel_graph import LoopDPCudaGraphProxy

    class _AsymmetricGraphs:
        mode = CUDAGraphMode.FULL_AND_PIECEWISE
        warmed_up = True
        # Deliberately omit bucket 4 from FULL so PIECEWISE(3)->4 vs FULL(3)->8 would diverge
        # if Call #2 branched on rank-local span.prefill vs step.is_dp_dummy.
        full_decode_sizes = (1, 2, 8)
        piecewise_sizes = (1, 2, 4, 8)
        capture_stream = "dummy-stream"

        def get_padded_num_reqs(self, n: int) -> int | None:
            return next((s for s in self.full_decode_sizes if s >= n), None)

        def padded_piecewise_size(self, n: int) -> int | None:
            return next((s for s in self.piecewise_sizes if s >= n), None)

    fns = _make_barrier_all_reduce(2)
    proxies = [
        LoopDPCudaGraphProxy(SimpleNamespace(), _AsymmetricGraphs())  # type: ignore[arg-type]
        for _ in range(2)
    ]
    assert proxies[0].capture_stream == "dummy-stream"
    with pytest.raises(RuntimeError, match="cannot capture graphs"):
        proxies[0].capture()

    # Thread-local dp_group returning the matching barrier all-reduce for each rank.
    import threading

    rank_local = threading.local()

    class _FakeDPGroup:
        def cpu_all_reduce_(self, tensor: torch.Tensor) -> None:
            fns[rank_local.rank](tensor)

    monkeypatch.setattr(gpu_dp_utils, "get_dp_group", lambda: _FakeDPGroup())
    monkeypatch.setattr(gpu_dp_utils, "should_skip_dp_coordination", lambda: False)

    # Rank 0: 1-token chunked-prefill tail (`prefill=True`) + 2 decodes (`uniform_token_count=1`).
    step_r0 = LoopExecution(
        LoopOp.PRELUDE,
        (
            LoopSpan("prefill-tail", 2048, 1, 0, prefill=True),
            LoopSpan("dec-1", 10, 1, 0, prefill=False),
            LoopSpan("dec-2", 20, 1, 0, prefill=False),
        ),
        {},
        {},
        None,
    )
    # Rank 1: idle DP dummy (`is_dp_dummy=True`, `uniform_token_count=1`).
    step_r1 = LoopExecution(LoopOp.PRELUDE, (), {}, {}, None)
    step_r1.is_dp_dummy = True

    def _run_dispatch(rank: int):
        rank_local.rank = rank
        step = step_r0 if rank == 0 else step_r1
        tok = loop_execution.set(step)
        try:
            return gpu_dp_utils.dispatch_cg_and_sync_dp(
                proxies[rank],  # type: ignore[arg-type]
                num_reqs=3 if rank == 0 else 1,
                num_tokens=3 if rank == 0 else 1,
                uniform_token_count=1,
                dp_size=2,
                dp_rank=rank,
                max_query_len=1,
            )
        finally:
            loop_execution.reset(tok)

    with ThreadPoolExecutor(max_workers=2) as pool:
        (desc0, sync0), (desc1, sync1) = list(pool.map(_run_dispatch, (0, 1)))

    assert desc0.cg_mode is CUDAGraphMode.FULL
    assert desc1.cg_mode is CUDAGraphMode.FULL
    assert desc0.num_tokens == desc1.num_tokens == 8
    assert desc0.num_reqs == desc1.num_reqs == 8
    assert sync0 is not None and sync1 is not None
    assert sync0.num_tokens_across_dp.tolist() == [8, 8]
    assert sync1.num_tokens_across_dp.tolist() == [8, 8]


@pytest.mark.parametrize(
    "flag",
    [
        "enable_fault_tolerance",
        "enable_elastic_ep",
        "enable_dbo",
        "ubatch_size",
        "data_parallel_external_lb",
        "data_parallel_hybrid_lb",
        "prefill_context_parallel_size",
        "decode_context_parallel_size",
    ],
)
def test_validate_dp_parallel_config_rejects_unsupported_modes(flag: str):
    kwargs: dict[str, object] = {"data_parallel_size": 4, "enable_expert_parallel": True}
    validate_dp_parallel_config(SimpleNamespace(**kwargs))

    bad_val = 2 if flag.endswith("_size") else True
    with pytest.raises(ValueError, match="DP stage lockstep does not support"):
        validate_dp_parallel_config(SimpleNamespace(**kwargs, **{flag: bad_val}))

    # DP=1 is unaffected.
    validate_dp_parallel_config(SimpleNamespace(data_parallel_size=1, **{flag: bad_val}))


def test_dp_scheduler_finished_drain_skips_collective_and_pause_clears_pending_dummy(
    scheduler_factory,
):
    """P1-2/P1-3: finished_req_ids drain never enters DP collective; pause clears pending dummy."""
    pytest.importorskip("vllm")
    from vllm.v1.core.sched.interface import PauseState

    from tests.plugin._scheduler_helpers import aborted, complete, request

    text_cfg = SimpleNamespace(
        model_type="glm_loop_text",
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
        loop_swa_window=128,
        index_topk=2048,
    )
    all_reduce_calls = 0

    def _counting_all_reduce(_buf: torch.Tensor) -> None:
        nonlocal all_reduce_calls
        all_reduce_calls += 1

    coord = DPStageCoordinator(0, 4, all_reduce_fn=_counting_all_reduce)
    sched = scheduler_factory(text_config=text_cfg, sliding_window=128, max_num_batched_tokens=16)
    sched._dp_coordinator = coord

    # Schedule one PRELUDE step so the worker tracks "r-abort", then abort it.
    req = request("r-abort", prompt=[1, 2, 3], max_tokens=2)
    sched.add_request(req)
    first_out = sched.schedule()
    assert first_out.op is LoopOp.PRELUDE and first_out.total_num_scheduled_tokens == 3
    complete(sched, first_out, token=42)

    all_reduce_calls = 0
    sched.finish_requests(["r-abort"], aborted())
    out = sched.schedule()
    assert out.total_num_scheduled_tokens == 0
    assert "r-abort" in out.finished_req_ids
    assert all_reduce_calls == 0

    coord.set_pending_dummy_op(LoopOp.CORE)
    assert coord.pending_dummy_op is LoopOp.CORE
    sched.set_pause_state(PauseState.PAUSED_ALL)
    assert coord.pending_dummy_op is None
    coord.set_pending_dummy_op(LoopOp.CODA)
    sched.set_pause_state(PauseState.UNPAUSED)
    assert coord.pending_dummy_op is None


def test_loop_dp_cudagraph_proxy_dispatch_and_fail_closed():
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.core.loop_types import LoopSpan
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution
    from vllm_rlt.worker.parallel_graph import LoopDPCudaGraphProxy, check_graph_fallback

    class _FakeGraphs:
        mode = CUDAGraphMode.FULL_AND_PIECEWISE
        warmed_up = True
        full_decode_sizes = (1, 2, 4, 8)
        piecewise_sizes = (1, 2, 4, 8, 16)

        def get_padded_num_reqs(self, n: int) -> int | None:
            return next((s for s in self.full_decode_sizes if s >= n), None)

        def padded_piecewise_size(self, n: int) -> int | None:
            return next((s for s in self.piecewise_sizes if s >= n), None)

    proxy = LoopDPCudaGraphProxy(SimpleNamespace(), _FakeGraphs())  # type: ignore[arg-type]
    assert proxy.needs_capture() is False
    assert proxy.captured_token_counts() == [1, 2, 4, 8, 16]

    # Outside loop_execution: always NONE.
    desc_none = proxy.dispatch(2, 2, 1)
    assert desc_none.cg_mode is CUDAGraphMode.NONE

    # Uniform decode real batch -> FULL padded to 4.
    dec_spans = (
        LoopSpan("r1", 5, 1, 0, prefill=False),
        LoopSpan("r2", 7, 1, 0, prefill=False),
        LoopSpan("r3", 9, 1, 0, prefill=False),
    )
    step_dec = LoopExecution(LoopOp.CORE, dec_spans, {}, {}, None)
    tok = loop_execution.set(step_dec)
    try:
        desc_full = proxy.dispatch(3, 3, 1)
        assert desc_full.cg_mode is CUDAGraphMode.FULL
        assert desc_full.num_tokens == 4 and desc_full.num_reqs == 4
        # Synced mixed call (uniform_token_count=None) -> PIECEWISE padded to 16.
        desc_pw = proxy.dispatch(3, 12, None)
        assert desc_pw.cg_mode is CUDAGraphMode.PIECEWISE
        assert desc_pw.num_tokens == 16 and desc_pw.num_reqs is None
        # Overflow above max capture size -> NONE.
        desc_ov = proxy.dispatch(3, 32, None)
        assert desc_ov.cg_mode is CUDAGraphMode.NONE
    finally:
        loop_execution.reset(tok)

    # Idle DP dummy step with uniform_token_count=1 -> FULL.
    step_dummy = LoopExecution(LoopOp.CORE, (), {}, {}, None)
    step_dummy.is_dp_dummy = True
    tok = loop_execution.set(step_dummy)
    try:
        desc_d = proxy.dispatch(1, 1, 1)
        assert desc_d.cg_mode is CUDAGraphMode.FULL and desc_d.num_tokens == 1
        desc_d_pad = proxy.dispatch(1, 8, 1)
        assert desc_d_pad.cg_mode is CUDAGraphMode.FULL and desc_d_pad.num_tokens == 8
    finally:
        loop_execution.reset(tok)

    # check_graph_fallback must fail closed on DP > 1.
    step_dummy.cudagraph_mode_override = CUDAGraphMode.FULL
    step_dummy.num_tokens_after_padding = 8
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=1, data_parallel_size=4)
    )
    with pytest.raises(SystemExit, match="DP graph replay failed"):
        check_graph_fallback(cfg, step_dummy, "incompatible metadata")  # type: ignore[arg-type]


def test_dp_stage_proposal_core_fcfs_ignores_waiting_aging(scheduler_factory) -> None:
    """Under GLM-5.4 `_core_fcfs`, unadmitted WAITING prompts must not hijack DP aged voting."""
    pytest.importorskip("vllm")
    from tests.plugin._scheduler_helpers import complete, request

    text_cfg = SimpleNamespace(
        model_type="glm_loop_text",
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
        loop_swa_window=128,
        index_topk=2048,
    )
    sched = scheduler_factory(
        text_config=text_cfg,
        sliding_window=128,
        max_num_batched_tokens=16,
        max_num_seqs=8,
        max_model_len=64,
        num_kv_blocks=64,
    )
    assert sched._core_fcfs is True

    # Enqueue 3 multi-chunk prompts together at dispatch 0.
    for idx in range(3):
        req = request(f"w-{idx}", prompt=[1] * 32, max_tokens=2)
        req.arrival_time = float(idx)
        sched.add_request(req)

    # Advance w-0 through chunk 0 PRELUDE so it is RUNNING and ready for CORE[0],
    # while w-1 and w-2 remain WAITING with ready_since_dispatch=0.
    out0 = sched.schedule()
    assert out0.op is LoopOp.PRELUDE
    complete(sched, out0)

    # Simulate >= scheduler_aging_steps dispatches elapsed while w-1/w-2 wait.
    sched._num_dispatches = sched.options.scheduler_aging_steps + 2
    cap = sched._prefill_capacity()
    ready = sched._collect_ready_work(False, cap)
    pref_op, _pref_w, aged_op, aged_w = sched._dp_stage_proposal(ready, cap)

    # WAITING w-1/w-2 must NOT emit an aged PRELUDE vote preempting RUNNING w-0's CORE!
    assert aged_op is None and aged_w == 0
    assert pref_op is LoopOp.CORE


def test_glm54_dp1_prefer_running_core_drains_running_before_waiting_aging(
    scheduler_factory,
) -> None:
    """Under DP=1 GLM-5.4 (`prefer_running_core=True`), aged WAITING must not hijack CORE."""
    pytest.importorskip("vllm")
    from tests.plugin._scheduler_helpers import complete, request

    text_cfg = SimpleNamespace(
        model_type="glm_loop_text",
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
        loop_swa_window=128,
        index_topk=2048,
    )
    sched = scheduler_factory(
        text_config=text_cfg,
        sliding_window=128,
        max_num_batched_tokens=16,
        max_num_seqs=8,
        max_model_len=64,
        num_kv_blocks=64,
    )
    assert sched._core_fcfs is True

    for idx in range(3):
        req = request(f"dp1-{idx}", prompt=[1] * 32, max_tokens=2)
        req.arrival_time = float(idx)
        sched.add_request(req)

    # Admit dp1-0 chunk 0 via PRELUDE; dp1-1 and dp1-2 remain WAITING at ready_since_dispatch=0.
    out0 = sched.schedule()
    assert out0.op is LoopOp.PRELUDE
    complete(sched, out0)

    # Even past scheduler_aging_steps, DP=1 FCFS drains RUNNING dp1-0 CORE[0] instead of
    # aging-admitting WAITING dp1-1/dp1-2.
    sched._num_dispatches = sched.options.scheduler_aging_steps + 2
    out1 = sched.schedule()
    assert out1.op is LoopOp.CORE
    assert [sp.request_id for sp in out1.spans] == ["dp1-0"]


def test_dp_stage_lockstep_waiting_only_rank_progresses_and_stalled_aged_op_clears(
    scheduler_factory,
) -> None:
    """WAITING-only peer advances once RUNNING drains to PRELUDE; stalled aged op backs off."""
    pytest.importorskip("vllm")
    from tests.plugin._scheduler_helpers import complete, request

    text_cfg = SimpleNamespace(
        model_type="glm_loop_text",
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
        loop_swa_window=128,
        index_topk=2048,
    )
    fns = _make_barrier_all_reduce(2)
    coords = [DPStageCoordinator(r, 2, all_reduce_fn=fns[r]) for r in range(2)]
    s0 = scheduler_factory(
        text_config=text_cfg,
        sliding_window=128,
        max_num_batched_tokens=16,
        max_num_seqs=8,
        max_model_len=64,
        num_kv_blocks=64,
    )
    s1 = scheduler_factory(
        text_config=text_cfg,
        sliding_window=128,
        max_num_batched_tokens=16,
        max_num_seqs=8,
        max_model_len=64,
        num_kv_blocks=64,
    )
    s0._dp_coordinator = coords[0]
    s1._dp_coordinator = coords[1]

    def _step_pair():
        def _run_rank(idx: int):
            sched = s0 if idx == 0 else s1
            out = sched.schedule()
            if out.total_num_scheduled_tokens == 0:
                coords[idx].take_or_negotiate_dummy_op()
            return out

        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(_run_rank, 0)
            f1 = pool.submit(_run_rank, 1)
            return f0.result(), f1.result()

    # Rank 0 has 2 RUNNING requests (weight=2 after PRELUDE); Rank 1 has 1 WAITING prompt
    # (weight=1). Without `_core_fcfs` filtering WAITING out of aged votes, rank 1's aged
    # WAITING vote would preempt rank 0's weight-2 CORE/CODA; with the fix, rank 0 drains
    # CORE[0] -> CORE[1] -> CODA first and rank 1 immediately admits r1-0 at PRELUDE.
    s0.add_request(request("r0-0", prompt=[1] * 8, max_tokens=2))
    s0.add_request(request("r0-1", prompt=[3] * 8, max_tokens=2))
    out0_init, _ = _step_pair()
    assert out0_init.op is LoopOp.PRELUDE and len(out0_init.spans) == 2
    complete(s0, out0_init)

    s1.add_request(request("r1-0", prompt=[2] * 8, max_tokens=2))
    s1._num_dispatches = s1.options.scheduler_aging_steps + 2

    # 1. While rank 0 drains CORE[0] -> CORE[1] -> CODA (weight=2), rank 1's aged WAITING
    #    r1-0 (weight=1, no aged vote) must NOT preempt rank 0; once rank 0 reaches PRELUDE,
    #    rank 1 admits r1-0 immediately.
    ops_seen: list[LoopOp | None] = []
    r1_admitted = False
    for _ in range(6):
        o0, o1 = _step_pair()
        ops_seen.append(o0.op or o1.op)
        if o0.spans:
            complete(s0, o0)
        if o1.spans:
            r1_admitted = True
            complete(s1, o1)
            break
    assert ops_seen[:3] == [LoopOp.CORE, LoopOp.CORE, LoopOp.CODA]
    assert r1_admitted and ops_seen[3] is LoopOp.PRELUDE

    # 2. If a rank's aged RUNNING op fails local reservation (`_dp_stalled_aged_op` set),
    #    its next `_dp_stage_proposal` must back off that aged op so peers are not starved.
    s0._num_dispatches = s0.options.scheduler_aging_steps + 50
    cap = s0._prefill_capacity()
    ready = s0._collect_ready_work(False, cap)
    assert any(item.op in (LoopOp.CORE, LoopOp.PRELUDE) for item in ready)
    stalled_op = ready[0].op
    s0._dp_stalled_aged_op = stalled_op
    _pref_op, _pref_w, aged_op, aged_w = s0._dp_stage_proposal(ready, cap)
    assert aged_op is not stalled_op
    if aged_op is None:
        assert aged_w == 0


def test_dp_patch_skips_1ms_sleep_when_pending_dummy_op_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage-mismatched DP dummy steps must skip upstream `_process_engine_step`'s 1ms sleep."""
    pytest.importorskip("vllm")
    from vllm.v1.engine import core as engine_core_mod

    from vllm_rlt.compat.dp_patch import patch_dp_engine_core
    from vllm_rlt.core.scheduler import LoopScheduler

    patch_dp_engine_core()
    dp_cls = engine_core_mod.DPEngineCoreProc
    assert getattr(dp_cls, "_rlt_dp_patched", False) is True

    sleeps: list[float] = []
    monkeypatch.setattr(engine_core_mod.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(
        engine_core_mod,
        "get_watch_dog",
        lambda: SimpleNamespace(feed=lambda: None),
    )

    coord = DPStageCoordinator(0, 4, all_reduce_fn=lambda t: None)
    sched = object.__new__(LoopScheduler)
    sched._dp_coordinator = coord
    sched.has_requests = lambda: True  # type: ignore[method-assign]

    proc = object.__new__(dp_cls)
    proc.scheduler = sched
    proc.output_queue = SimpleNamespace(put_nowait=lambda item: None)
    proc.post_step = lambda executed: None

    # Case 1: stage-mismatched empty step sets pending_dummy_op -> MUST NOT sleep,
    # while `has_requests()` inside `step_fn` (e.g. `step_with_batch_queue`'s
    # `should_schedule()` check) MUST remain True.
    has_requests_inside_step: list[bool] = []

    def _step_mismatch():
        coord.set_pending_dummy_op(LoopOp.CORE)
        has_requests_inside_step.append(sched.has_requests())
        return None, False

    proc.step_fn = _step_mismatch
    assert proc._process_engine_step() is False
    assert has_requests_inside_step == [True]
    assert sleeps == []

    # Case 2: real empty step without pending_dummy_op -> preserves upstream 1ms yield.
    coord.take_or_negotiate_dummy_op()
    proc.step_fn = lambda: (None, False)
    assert proc._process_engine_step() is False
    assert sleeps == [0.001]
