from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_rlt.core.loop_types import LoopLayout, LoopOp
from vllm_rlt.parallel import (
    DPStageCoordinator,
    DummyLoopStep,
    choose_op,
    dummy_for_idle_rank,
    validate_parallel_config,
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
            architecture="GlmLoopForConditionalGeneration",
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


@pytest.mark.parametrize(
    "case", ["agree", "empty_intersection", "local_veto", "peer_veto", "mode_mismatch", "all_veto"]
)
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
            {}
            if case == "empty_intersection"
            else {(CUDAGraphMode.FULL, 2): {"sig"}, (CUDAGraphMode.PIECEWISE, 4): {"sig"}},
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
        parallel_graph,
        "_supports_dp_graphs",
        lambda _r, _l=None: case not in ("local_veto", "all_veto"),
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
            dummy_model._step_cache = None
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


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "no_lockstep",
        "tp2",
        "pp2",
        "kv_transfer",
        "lora",
        "speculative",
        "self_speculation",
        "fast_prefill",
        "input_layout",
        "padding",
    ],
)
def test_dp_graph_eligibility_shares_common_rules(case: str) -> None:
    pytest.importorskip("vllm")
    from vllm_rlt.worker.parallel_graph import _supports_dp_graphs

    parallel = SimpleNamespace(
        data_parallel_size=4, tensor_parallel_size=1, pipeline_parallel_size=1
    )
    vllm_config = SimpleNamespace(
        parallel_config=parallel,
        kv_transfer_config=None,
        lora_config=None,
        speculative_config=None,
        additional_config={},
    )
    runner = SimpleNamespace(
        vllm_config=vllm_config,
        fast_prefill=None,
        model_state=SimpleNamespace(supports_graph_padding=lambda _r: case != "padding"),
        _supports_input_layout=lambda _s: case != "input_layout",
    )
    layout = LoopLayout(2, True, True, False, supports_dp_stage_lockstep=(case != "no_lockstep"))
    if case == "tp2":
        parallel.tensor_parallel_size = 2
    elif case == "pp2":
        parallel.pipeline_parallel_size = 2
    elif case == "kv_transfer":
        vllm_config.kv_transfer_config = object()
    elif case == "lora":
        vllm_config.lora_config = object()
    elif case == "speculative":
        vllm_config.speculative_config = object()
    elif case == "self_speculation":
        vllm_config.additional_config = {"rlt_self_speculation": True}
    elif case == "fast_prefill":
        runner.fast_prefill = object()
    assert _supports_dp_graphs(runner, layout) is (case == "ok")  # type: ignore[arg-type]


def test_dp_graph_padding_inherits_synced_descriptor_when_rows_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under DP graph padding, `_prepare_input_layout` inherits synced DP mode when rows=None."""
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.core.loop_types import LoopSpan
    from vllm_rlt.worker.input_batch import LoopInputBuilder
    from vllm_rlt.worker.loop_execution import LoopExecution

    builder = LoopInputBuilder()
    builder.dp_graph_padding = True
    monkeypatch.setattr(builder, "_resolve_input_rows", lambda *a, **kw: (None, None))

    runner = SimpleNamespace(
        dp_size=8,
        parallel_config=SimpleNamespace(tensor_parallel_size=1, data_parallel_size=8),
        kv_connector=None,
        _loop_cudagraph_manager=object(),
    )
    span = LoopSpan("req-tail", 2048, 1, 0, prefill=True)
    step = LoopExecution(LoopOp.PRELUDE, (span,), {}, {}, None)
    synced_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=8,
        num_reqs=8,
        uniform_token_count=1,
        max_query_len=1,
    )

    out_desc, rows, ordered = builder._prepare_input_layout(
        runner,  # type: ignore[arg-type]
        step,
        SimpleNamespace(num_tokens=1, has_prefill=True),  # type: ignore[arg-type]
        synced_desc,
        0,
    )
    assert out_desc == synced_desc
    assert rows is None and ordered is None
    assert step.cudagraph_mode_override is CUDAGraphMode.FULL
    assert step.is_uniform_decode is True
    assert step.num_tokens_after_padding == 8

    # Synced NONE keeps num_tokens_after_padding unset while still preserving the descriptor.
    step_none = LoopExecution(LoopOp.PRELUDE, (span,), {}, {}, None)
    none_desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, num_tokens=5, num_reqs=1)
    out_none, rows_none, ordered_none = builder._prepare_input_layout(
        runner,  # type: ignore[arg-type]
        step_none,
        SimpleNamespace(num_tokens=5, has_prefill=True),  # type: ignore[arg-type]
        none_desc,
        0,
    )
    assert out_none == none_desc and rows_none is None and ordered_none is None
    assert step_none.cudagraph_mode_override is CUDAGraphMode.NONE
    assert step_none.is_uniform_decode is False
    assert step_none.num_tokens_after_padding is None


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
        "tensor_parallel_size",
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
def test_validate_parallel_config_rules(flag: str):
    pytest.importorskip("vllm")
    from vllm.config import ParallelConfig

    dp_layout = LoopLayout(2, True, True, False, supports_dp_stage_lockstep=True)
    non_dp_layout = LoopLayout(2, True, True, False, supports_dp_stage_lockstep=False)

    # PP>1 is rejected before the DP=1 return for both DP=1 (incl. TP-only) and DP>1.
    for pp_cfg in (
        ParallelConfig(pipeline_parallel_size=2),
        ParallelConfig(pipeline_parallel_size=2, tensor_parallel_size=2),
        ParallelConfig(pipeline_parallel_size=2, data_parallel_size=2),
    ):
        with pytest.raises(ValueError, match="pipeline_parallel_size=2"):
            validate_parallel_config(pp_cfg, dp_layout)

    # TP-only configurations (DP=1, PP=1) work regardless of DP stage lockstep support.
    tp_only = ParallelConfig(tensor_parallel_size=4, data_parallel_size=1, pipeline_parallel_size=1)
    validate_parallel_config(tp_only, non_dp_layout)
    validate_parallel_config(tp_only, dp_layout)

    # Valid DP>1 configuration on a DP-capable layout passes; non-DP layout fails with real reason.
    valid_dp = ParallelConfig(data_parallel_size=4, enable_expert_parallel=True)
    validate_parallel_config(valid_dp, dp_layout)
    with pytest.raises(ValueError, match="data_parallel_size=4.*this model layout"):
        validate_parallel_config(valid_dp, non_dp_layout)

    # Every DP-incompatible flag (including TP>1) is rejected on DP>1 and ignored on DP=1.
    bad_val: object = 2 if flag.endswith("_size") else True
    bad_dp = ParallelConfig(data_parallel_size=4, enable_expert_parallel=True)
    assert hasattr(bad_dp, flag)
    setattr(bad_dp, flag, bad_val)
    with pytest.raises(ValueError, match=f"data_parallel_size=4.*{flag}"):
        validate_parallel_config(bad_dp, dp_layout)

    dp1_cfg = ParallelConfig(data_parallel_size=1)
    setattr(dp1_cfg, flag, bad_val)
    validate_parallel_config(dp1_cfg, non_dp_layout)


def test_scheduler_and_worker_reuse_validate_parallel_config(scheduler_config_factory):
    pytest.importorskip("vllm")
    from vllm.config import ParallelConfig
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.core.loop_types import register_loop_layout
    from vllm_rlt.core.scheduler import LoopScheduler
    from vllm_rlt.worker.model_runner import LoopModelRunner, create_loop_model_runner

    register_loop_layout(
        "FakeDPLoopForCausalLM",
        lambda _cfg: LoopLayout(2, True, True, False, supports_dp_stage_lockstep=True),
    )

    # Scheduler rejects PP>1 even with DP=1, non-DP layout with DP>1, and DP>1+TP>1.
    cfg, kv_cfg = scheduler_config_factory(ouro=True)
    cfg.parallel_config = ParallelConfig(pipeline_parallel_size=2)
    with pytest.raises(ValueError, match="pipeline_parallel_size=2"):
        LoopScheduler(cfg, kv_cfg, None, 4, None)  # type: ignore[arg-type]

    cfg.parallel_config = ParallelConfig(data_parallel_size=2)
    with pytest.raises(ValueError, match="data_parallel_size=2.*this model layout"):
        LoopScheduler(cfg, kv_cfg, None, 4, None)  # type: ignore[arg-type]

    cfg.model_config.architecture = "FakeDPLoopForCausalLM"
    cfg.parallel_config = ParallelConfig(data_parallel_size=2, tensor_parallel_size=2)
    with pytest.raises(ValueError, match="tensor_parallel_size=2"):
        LoopScheduler(cfg, kv_cfg, None, 4, None)  # type: ignore[arg-type]

    # Worker propagates layout errors, reuses validate_parallel_config, and keeps allow_dp check.
    def _worker(arch: str, parallel: ParallelConfig) -> Any:
        vllm_cfg = SimpleNamespace(
            model_config=SimpleNamespace(
                architecture=arch,
                hf_text_config=SimpleNamespace(model_type="ouro", total_ut_steps=4),
            ),
            compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
            parallel_config=parallel,
        )
        return SimpleNamespace(
            vllm_config=vllm_cfg,
            compilation_config=vllm_cfg.compilation_config,
            parallel_config=parallel,
            device=None,
        )

    with pytest.raises(ValueError, match="Unsupported RLT model architecture"):
        create_loop_model_runner(
            _worker("UnknownArchForCausalLM", ParallelConfig(data_parallel_size=2)),
            LoopModelRunner,
            allow_dp=True,
        )

    with pytest.raises(ValueError, match="pipeline_parallel_size=2"):
        create_loop_model_runner(
            _worker("FakeDPLoopForCausalLM", ParallelConfig(pipeline_parallel_size=2)),
            LoopModelRunner,
            allow_dp=True,
        )

    with pytest.raises(ValueError, match="LoopModelRunner does not support data_parallel_size=4"):
        create_loop_model_runner(
            _worker("FakeDPLoopForCausalLM", ParallelConfig(data_parallel_size=4)),
            LoopModelRunner,
            allow_dp=False,
        )

    def _fake_runner(worker_config: Any, _device: Any, _mode: Any) -> Any:
        return worker_config

    res = create_loop_model_runner(
        _worker("FakeDPLoopForCausalLM", ParallelConfig(data_parallel_size=4)),
        _fake_runner,  # type: ignore[arg-type]
        allow_dp=True,
    )
    assert res.parallel_config.data_parallel_size == 4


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
    sched = scheduler_factory(
        architecture="GlmLoopForConditionalGeneration",
        text_config=text_cfg,
        sliding_window=128,
        max_num_batched_tokens=16,
    )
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
    coord.mark_stalled_op(LoopOp.PRELUDE)
    coord.mark_stalled_op(LoopOp.CORE)
    assert coord.pending_dummy_op is LoopOp.CORE
    assert coord.stalled_ops == frozenset({LoopOp.PRELUDE, LoopOp.CORE})
    sched.set_pause_state(PauseState.PAUSED_ALL)
    assert coord.pending_dummy_op is None
    assert coord.stalled_ops == frozenset()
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
        architecture="GlmLoopForConditionalGeneration",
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
        architecture="GlmLoopForConditionalGeneration",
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
    fns = _make_barrier_all_reduce(2)
    coords = [DPStageCoordinator(r, 2, all_reduce_fn=fns[r]) for r in range(2)]
    s0 = scheduler_factory(
        architecture="GlmLoopForConditionalGeneration",
        text_config=text_cfg,
        sliding_window=128,
        max_num_batched_tokens=16,
        max_num_seqs=8,
        max_model_len=64,
        num_kv_blocks=64,
    )
    s1 = scheduler_factory(
        architecture="GlmLoopForConditionalGeneration",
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

    # 2. If a rank's op fails local reservation (recorded on coordinator),
    #    its next `_dp_stage_proposal` must back off that op for BOTH aged and preferred
    #    votes so peers or runnable CORE/CODA work are not starved, and finishing a
    #    request must clear the stalled set immediately.
    s0._num_dispatches = s0.options.scheduler_aging_steps + 50
    cap = s0._prefill_capacity()
    ready = s0._collect_ready_work(False, cap)
    assert any(item.op in (LoopOp.CORE, LoopOp.PRELUDE) for item in ready)
    stalled_op = ready[0].op
    coords[0].mark_stalled_op(stalled_op)
    pref_op, pref_w, aged_op, aged_w = s0._dp_stage_proposal(ready, cap)
    assert pref_op is not stalled_op
    assert aged_op is not stalled_op
    if pref_op is None:
        assert pref_w == 0
    if aged_op is None:
        assert aged_w == 0
    s0.finish_requests(["r0-1"], aborted())
    assert coords[0].stalled_ops == frozenset()


@pytest.mark.parametrize("async_scheduling", (False, True))
def test_dp_kv_pressure_avoids_prelude_refill_livelock(
    scheduler_factory, async_scheduling: bool
) -> None:
    """Tight KV with A ready for CORE[0] and B WAITING must drain A instead of livelocking."""
    pytest.importorskip("vllm")
    from collections import deque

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
    # block_size=4, 2 KV groups (full+SWA), num_kv_blocks=8 (7 usable after null block):
    # fits one 8-token req + decode (6 blocks), rejects a second 8-token prompt (4+4=8 > 7)
    # until the first finishes and releases KV.
    s0 = scheduler_factory(
        async_scheduling=async_scheduling,
        architecture="GlmLoopForConditionalGeneration",
        text_config=text_cfg,
        sliding_window=128,
        block_size=4,
        num_kv_blocks=8,
        max_num_batched_tokens=64,
        max_num_seqs=8,
        max_model_len=64,
    )
    s1 = scheduler_factory(
        async_scheduling=async_scheduling,
        architecture="GlmLoopForConditionalGeneration",
        text_config=text_cfg,
        sliding_window=128,
        block_size=4,
        num_kv_blocks=8,
        max_num_batched_tokens=64,
        max_num_seqs=8,
        max_model_len=64,
    )
    s0._dp_coordinator = coords[0]
    s1._dp_coordinator = coords[1]

    s0.add_request(request("req-a", prompt=[1] * 8, max_tokens=2))
    s0.add_request(request("req-b", prompt=[2] * 8, max_tokens=2))

    pending0: deque = deque()
    prelude_dummies = 0

    def _run_rank(idx: int):
        sched = s0 if idx == 0 else s1
        out = sched.schedule()
        dummy_op = None
        if out.total_num_scheduled_tokens == 0:
            dummy_op = coords[idx].take_or_negotiate_dummy_op()
        return out, dummy_op

    for _ in range(80):
        if not s0.has_requests() and not pending0:
            break
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(_run_rank, 0)
            f1 = pool.submit(_run_rank, 1)
            (o0, d0), (_o1, _d1) = f0.result(), f1.result()
        if d0 is LoopOp.PRELUDE:
            prelude_dummies += 1
        if o0.spans:
            if async_scheduling:
                pending0.append(o0)
                if len(pending0) >= 2:
                    complete(s0, pending0.popleft())
            else:
                complete(s0, o0)
        elif pending0:
            complete(s0, pending0.popleft())

    assert not s0.has_requests(), f"DP livelocked under KV pressure (dummies={prelude_dummies})"
    assert not pending0
    assert prelude_dummies <= 6


def test_dp_empty_negotiation_does_not_issue_second_collective(scheduler_factory) -> None:
    """All-zero negotiation (`chosen_op is None`) must not trigger a second collective on dummy."""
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
    reduce_counts = [0, 0]
    barrier_fns = _make_barrier_all_reduce(2)

    def _counting_fn(rank: int):
        def _fn(tensor: torch.Tensor) -> None:
            reduce_counts[rank] += 1
            barrier_fns[rank](tensor)

        return _fn

    coords = [DPStageCoordinator(r, 2, all_reduce_fn=_counting_fn(r)) for r in range(2)]
    s0 = scheduler_factory(
        architecture="GlmLoopForConditionalGeneration",
        text_config=text_cfg,
        sliding_window=128,
        block_size=4,
        num_kv_blocks=8,
        max_num_batched_tokens=64,
        max_num_seqs=8,
        max_model_len=64,
    )
    s1 = scheduler_factory(
        architecture="GlmLoopForConditionalGeneration",
        text_config=text_cfg,
        sliding_window=128,
        block_size=4,
        num_kv_blocks=8,
        max_num_batched_tokens=64,
        max_num_seqs=8,
        max_model_len=64,
    )
    s0._dp_coordinator = coords[0]
    s1._dp_coordinator = coords[1]

    # Rank 0 has a WAITING-only request whose PRELUDE is currently stalled -> eligible == [].
    # Rank 1 is completely idle. Both enter the single collective once, agree on None, and
    # Rank 0's subsequent execute_dummy_batch() must consume None without a second collective.
    s0.add_request(request("req-only", prompt=[1] * 8, max_tokens=1))
    coords[0].mark_stalled_op(LoopOp.PRELUDE)

    def _step_rank(idx: int):
        sched = s0 if idx == 0 else s1
        out = sched.schedule()
        dummy_op = None
        if out.total_num_scheduled_tokens == 0:
            dummy_op = coords[idx].take_or_negotiate_dummy_op()
        return out, dummy_op

    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(_step_rank, 0)
        f1 = pool.submit(_step_rank, 1)
        (o0, d0), (o1, d1) = f0.result(timeout=5.0), f1.result(timeout=5.0)

    assert o0.op is None and o1.op is None
    assert d0 is None and d1 is None
    assert reduce_counts == [1, 1]
    # Empty negotiation cleared stalled_ops so the very next step admits req-only cleanly.
    assert coords[0].stalled_ops == frozenset()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(_step_rank, 0)
        f1 = pool.submit(_step_rank, 1)
        (o0, _), (_, d1) = f0.result(timeout=5.0), f1.result(timeout=5.0)
    assert o0.op is LoopOp.PRELUDE and d1 is LoopOp.PRELUDE
    assert reduce_counts == [2, 2]
    complete(s0, o0)


def test_dp_continuous_arrivals_do_not_clear_stalled_prelude_into_dummy_storm(
    scheduler_factory,
) -> None:
    """New WAITING arrivals must not clear stalled PRELUDE while FCFS head cannot fit KV."""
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
        architecture="GlmLoopForConditionalGeneration",
        text_config=text_cfg,
        sliding_window=128,
        block_size=4,
        num_kv_blocks=8,
        max_num_batched_tokens=64,
        max_num_seqs=8,
        max_model_len=64,
    )
    s1 = scheduler_factory(
        architecture="GlmLoopForConditionalGeneration",
        text_config=text_cfg,
        sliding_window=128,
        block_size=4,
        num_kv_blocks=8,
        max_num_batched_tokens=64,
        max_num_seqs=8,
        max_model_len=64,
    )
    s0._dp_coordinator = coords[0]
    s1._dp_coordinator = coords[1]

    s0.add_request(request("req-a", prompt=[1] * 8, max_tokens=2))
    s0.add_request(request("req-b", prompt=[2] * 8, max_tokens=1))

    def _step():
        def _run(idx: int):
            sched = s0 if idx == 0 else s1
            out = sched.schedule()
            d = (
                coords[idx].take_or_negotiate_dummy_op()
                if out.total_num_scheduled_tokens == 0
                else None
            )
            return out, d

        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(_run, 0)
            f1 = pool.submit(_run, 1)
            return f0.result(timeout=5.0), f1.result(timeout=5.0)

    real_dispatches = 0
    prelude_dummies = 0
    for step_idx in range(16):
        if step_idx >= 1 and step_idx <= 4:
            s0.add_request(request(f"req-extra-{step_idx}", prompt=[3] * 8, max_tokens=1))
        (o0, d0), _ = _step()
        if o0.spans:
            real_dispatches += 1
            complete(s0, o0)
        elif d0 is LoopOp.PRELUDE:
            prelude_dummies += 1
        if not s0.has_request("req-a"):
            break

    assert not s0.has_request("req-a")
    assert real_dispatches >= 8
    assert prelude_dummies <= 3


def test_dp_patch_defers_idle_sleep_until_after_stage_vote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defer 1 ms idle sleep past DP stage voting on stage-mismatch and finishing ranks."""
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

    votes: list[list[int]] = []
    peer_vote_op: list[LoopOp | None] = [LoopOp.CORE]

    def _vote(buf: torch.Tensor) -> None:
        votes.append(buf.tolist())
        if peer_vote_op[0] is LoopOp.CORE:
            buf[4] += 2

    coord = DPStageCoordinator(0, 2, all_reduce_fn=_vote)
    has_unfinished = [True]
    has_finished = [False]

    def _has_requests() -> bool:
        return has_unfinished[0] or has_finished[0]

    sched = object.__new__(LoopScheduler)
    sched._dp_coordinator = coord
    sched.has_unfinished_requests = lambda: has_unfinished[0]  # type: ignore[method-assign]
    sched.has_finished_requests = lambda: has_finished[0]  # type: ignore[method-assign]
    sched.has_requests = _has_requests  # type: ignore[method-assign]

    rpc_calls: list[tuple[str, tuple[str, ...]]] = []
    proc = object.__new__(dp_cls)
    proc.scheduler = sched
    proc.output_queue = SimpleNamespace(put_nowait=lambda item: None)
    proc.post_step = lambda executed: None
    proc.engines_running = True
    proc.model_executor = SimpleNamespace(
        is_sleeping=False,
        collective_rpc=lambda method, args=(), **_kw: (rpc_calls.append((method, args)), None)[1],
    )

    # Case 1: stage-mismatched active rank keeps real step_fn/has_requests intact and skips sleep.
    def _step_mismatch():
        assert proc.step_fn is _step_mismatch
        assert sched.has_requests is _has_requests
        coord.set_pending_dummy_op(LoopOp.CORE)
        return None, False

    proc.step_fn = _step_mismatch
    assert proc._process_engine_step() is False
    assert sleeps == []
    assert proc.execute_dummy_batch() is None
    assert votes == []  # Reused pending_dummy_op without a second vote.
    assert rpc_calls == [("execute_dp_dummy_batch", ("core",))]
    assert sleeps == []

    # Case 2: finishing rank (last token done, has_finished_requests=True, vote still pending).
    has_unfinished[0], has_finished[0] = False, True
    rpc_calls.clear()
    proc.step_fn = lambda: (None, False)
    assert proc._process_engine_step() is False
    assert sleeps == []
    assert proc.execute_dummy_batch() is None
    assert votes == [[0, 0, 0, 0, 0, 0]]
    assert rpc_calls == [("execute_dp_dummy_batch", ("core",))]
    assert sleeps == []

    # Case 3: global vote returns None -> yield 1 ms only when scheduler still has work.
    votes.clear()
    rpc_calls.clear()
    peer_vote_op[0] = None
    assert proc._process_engine_step() is False
    assert sleeps == []
    assert proc.execute_dummy_batch() is None
    assert votes == [[0, 0, 0, 0, 0, 0]]
    assert rpc_calls == []
    assert sleeps == [0.001]

    # Case 4: global vote returns None with no remaining work -> no sleep.
    sleeps.clear()
    has_unfinished[0], has_finished[0] = False, False
    assert proc._process_engine_step() is False
    assert proc.execute_dummy_batch() is None
    assert sleeps == []

    # Case 5: outside the dummy path (sleeping or idle wave) preserves upstream 1 ms sleep.
    has_unfinished[0], has_finished[0] = False, True
    proc.engines_running = False
    assert proc._process_engine_step() is False
    assert sleeps == [0.001]

    sleeps.clear()
    proc.engines_running = True
    proc.model_executor.is_sleeping = True
    assert proc._process_engine_step() is False
    assert sleeps == [0.001]


def test_dp_stage_vote_requires_bound_transport_and_uses_cpu_all_reduce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unbound DP coordinator fails clearly; dp_patch binds dp_group + timeout once."""
    pytest.importorskip("vllm")
    from datetime import timedelta

    from vllm.config import ParallelConfig
    from vllm.distributed import utils as dist_utils
    from vllm.v1.engine import core as engine_core_mod

    from vllm_rlt.compat.dp_patch import _bind_dp_group, patch_dp_engine_core
    from vllm_rlt.core.scheduler import LoopScheduler

    unbound = DPStageCoordinator(0, 2)
    with pytest.raises(RuntimeError, match="no bound stage-vote all-reduce transport"):
        unbound.negotiate_op(LoopOp.CORE, 2)
    with pytest.raises(RuntimeError, match="no bound stage-vote all-reduce transport"):
        unbound.take_or_negotiate_dummy_op()

    sched = object.__new__(LoopScheduler)
    sched._dp_coordinator = unbound

    # Missing dp_group fails immediately before the busy loop.
    bad_proc = SimpleNamespace(
        scheduler=sched,
        dp_group=None,
        vllm_config=SimpleNamespace(parallel_config=ParallelConfig(data_parallel_size=2)),
    )
    with pytest.raises(RuntimeError, match="no initialized dp_group"):
        _bind_dp_group(bad_proc)

    # Binding once captures dp_group + cpu_distributed_timeout and uses cpu_all_reduce_.
    calls: list[tuple[list[int], object, timedelta | None]] = []

    def _fake_cpu_all_reduce_(
        tensor: torch.Tensor, group: Any, timeout: timedelta | None = None
    ) -> torch.Tensor:
        calls.append((tensor.tolist(), group, timeout))
        if not any(tensor.tolist()):
            # Simulate an active peer voting for CORE when this rank is idle.
            tensor[4] = 3
        return tensor

    monkeypatch.setattr(dist_utils, "cpu_all_reduce_", _fake_cpu_all_reduce_)
    fake_group = object()
    parallel = ParallelConfig(data_parallel_size=2, cpu_distributed_timeout_seconds=45)
    proc = object.__new__(engine_core_mod.DPEngineCoreProc)
    proc.scheduler = sched
    proc.dp_group = fake_group
    proc.vllm_config = SimpleNamespace(parallel_config=parallel)
    rpc_calls: list[tuple[str, tuple[str, ...]]] = []
    proc.model_executor = SimpleNamespace(
        collective_rpc=lambda method, args=(), **_kw: (rpc_calls.append((method, args)), None)[1]
    )

    patch_dp_engine_core()
    _bind_dp_group(proc)
    # Clear attributes on proc to prove _bind_dp_group captured them once upfront.
    proc.dp_group = None
    proc.vllm_config = None

    assert unbound.negotiate_op(LoopOp.PRELUDE, 4) is LoopOp.PRELUDE
    assert proc.execute_dummy_batch() is None
    assert calls == [
        ([0, 0, 0, 4, 0, 0], fake_group, timedelta(seconds=45)),
        ([0, 0, 0, 0, 0, 0], fake_group, timedelta(seconds=45)),
    ]
    assert rpc_calls == [("execute_dp_dummy_batch", ("core",))]


def test_dp_full_step_state_bridges_cached_attn_and_dummy_to_run_fullgraph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shared `prepare_cached_attn_metadata` + `finalize_loop_model_inputs` bridge DP FULL state."""
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    import vllm_rlt.worker.parallel_graph as pg_mod
    from vllm_rlt.worker.loop_execution import (
        LoopExecution,
        PreparedBatch,
        finalize_loop_model_inputs,
        loop_execution,
        prepare_cached_attn_metadata,
    )
    from vllm_rlt.worker.parallel_graph import LoopDPCudaGraphProxy

    # 1. Real DP FULL step hitting PreparedBatch attn cache still records DPFullStepState.
    input_batch = SimpleNamespace(
        input_ids=torch.tensor([1, 2]),
        positions=torch.tensor([0, 1]),
        is_padding=torch.tensor([False, True]),
        num_tokens_after_padding=2,
    )
    block_tables = (torch.zeros(2, dtype=torch.int32),)
    slot_mappings = torch.zeros(2, dtype=torch.int64)
    cached_meta = {"layer.0": "cached-full"}
    prepared = PreparedBatch(
        row_keys=(),
        descriptor=SimpleNamespace(cg_mode=CUDAGraphMode.FULL),  # type: ignore[arg-type]
        input_batch=input_batch,  # type: ignore[arg-type]
        attn_inputs=(block_tables, slot_mappings),
        attn_metadata=cached_meta,
    )
    step = LoopExecution(LoopOp.CORE, (), {}, {}, None)
    step.prepared_batch = prepared
    step.cudagraph_mode_override = CUDAGraphMode.FULL
    step.dp_full_capture = True
    released: list[int] = []
    step.release_uva_inputs = lambda: released.append(1)

    build_calls = 0

    def _build(_mode: CUDAGraphMode) -> dict[str, Any]:
        nonlocal build_calls
        build_calls += 1
        return {"layer.0": "fresh"}

    meta = prepare_cached_attn_metadata(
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
    assert meta is cached_meta and build_calls == 0
    extra = finalize_loop_model_inputs(step, {"aux": torch.tensor([7])})
    assert released == [1] and step.release_uva_inputs is None
    assert step.dp_full_state is not None
    assert step.dp_full_state.attn_metadata is cached_meta
    assert step.dp_full_state.extra_inputs is extra

    seen_calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
    captured_ctx: list[dict[str, Any]] = []

    class _DummyCtx:
        def __init__(self, attn_meta, vllm_cfg, **kwargs):
            captured_ctx.append({"attn_meta": attn_meta, **kwargs})

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(pg_mod, "set_forward_context", _DummyCtx)
    monkeypatch.setattr(pg_mod, "build_slot_mappings_by_layer", lambda s, _cfg: {"layer.0": s})

    runner = SimpleNamespace(
        dp_size=4,
        kv_cache_config=None,
        vllm_config=None,
        model=lambda **kw: seen_calls.append((kw, captured_ctx[-1])) or "ok",
    )
    proxy = LoopDPCudaGraphProxy(runner, SimpleNamespace())  # type: ignore[arg-type]
    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=2, num_reqs=2, uniform_token_count=1
    )
    tok = loop_execution.set(step)
    try:
        assert proxy.run_fullgraph(desc) == "ok"
    finally:
        loop_execution.reset(tok)
    assert step.dp_full_state is None
    assert seen_calls[0][0]["aux"].tolist() == [7]
    assert seen_calls[0][1]["attn_meta"] is cached_meta

    # 2. Idle DP dummy step (which upstream MRv2 calls with `for_capture=True`)
    #    syncs mode override, uniformity, padded width, and records DPFullStepState.
    dummy_step = LoopExecution(LoopOp.CORE, (), {}, {}, None)
    dummy_step.is_dp_dummy = True
    dummy_step.dp_full_capture = True
    fresh_meta = prepare_cached_attn_metadata(
        dummy_step,
        input_batch,  # type: ignore[arg-type]
        CUDAGraphMode.FULL,
        block_tables,
        slot_mappings,
        for_capture=True,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
        build=_build,
    )
    assert build_calls == 1 and fresh_meta == {"layer.0": "fresh"}
    assert dummy_step.cudagraph_mode_override is CUDAGraphMode.FULL
    assert dummy_step.is_uniform_decode is True
    assert dummy_step.num_tokens_after_padding == 2
    assert dummy_step.dp_full_state is not None
    assert dummy_step.dp_full_state.attn_metadata is fresh_meta

    # 3. Non-dummy graph capture (`for_capture=True`, `is_dp_dummy=False`) must NOT
    #    record DPFullStepState; finalize_loop_model_inputs still releases UVA independently
    #    without lazily creating state, and run_fullgraph fails clearly when state is missing.
    cap_step = LoopExecution(LoopOp.CORE, (), {}, {}, None)
    cap_step.dp_full_capture = True
    cap_released: list[int] = []
    cap_step.release_uva_inputs = lambda: cap_released.append(1)
    prepare_cached_attn_metadata(
        cap_step,
        input_batch,  # type: ignore[arg-type]
        CUDAGraphMode.FULL,
        block_tables,
        slot_mappings,
        for_capture=True,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
        build=_build,
    )
    assert cap_step.dp_full_state is None
    finalize_loop_model_inputs(cap_step, {"aux": torch.tensor([9])})
    assert cap_released == [1] and cap_step.dp_full_state is None
    tok = loop_execution.set(cap_step)
    try:
        with pytest.raises(RuntimeError, match="missing prepared attention state"):
            proxy.run_fullgraph(desc)
    finally:
        loop_execution.reset(tok)

    # 4. Runtime DP dummy with NONE leaves num_tokens_after_padding and dp_full_state unset.
    dummy_none = LoopExecution(LoopOp.CORE, (), {}, {}, None)
    dummy_none.is_dp_dummy = True
    dummy_none.dp_full_capture = True
    prepare_cached_attn_metadata(
        dummy_none,
        input_batch,  # type: ignore[arg-type]
        CUDAGraphMode.NONE,
        block_tables,
        slot_mappings,
        for_capture=True,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
        build=_build,
    )
    assert dummy_none.cudagraph_mode_override is CUDAGraphMode.NONE
    assert dummy_none.is_uniform_decode is False
    assert dummy_none.num_tokens_after_padding is None
    assert dummy_none.dp_full_state is None


@pytest.mark.parametrize("async_scheduling", (False, True))
def test_dp_peer_prelude_does_not_strand_prefill_behind_core0(
    scheduler_factory, async_scheduling: bool
) -> None:
    """Peer-selected PRELUDE must not pile prefill spans behind locally preferred CORE[0]."""
    pytest.importorskip("vllm")
    from collections import deque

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
    fns = _make_barrier_all_reduce(3)
    coords = [DPStageCoordinator(r, 3, all_reduce_fn=fns[r]) for r in range(3)]
    scheds = [
        scheduler_factory(
            async_scheduling=async_scheduling,
            architecture="GlmLoopForConditionalGeneration",
            text_config=text_cfg,
            sliding_window=128,
            block_size=4,
            num_kv_blocks=64,
            max_num_batched_tokens=16,
            max_num_seqs=8,
            max_model_len=128,
        )
        for _ in range(3)
    ]
    for sched, coord in zip(scheds, coords, strict=True):
        sched._dp_coordinator = coord

    pending: list[deque] = [deque() for _ in range(3)]

    def _step_all():
        def _run_rank(idx: int):
            sched = scheds[idx]
            out = sched.schedule()
            dummy_op = (
                coords[idx].take_or_negotiate_dummy_op()
                if out.total_num_scheduled_tokens == 0
                else None
            )
            return out, dummy_op

        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(_run_rank, i) for i in range(3)]
            results = [f.result(timeout=5.0) for f in futs]
        for idx, (out, _dummy) in enumerate(results):
            if out.spans:
                if async_scheduling:
                    pending[idx].append(out)
                    if len(pending[idx]) >= 2:
                        complete(scheds[idx], pending[idx].popleft())
                else:
                    complete(scheds[idx], out)
            elif pending[idx]:
                complete(scheds[idx], pending[idx].popleft())
        return results

    # Dispatch 0: rank 0 receives req-a0 one dispatch early (2 full MBT=16 chunks = 32 tok).
    scheds[0].add_request(request("r0-a", prompt=[1] * 32, max_tokens=3))
    r0 = _step_all()
    assert r0[0][0].op is LoopOp.PRELUDE
    assert [sp.request_id for sp in r0[0][0].spans] == ["r0-a"]
    assert r0[1][1] is LoopOp.PRELUDE and r0[2][1] is LoopOp.PRELUDE

    # Dispatch 1: rank 0 has CORE[0] r0-a (16 tok) + WAITING r0-b (32 tok);
    # ranks 1..2 arrive with r1-a/r1-b and r2-a/r2-b -> PRELUDE wins 2:1.
    scheds[0].add_request(request("r0-b", prompt=[2] * 32, max_tokens=3))
    for idx in (1, 2):
        scheds[idx].add_request(request(f"r{idx}-a", prompt=[1] * 32, max_tokens=3))
        scheds[idx].add_request(request(f"r{idx}-b", prompt=[2] * 32, max_tokens=3))
    r1 = _step_all()
    assert r1[1][0].op is LoopOp.PRELUDE and r1[2][0].op is LoopOp.PRELUDE
    # Rank 0 must NOT speculatively admit r0-b behind CORE[0] r0-a, nor mark PRELUDE stalled.
    assert r1[0][0].spans == ()
    assert r1[0][1] is LoopOp.PRELUDE
    assert coords[0].stalled_ops == frozenset()

    # Dispatch 2: all 3 ranks immediately re-synchronize on CORE[0] for r*-a!
    r2 = _step_all()
    for idx in range(3):
        assert r2[idx][0].op is LoopOp.CORE
        assert [(sp.request_id, sp.depth) for sp in r2[idx][0].spans] == [(f"r{idx}-a", 0)]

    # Drain the rest of the 2-request wave: every rank must finish all requests cleanly in
    # lockstep without r0-a missing its first decode behind a stranded r0-b CORE[0] span.
    a_coda_steps: dict[str, list[int]] = {f"r{idx}-a": [] for idx in range(3)}
    b_first_coda_step: dict[str, int] = {}
    for step_idx in range(120):
        if all(not s.has_requests() and not p for s, p in zip(scheds, pending, strict=True)):
            break
        res = _step_all()
        for idx, (out, _dummy) in enumerate(res):
            if out.op is LoopOp.CODA:
                for sp in out.spans:
                    if sp.request_id.endswith("-a") and sp.sample:
                        a_coda_steps[sp.request_id].append(step_idx)
                    elif sp.request_id.endswith("-b") and sp.sample:
                        b_first_coda_step.setdefault(sp.request_id, step_idx)
    assert all(not s.has_requests() and not p for s, p in zip(scheds, pending, strict=True))
    # All 3 ranks emit r*-a tokens and r*-b first token in identical global lockstep steps.
    assert a_coda_steps["r0-a"] == a_coda_steps["r1-a"] == a_coda_steps["r2-a"]
    assert len(a_coda_steps["r0-a"]) == 3
    assert b_first_coda_step["r0-b"] == b_first_coda_step["r1-b"] == b_first_coda_step["r2-b"]


def test_dp_peer_prelude_preserves_running_decode_and_local_refill(scheduler_factory) -> None:
    """Peer-PRELUDE guard still allows RUNNING decode and locally accepted CORE[0] refills."""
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
    fns = _make_barrier_all_reduce(3)
    coords = [DPStageCoordinator(r, 3, all_reduce_fn=fns[r]) for r in range(3)]
    scheds = [
        scheduler_factory(
            architecture="GlmLoopForConditionalGeneration",
            text_config=text_cfg,
            sliding_window=128,
            block_size=4,
            num_kv_blocks=64,
            max_num_batched_tokens=16,
            max_num_seqs=8,
            max_model_len=128,
        )
        for _ in range(3)
    ]
    for sched, coord in zip(scheds, coords, strict=True):
        sched._dp_coordinator = coord

    def _step_all():
        def _run_rank(idx: int):
            out = scheds[idx].schedule()
            dummy_op = (
                coords[idx].take_or_negotiate_dummy_op()
                if out.total_num_scheduled_tokens == 0
                else None
            )
            return out, dummy_op

        with ThreadPoolExecutor(max_workers=3) as pool:
            return [f.result(timeout=5.0) for f in [pool.submit(_run_rank, i) for i in range(3)]]

    # Case 1: Local PRELUDE_FOR_CORE_REFILL accepts small WAITING prompt (4 + 4 <= 16).
    scheds[0].add_request(request("small-a", prompt=[1] * 4, max_tokens=2))
    out0 = _step_all()
    complete(scheds[0], out0[0][0])
    scheds[0].add_request(request("small-b", prompt=[2] * 4, max_tokens=2))
    scheds[1].add_request(request("p1", prompt=[3] * 16, max_tokens=1))
    scheds[2].add_request(request("p2", prompt=[4] * 16, max_tokens=1))
    out1 = _step_all()
    assert out1[0][0].op is LoopOp.PRELUDE
    assert [sp.request_id for sp in out1[0][0].spans] == ["small-b"]
    for idx in range(3):
        complete(scheds[idx], out1[idx][0])

    # Drain ranks so Case 2 starts clean.
    for _ in range(30):
        if all(not s.has_requests() for s in scheds):
            break
        res = _step_all()
        for idx, (o, _) in enumerate(res):
            if o.spans:
                complete(scheds[idx], o)
    assert all(not s.has_requests() for s in scheds)

    # Case 2: Rank 0 has `core-pref` (16 tok) at CORE[0], a separate RUNNING multi-chunk
    # request `run-cont` with chunk 0 already committed and chunk 1 ready in PRELUDE, plus
    # WAITING `wait` (16 tok) in PRELUDE; peers vote PRELUDE -> BOTH `run-cont` (RUNNING
    # prefill continuation) and `wait` (WAITING prefill) must be blocked behind CORE[0].
    from vllm.v1.request import RequestStatus

    scheds[0].add_request(request("run-cont", prompt=[1] * 32, max_tokens=2))
    for _ in range(3):  # run-cont chunk 0: PRELUDE -> CORE[0] -> CORE[1] => ready at CODA
        res = _step_all()
        complete(scheds[0], res[0][0])
    # Peers vote PRELUDE (weight 4 > rank 0 CODA weight 1); CORE[0] is empty so rank 0 admits
    # `core-pref` (16 tok) into PRELUDE -> CORE[0].
    scheds[0].add_request(request("core-pref", prompt=[2] * 16, max_tokens=2))
    scheds[1].add_request(request("c1a", prompt=[3] * 4, max_tokens=1))
    scheds[1].add_request(request("c1b", prompt=[4] * 4, max_tokens=1))
    scheds[2].add_request(request("c2a", prompt=[5] * 4, max_tokens=1))
    scheds[2].add_request(request("c2b", prompt=[6] * 4, max_tokens=1))
    res = _step_all()
    assert [sp.request_id for sp in res[0][0].spans] == ["core-pref"]
    for idx, (o, _) in enumerate(res):
        complete(scheds[idx], o)
    # Age `run-cont` chunk 0 at CODA so it commits -> `run-cont` chunk 1 is now a RUNNING
    # prefill continuation ready in PRELUDE while `core-pref` sits at CORE[0]!
    scheds[0]._num_dispatches += scheds[0].options.scheduler_aging_steps + 1
    res = _step_all()
    assert res[0][0].op is LoopOp.CODA
    assert [sp.request_id for sp in res[0][0].spans] == ["run-cont"]
    complete(scheds[0], res[0][0])
    scheds[1].finish_requests(None, RequestStatus.FINISHED_ABORTED)
    scheds[2].finish_requests(None, RequestStatus.FINISHED_ABORTED)
    scheds[0].add_request(request("wait", prompt=[7] * 16, max_tokens=2))
    # Explicitly assert the ready-set preconditions on rank 0 before peer PRELUDE.
    cap0 = scheds[0]._prefill_capacity()
    ready0 = list(scheds[0]._iter_ready_work(False, cap0, (), update_ready_since=False))
    assert any(
        it.request_id == "core-pref" and it.op is LoopOp.CORE and it.depth == 0 for it in ready0
    )
    assert any(
        it.request_id == "run-cont"
        and it.op is LoopOp.PRELUDE
        and it.prefill
        and it.state.request.status == RequestStatus.RUNNING
        for it in ready0
    )
    assert any(
        it.request_id == "wait"
        and it.op is LoopOp.PRELUDE
        and it.prefill
        and it.state.request.status == RequestStatus.WAITING
        for it in ready0
    )
    scheds[1].add_request(request("q1a", prompt=[6] * 16, max_tokens=1))
    scheds[1].add_request(request("q1b", prompt=[6] * 16, max_tokens=1))
    scheds[2].add_request(request("q2a", prompt=[7] * 16, max_tokens=1))
    scheds[2].add_request(request("q2b", prompt=[7] * 16, max_tokens=1))
    res = _step_all()
    assert res[1][0].op is LoopOp.PRELUDE and res[2][0].op is LoopOp.PRELUDE
    # BOTH `run-cont` (RUNNING prefill continuation) and `wait` (WAITING prefill) are blocked!
    assert res[0][0].spans == () and res[0][1] is LoopOp.PRELUDE
    for idx in (1, 2):
        complete(scheds[idx], res[idx][0])

    # Drain cleanly before Case 3.
    for _ in range(40):
        if all(not s.has_requests() for s in scheds):
            break
        res = _step_all()
        for idx, (o, _) in enumerate(res):
            if o.spans:
                complete(scheds[idx], o)
    assert all(not s.has_requests() for s in scheds)

    # Case 3: Rank 0 has full CORE[0] `full-pref2` (16 tok), RUNNING decode `run-dec2` (1 tok)
    # in PRELUDE, and WAITING `wait2` (16 tok) in PRELUDE; peers vote PRELUDE -> `run-dec2`
    # MUST still run PRELUDE while `wait2` is blocked.

    scheds[0].add_request(request("run-dec2", prompt=[1] * 4, max_tokens=4))
    for _ in range(3):  # PRELUDE -> CORE[0] -> CORE[1] => run-dec2 at CODA
        res = _step_all()
        complete(scheds[0], res[0][0])
    # Peers vote PRELUDE (weight 4 > rank 0 CODA weight 1) -> rank 0 admits full-pref2 (16 tok)
    # because CORE[0] is empty.
    scheds[0].add_request(request("full-pref2", prompt=[6] * 16, max_tokens=1))
    scheds[1].add_request(request("p1a", prompt=[2] * 4, max_tokens=1))
    scheds[1].add_request(request("p1b", prompt=[3] * 4, max_tokens=1))
    scheds[2].add_request(request("p2a", prompt=[4] * 4, max_tokens=1))
    scheds[2].add_request(request("p2b", prompt=[5] * 4, max_tokens=1))
    res = _step_all()
    assert res[0][0].op is LoopOp.PRELUDE
    assert [sp.request_id for sp in res[0][0].spans] == ["full-pref2"]
    for idx, (o, _) in enumerate(res):
        complete(scheds[idx], o)
    # Age run-dec2 at CODA so rank 0 drains run-dec2 CODA -> RUNNING decode at PRELUDE while
    # full-pref2 remains at CORE[0].
    scheds[0]._num_dispatches += scheds[0].options.scheduler_aging_steps + 1
    res = _step_all()
    assert res[0][0].op is LoopOp.CODA
    assert [sp.request_id for sp in res[0][0].spans] == ["run-dec2"]
    complete(scheds[0], res[0][0])
    scheds[1].finish_requests(None, RequestStatus.FINISHED_ABORTED)
    scheds[2].finish_requests(None, RequestStatus.FINISHED_ABORTED)
    scheds[0].add_request(request("wait2", prompt=[9] * 16, max_tokens=1))
    scheds[1].add_request(request("w1a", prompt=[2] * 16, max_tokens=1))
    scheds[1].add_request(request("w1b", prompt=[3] * 16, max_tokens=1))
    scheds[2].add_request(request("w2a", prompt=[4] * 16, max_tokens=1))
    scheds[2].add_request(request("w2b", prompt=[5] * 16, max_tokens=1))
    res = _step_all()
    assert res[1][0].op is LoopOp.PRELUDE and res[2][0].op is LoopOp.PRELUDE
    # Rank 0 MUST run `run-dec2` (RUNNING decode) and MUST block `wait2` (WAITING prefill)!
    assert res[0][0].op is LoopOp.PRELUDE
    assert [(sp.request_id, sp.prefill) for sp in res[0][0].spans] == [("run-dec2", False)]


def test_dp_best_core_pack_coalesces_adjacent_decode_cohorts(scheduler_factory) -> None:
    """Two depth-staggered ordinary-decode cohorts under DP must coalesce onto CORE[1]+CODA."""
    pytest.importorskip("vllm")
    from collections import deque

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
    fns = _make_barrier_all_reduce(3)
    coords = [DPStageCoordinator(r, 3, all_reduce_fn=fns[r]) for r in range(3)]
    scheds = [
        scheduler_factory(
            async_scheduling=True,
            architecture="GlmLoopForConditionalGeneration",
            text_config=text_cfg,
            sliding_window=128,
            block_size=4,
            num_kv_blocks=128,
            max_num_batched_tokens=64,
            max_num_seqs=8,
            max_model_len=128,
        )
        for _ in range(3)
    ]
    for sched, coord in zip(scheds, coords, strict=True):
        sched._dp_coordinator = coord

    pending: list[deque] = [deque() for _ in range(3)]

    def _step_all():
        def _run_rank(idx: int):
            out = scheds[idx].schedule()
            dummy_op = (
                coords[idx].take_or_negotiate_dummy_op()
                if out.total_num_scheduled_tokens == 0
                else None
            )
            return out, dummy_op

        with ThreadPoolExecutor(max_workers=3) as pool:
            res = [f.result(timeout=5.0) for f in [pool.submit(_run_rank, i) for i in range(3)]]
        for idx, (out, _d) in enumerate(res):
            if out.spans:
                pending[idx].append(out)
                if len(pending[idx]) >= 2:
                    complete(scheds[idx], pending[idx].popleft())
            elif pending[idx]:
                complete(scheds[idx], pending[idx].popleft())
        return res

    # Reconstruct the exact W2 rep1 staggered arrival sequence:
    # Dispatch 0 & 1: rank 0 receives cohort A (r0-a1, r0-a2) two steps early -> reaches CORE[1].
    scheds[0].add_request(request("r0-a1", prompt=[1] * 4, max_tokens=8))
    scheds[0].add_request(request("r0-a2", prompt=[2] * 4, max_tokens=8))
    for _ in range(2):  # PRELUDE -> CORE[0]; r0-a* is now ready at CORE[1]
        _step_all()

    # Dispatch 2: rank 0 receives cohort B (r0-b1, r0-b2) and peers arrive with 4 prompts each.
    scheds[0].add_request(request("r0-b1", prompt=[3] * 4, max_tokens=8))
    scheds[0].add_request(request("r0-b2", prompt=[4] * 4, max_tokens=8))
    for idx in (1, 2):
        for j in range(4):
            scheds[idx].add_request(request(f"r{idx}-p{j}", prompt=[5 + j] * 4, max_tokens=8))

    # Drain the entire 8-token wave and verify rank 0 coalesces all 4 requests into unified
    # 4-span decode CODA steps rather than alternating 2-span CODAs at half rate.
    unified_decode_codas = 0
    total_steps = 0
    for step_idx in range(80):
        if all(not s.has_requests() and not p for s, p in zip(scheds, pending, strict=True)):
            break
        res = _step_all()
        total_steps = step_idx + 1
        out0 = res[0][0]
        if (
            out0.op is LoopOp.CODA
            and len(out0.spans) == 4
            and all(not sp.prefill for sp in out0.spans)
        ):
            unified_decode_codas += 1

    assert all(not s.has_requests() and not p for s, p in zip(scheds, pending, strict=True))
    # Without coalescing, rank 0 alternates at half rate (<=2 unified CODAs, ~52 steps);
    # with coalescing, all 4 requests merge immediately into unified 4-span decode CODAs!
    assert unified_decode_codas >= 5, (
        f"Expected unified 4-span decode CODAs, got {unified_decode_codas}"
    )
    assert total_steps <= 44, f"Half-rate alternation suspected: took {total_steps} steps"


def test_dp_coalesce_decode_core_respects_budget_and_prefill_guards(scheduler_factory) -> None:
    """Coalescing must not fire when combined cohorts exceed max_num_seqs or include prefill."""
    pytest.importorskip("vllm")
    from tests.plugin._scheduler_helpers import complete, request
    from vllm_rlt.core.batch_builder import LoopBatchBuilder
    from vllm_rlt.core.ready_queue import ReadyQueueView

    text_cfg = SimpleNamespace(
        model_type="glm_loop_text",
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
        loop_swa_window=128,
        index_topk=2048,
    )
    # Tight max_num_seqs=2 so 2+1=3 exceeds budget -> deeper CORE[1] must still drain first.
    sched = scheduler_factory(
        architecture="GlmLoopForConditionalGeneration",
        text_config=text_cfg,
        sliding_window=128,
        block_size=4,
        num_kv_blocks=64,
        max_num_batched_tokens=32,
        max_num_seqs=3,
        max_model_len=128,
    )
    sched._dp_coordinator = DPStageCoordinator(0, 2, all_reduce_fn=lambda t: None)

    # Create 2 decodes at CORE[1] + 1 decode at CORE[0], then tighten max_num_seqs to 2 on builder.
    for name in ("a1", "a2", "b1"):
        sched.add_request(request(name, prompt=[1] * 4, max_tokens=4))
    # Drain prompts through CODA so all 3 are RUNNING decodes ready at PRELUDE.
    for _ in range(4):
        out = sched.schedule()
        complete(sched, out)
    # Advance a1, a2 to CORE[1] and b1 to CORE[0] by temporarily staging via single-rank schedule.
    sched.max_num_seqs = 2
    out_p = sched.schedule()  # PRELUDE: a1, a2
    assert [sp.request_id for sp in out_p.spans] == ["a1", "a2"]
    complete(sched, out_p)
    out_c0 = sched.schedule()  # CORE[0]: a1, a2 -> now at CORE[1]
    assert [sp.request_id for sp in out_c0.spans] == ["a1", "a2"]
    complete(sched, out_c0)
    # Restore max_num_seqs=3 so b1 can enter PRELUDE while a1/a2 wait at CORE[1].
    sched.max_num_seqs = 3
    cap = sched._prefill_capacity()
    ready_b = [it for it in sched._collect_ready_work(False, cap) if it.request_id == "b1"]
    sel, _op, _adm = sched._select_and_reserve_batch(ready_b, cap, False, allowed_op=LoopOp.PRELUDE)
    out_b = sched._finalize_schedule_output(sel, LoopOp.PRELUDE, set())
    complete(sched, out_b)

    ready = sched._collect_ready_work(False, sched._prefill_capacity())
    # 1. With max_num_seqs=3 (2+1 <= 3): coalescing fires and selects shallower CORE[0] (`b1`).
    builder_fit = LoopBatchBuilder(sched, ReadyQueueView(sched, ready), sched._prefill_capacity())
    assert [(it.request_id, it.depth) for it in builder_fit.best_core_pack] == [("b1", 0)]

    # 2. With max_num_seqs=2 (2+1 > 2): cannot fit -> coalescing declines and drains deeper CORE[1].
    sched.max_num_seqs = 2
    builder_over = LoopBatchBuilder(sched, ReadyQueueView(sched, ready), sched._prefill_capacity())
    assert [(it.request_id, it.depth) for it in builder_over.best_core_pack] == [
        ("a1", 1),
        ("a2", 1),
    ]

    # 3. Mixed prefill at CORE[1] + decode at CORE[0]: coalescing declines and drains CORE[1].
    sched_pre = scheduler_factory(
        architecture="GlmLoopForConditionalGeneration",
        text_config=text_cfg,
        sliding_window=128,
        block_size=4,
        num_kv_blocks=64,
        max_num_batched_tokens=32,
        max_num_seqs=4,
        max_model_len=128,
    )
    sched_pre._dp_coordinator = DPStageCoordinator(0, 2, all_reduce_fn=lambda t: None)
    sched_pre.add_request(request("dec-0", prompt=[1] * 4, max_tokens=4))
    for _ in range(4):  # drain prompt -> dec-0 ready at PRELUDE as RUNNING decode
        complete(sched_pre, sched_pre.schedule())
    sched_pre.add_request(request("pref-1", prompt=[2] * 8, max_tokens=2))
    # Stage pref-1 alone into CORE[1] while dec-0 stays at PRELUDE, then stage dec-0 to CORE[0].
    cap_p = sched_pre._prefill_capacity()
    r_pref = [it for it in sched_pre._collect_ready_work(False, cap_p) if it.request_id == "pref-1"]
    sel, _op, adm = sched_pre._select_and_reserve_batch(
        r_pref, cap_p, False, allowed_op=LoopOp.PRELUDE
    )
    complete(sched_pre, sched_pre._finalize_schedule_output(sel, LoopOp.PRELUDE, adm))
    r_c0 = [it for it in sched_pre._collect_ready_work(False, cap_p) if it.request_id == "pref-1"]
    sel, _op, adm = sched_pre._select_and_reserve_batch(r_c0, cap_p, False, allowed_op=LoopOp.CORE)
    complete(sched_pre, sched_pre._finalize_schedule_output(sel, LoopOp.CORE, adm))
    r_dec = [it for it in sched_pre._collect_ready_work(False, cap_p) if it.request_id == "dec-0"]
    sel, _op, adm = sched_pre._select_and_reserve_batch(
        r_dec, cap_p, False, allowed_op=LoopOp.PRELUDE
    )
    complete(sched_pre, sched_pre._finalize_schedule_output(sel, LoopOp.PRELUDE, adm))
    ready_pre = sched_pre._collect_ready_work(False, sched_pre._prefill_capacity())
    assert any(
        it.request_id == "pref-1" and it.op is LoopOp.CORE and it.depth == 1 and it.prefill
        for it in ready_pre
    )
    assert any(
        it.request_id == "dec-0" and it.op is LoopOp.CORE and it.depth == 0 and not it.prefill
        for it in ready_pre
    )
    builder_pre = LoopBatchBuilder(
        sched_pre, ReadyQueueView(sched_pre, ready_pre), sched_pre._prefill_capacity()
    )
    assert [(it.request_id, it.depth) for it in builder_pre.best_core_pack] == [("pref-1", 1)]


def test_dp_core_proposal_and_execution_preserve_coda_merge(scheduler_factory) -> None:
    """When CORE_FOR_CODA_MERGE proposes CORE[1], DP schedule() must not downgrade to CORE[0]."""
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
        architecture="GlmLoopForConditionalGeneration",
        text_config=text_cfg,
        sliding_window=128,
        block_size=4,
        num_kv_blocks=64,
        max_num_batched_tokens=32,
        max_num_seqs=8,
        max_model_len=128,
    )
    # Single-rank mock DP coordinator where this rank's own vote wins directly.
    sched._dp_coordinator = DPStageCoordinator(0, 2, all_reduce_fn=lambda t: None)

    # Prepare 3 RUNNING decodes (d1, d2, d3) + 1 prefill (`p-coda`) ready at CODA:
    for name in ("d1", "d2", "d3"):
        sched.add_request(request(name, prompt=[1] * 4, max_tokens=4))
    for _ in range(4):
        complete(sched, sched.schedule())
    # Move d1, d2 to CORE[1]; d3 to CORE[0]; and p-coda to CODA.
    cap = sched._prefill_capacity()
    r12 = [it for it in sched._collect_ready_work(False, cap) if it.request_id in ("d1", "d2")]
    sel, _op, adm = sched._select_and_reserve_batch(r12, cap, False, allowed_op=LoopOp.PRELUDE)
    complete(sched, sched._finalize_schedule_output(sel, LoopOp.PRELUDE, adm))
    r12_c0 = [it for it in sched._collect_ready_work(False, cap) if it.request_id in ("d1", "d2")]
    sel, _op, adm = sched._select_and_reserve_batch(r12_c0, cap, False, allowed_op=LoopOp.CORE)
    complete(sched, sched._finalize_schedule_output(sel, LoopOp.CORE, adm))

    r3 = [it for it in sched._collect_ready_work(False, cap) if it.request_id == "d3"]
    sel, _op, adm = sched._select_and_reserve_batch(r3, cap, False, allowed_op=LoopOp.PRELUDE)
    complete(sched, sched._finalize_schedule_output(sel, LoopOp.PRELUDE, adm))

    sched.add_request(request("p-coda", prompt=[2] * 8, max_tokens=2))
    for stage in (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CORE):
        rp = [it for it in sched._collect_ready_work(False, cap) if it.request_id == "p-coda"]
        sel, _op, adm = sched._select_and_reserve_batch(rp, cap, False, allowed_op=stage)
        complete(sched, sched._finalize_schedule_output(sel, stage, adm))

    # Verify preconditions: d1/d2 at CORE[1], d3 at CORE[0], p-coda at CODA.
    ready = sched._collect_ready_work(False, sched._prefill_capacity())
    pref_op, pref_w, aged_op, _aged_w = sched._dp_stage_proposal(ready, sched._prefill_capacity())
    assert pref_op is LoopOp.CORE and pref_w == 2 and aged_op is None

    # schedule() must execute the exact same 2-span CORE[1] merge batch, NOT 1-span CORE[0] d3!
    out = sched.schedule()
    assert out.op is LoopOp.CORE
    assert [(sp.request_id, sp.depth) for sp in out.spans] == [("d1", 1), ("d2", 1)]


def test_dp_schedule_reuses_local_plan_without_rescanning(
    scheduler_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DP vote must not rescan ready queues, fast-path, or builder when local stage wins."""
    pytest.importorskip("vllm")
    import vllm_rlt.core.ready_queue as rq_mod
    import vllm_rlt.core.scheduler as sched_mod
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
        architecture="GlmLoopForConditionalGeneration",
        text_config=text_cfg,
        sliding_window=128,
        block_size=4,
        num_kv_blocks=64,
        max_num_batched_tokens=32,
        max_num_seqs=8,
        max_model_len=128,
    )
    peer_vote: list[LoopOp | None] = [None]

    def _vote(buf: torch.Tensor) -> None:
        if peer_vote[0] is LoopOp.PRELUDE:
            buf[3] += 100

    sched._dp_coordinator = DPStageCoordinator(0, 2, all_reduce_fn=_vote)

    counts = {"aging": 0, "rqv": 0, "builder": 0, "fast": 0}
    orig_aging = rq_mod.is_aging_eligible
    orig_rqv = sched_mod.ReadyQueueView
    orig_builder = sched_mod.LoopBatchBuilder
    orig_fast = sched_mod.select_fast_path_op

    def _spy_aging(*args: Any, **kwargs: Any) -> bool:
        counts["aging"] += 1
        return orig_aging(*args, **kwargs)

    def _spy_rqv(*args: Any, **kwargs: Any) -> Any:
        counts["rqv"] += 1
        return orig_rqv(*args, **kwargs)

    def _spy_builder(*args: Any, **kwargs: Any) -> Any:
        counts["builder"] += 1
        return orig_builder(*args, **kwargs)

    def _spy_fast(*args: Any, **kwargs: Any) -> Any:
        counts["fast"] += 1
        return orig_fast(*args, **kwargs)

    monkeypatch.setattr(rq_mod, "is_aging_eligible", _spy_aging)
    monkeypatch.setattr(sched_mod, "ReadyQueueView", _spy_rqv)
    monkeypatch.setattr(sched_mod, "LoopBatchBuilder", _spy_builder)
    monkeypatch.setattr(sched_mod, "select_fast_path_op", _spy_fast)

    # 1. Fast-path case: 1 running CORE span alone -> 1 fast-path check, 0 ReadyQueueView/builder.
    sched.add_request(request("r0", prompt=[1] * 4, max_tokens=2))
    complete(sched, sched.schedule())  # PRELUDE -> r0 now at CORE[0]
    counts = dict.fromkeys(counts, 0)
    out_fast = sched.schedule()
    assert out_fast.op is LoopOp.CORE and [sp.request_id for sp in out_fast.spans] == ["r0"]
    assert counts == {"aging": 0, "rqv": 0, "builder": 0, "fast": 1}
    complete(sched, out_fast)  # r0 now at CORE[1]

    # 2. Builder case: 1 running CORE[1] span + 2 waiting prompts, CORE wins -> 1 pass total!
    sched.add_request(request("w1", prompt=[2] * 4, max_tokens=2))
    sched.add_request(request("w2", prompt=[3] * 4, max_tokens=2))
    counts = dict.fromkeys(counts, 0)
    out_builder = sched.schedule()
    assert out_builder.op is LoopOp.CORE and [sp.request_id for sp in out_builder.spans] == ["r0"]
    assert counts == {"aging": 3, "rqv": 1, "builder": 1, "fast": 1}
    complete(sched, out_builder)  # r0 now at CODA

    # 3. Peer override case: local prefers CODA, peer forces PRELUDE -> cleanly falls back.
    peer_vote[0] = LoopOp.PRELUDE
    out_override = sched.schedule()
    assert out_override.op is LoopOp.PRELUDE
    assert [sp.request_id for sp in out_override.spans] == ["w1", "w2"]
    complete(sched, out_override)

    # 4. Tight-KV fallback: PRELUDE wins locally, large prompt fails -> falls back to small waiter.
    peer_vote[0] = None
    tight = scheduler_factory(
        architecture="GlmLoopForConditionalGeneration",
        text_config=text_cfg,
        sliding_window=128,
        block_size=4,
        num_kv_blocks=5,  # 4 free blocks (2/group): fits 4-token prompt, rejects 16-token chunk
        max_num_batched_tokens=16,
        max_num_seqs=4,
        max_model_len=64,
    )
    tight._dp_coordinator = DPStageCoordinator(0, 2, all_reduce_fn=lambda _t: None)
    tight.add_request(request("too-big", prompt=[1] * 24, max_tokens=2))
    tight.add_request(request("small", prompt=[2] * 4, max_tokens=2))
    out_retry = tight.schedule()
    assert out_retry.op is LoopOp.PRELUDE
    assert [sp.request_id for sp in out_retry.spans] == ["small"]


def test_dp_coalesce_prefill_core_merges_and_respects_guards(scheduler_factory) -> None:
    """DP prefill CORE coalescing merges staggered bursts and respects budget/DP/layout guards."""
    pytest.importorskip("vllm")
    from dataclasses import replace

    from tests.plugin._scheduler_helpers import complete, request
    from vllm_rlt.core.batch_builder import LoopBatchBuilder
    from vllm_rlt.core.ready_queue import ReadyQueueView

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
    scheds = [
        scheduler_factory(
            architecture="GlmLoopForConditionalGeneration",
            text_config=text_cfg,
            sliding_window=128,
            block_size=16,
            num_kv_blocks=256,
            max_num_batched_tokens=2048,
            max_num_seqs=8,
            max_model_len=2048,
        )
        for _ in range(2)
    ]
    for sched, coord in zip(scheds, coords, strict=True):
        sched._dp_coordinator = coord

    def _step_all():
        def _run(idx: int):
            out = scheds[idx].schedule()
            if out.total_num_scheduled_tokens == 0:
                coords[idx].take_or_negotiate_dummy_op()
            return out

        with ThreadPoolExecutor(max_workers=2) as pool:
            outs = [f.result(timeout=5.0) for f in [pool.submit(_run, i) for i in range(2)]]
        for sched, out in zip(scheds, outs, strict=True):
            if out.spans:
                complete(sched, out)
        return outs

    # Stage r0-early (21 tok) to CORE[1], then admit burst prefills (744 tok) to CORE[0].
    scheds[0].add_request(request("r0-early", prompt=[1] * 21, max_tokens=2))
    for _ in range(2):
        _step_all()
    for name, plen in (("r0-p1", 288), ("r0-p2", 92), ("r0-p3", 364)):
        scheds[0].add_request(request(name, prompt=[2] * plen, max_tokens=2))
    for name, plen in (("r1-p0", 91), ("r1-p1", 49)):
        scheds[1].add_request(request(name, prompt=[3] * plen, max_tokens=2))
    assert _step_all()[0].op is LoopOp.PRELUDE

    # Negative guards on rank 0 (21 + 744 = 765 tok): overflow, DP=1, variable_depth.
    s0, orig_layout = scheds[0], scheds[0].layout
    ready = s0._collect_ready_work(False, s0._prefill_capacity())

    def _pick() -> list[tuple[str, int]]:
        b = LoopBatchBuilder(s0, ReadyQueueView(s0, ready), s0._prefill_capacity())
        return [(it.request_id, it.depth) for it in b.best_core_pack]

    s0.max_num_scheduled_tokens = 764
    assert _pick() == [("r0-early", 1)]
    s0.max_num_scheduled_tokens, s0._dp_coordinator = 2048, None
    assert _pick() == [("r0-early", 1)]
    s0._dp_coordinator, s0.layout = coords[0], replace(orig_layout, variable_depth=True)
    assert _pick() == [("r0-early", 1)]
    s0.layout = orig_layout

    # Positive path: CORE[0](744) coalesces into unified CORE[1](765) -> unified 4-span CODA.
    c0 = _step_all()
    assert c0[0].op is LoopOp.CORE and [(s.request_id, s.depth) for s in c0[0].spans] == [
        ("r0-p1", 0),
        ("r0-p2", 0),
        ("r0-p3", 0),
    ]
    assert c0[1].op is LoopOp.CORE and all(s.depth == 0 for s in c0[1].spans)
    c1 = _step_all()
    assert c1[0].op is LoopOp.CORE and c1[0].total_num_scheduled_tokens == 765
    assert len(c1[0].spans) == 4 and all(s.depth == 1 for s in c1[0].spans)
    coda = _step_all()
    assert coda[0].op is LoopOp.CODA and len(coda[0].spans) == 4
    assert all(s.sample for s in coda[0].spans)
