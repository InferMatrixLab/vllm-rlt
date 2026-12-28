"""CPU scheduler and graph-contract tests. No simulated GPU transfer claims."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode as Mode
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from tests.plugin._runner_helpers import _make_runner
from tests.plugin._scheduler_helpers import complete, request
from tests.plugin.test_pd_nixl import acknowledge, config_for, export, prepare
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.core.pd_nixl import InklingNixlScheduler
from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
from vllm_rlt.worker.input_batch import LoopInputBuilder
from vllm_rlt.worker.kv_transfer import TransferOnlyKVConnector
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution


@pytest.fixture
def graph_config(scheduler_config_factory, monkeypatch):
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    cfg, kv = config_for(
        scheduler_config_factory,
        "kv_consumer",
        tp=1,
        decode_graph_sizes=(1, 2, 4),
        num_kv_blocks=96,
    )
    cfg.model_config.enforce_eager = False
    cfg.compilation_config.cudagraph_mode = Mode.FULL_DECODE_ONLY
    return cfg, kv


@pytest.fixture
def engines(graph_config, scheduler_config_factory):
    cfg, kv = graph_config
    producer, p_kv = config_for(
        scheduler_config_factory, "kv_producer", tp=cfg.parallel_config.tensor_parallel_size
    )
    p = InklingNixlScheduler(producer, p_kv, None, 4, 4)
    d = InklingNixlScheduler(cfg, kv, None, 4, 4)
    try:
        yield p, d
    finally:
        p.shutdown()
        d.shutdown()


def test_decode_replay_starts_after_admission(engines, graph_config):
    p, d = engines
    cfg, _ = graph_config
    mgr = LoopCudaGraphManager(cfg, Mode.FULL_DECODE_ONLY)
    mgr.full_decode_sizes = (1,)
    req = prepare(engines)
    control = d.schedule()
    assert control.kv_connector_metadata.reqs_to_recv and not control.spans
    assert not d.schedule().spans
    acknowledge(d, finished_recving={"dest"})
    acknowledge(p, finished_sending={"source"})
    for token in (13, 14, 15):
        for op in (LoopOp.PRELUDE, *[LoopOp.CORE] * d.layout.num_loops, LoopOp.CODA):
            out = d.schedule()
            assert out.op is op
            assert out.force_eager == (token == 13 and op is LoopOp.PRELUDE)
            assert out.spans[0].prefill == (token == 13)
            [(step, desc)] = bind_dispatch(mgr, out)
            assert desc.cg_mode is (Mode.NONE if out.force_eager else Mode.FULL)
            if not out.force_eager:
                assert step.is_uniform_decode and desc.num_tokens == 1
            complete(d, out, token)
    assert list(req.output_token_ids) == [13, 14, 15]


def test_replay_progress_while_another_request_waits_for_read(engines):
    p, d = engines
    active = prepare(engines)
    assert d.schedule().kv_connector_metadata.reqs_to_recv["dest"].awaiting_kvs
    acknowledge(d, finished_recving={"dest"})
    acknowledge(p, finished_sending={"source"})

    tokens, params = export(engines, "later")
    late = request("late", prompt=tokens)
    late.kv_transfer_params = params
    d.add_request(late)

    # The previous control dispatch gives the imported request a turn first.
    first = d.schedule()
    assert first.op is LoopOp.PRELUDE and first.force_eager
    assert "late" not in d._submitted
    complete(d, first)

    control = d.schedule()
    assert control.kv_connector_metadata is not None and not control.spans
    assert control.kv_connector_metadata.reqs_to_recv["late"].awaiting_kvs
    complete(d, control)
    core = d.schedule()
    assert core.op is LoopOp.CORE and not core.force_eager
    assert [s.request_id for s in core.spans] == [active.request_id]
    assert core.kv_connector_metadata is None
    complete(d, core)

    d.finish_requests("late", RequestStatus.FINISHED_ABORTED)
    assert "late" in d._submitted
    acknowledge(d, finished_recving={"late"})
    acknowledge(p, finished_sending={"later"})
    assert not d.has_request("late")
    assert not late.num_output_tokens


@pytest.mark.parametrize(
    "role,mode", [("kv_consumer", Mode.FULL_AND_PIECEWISE), ("kv_producer", Mode.FULL_DECODE_ONLY)]
)
def test_unqualified_graph_modes_fail_closed(graph_config, role, mode):
    cfg, kv = graph_config
    cfg.kv_transfer_config.kv_role = role
    cfg.compilation_config.cudagraph_mode = mode
    with pytest.raises(ValueError, match="NIXL"):
        InklingNixlScheduler(cfg, kv, None, 4, 4)


def _graph_runner(mgr, output, *, coordinated=True):
    """Run the real loop grouping and MRv2 row gathering up to the GPU forward."""
    runner = _make_runner()
    runner._loop_cudagraph_manager = mgr
    runner.parallel_config = mgr.config.parallel_config
    runner.vllm_config = mgr.config
    runner.kv_connector = TransferOnlyKVConnector(Mock())
    runner._loop_input_builder.tp_graph_padding = coordinated
    runner.model = NS(rlt_loop_ops=True)
    runner._decode_pipeline = runner._prefill_pipeline = runner._trace_steps = False
    runner._pending_loop_output = runner.pcp_manager = runner.fast_prefill = None
    runner.speculator = runner.ubatch_runner = None
    runner._loop_states, runner._draft_states = {}, {}
    runner.dcp_size = runner.decode_query_len = 1
    runner.use_pp = runner._coda_tail_moe = False
    starts = np.array([s.token_start for s in output.spans])
    runner.req_states = NS(
        req_id_to_index={s.request_id: i for i, s in enumerate(output.spans)},
        prefill_len=NS(
            np=np.array([s.token_end if s.prefill else s.token_start for s in output.spans])
        ),
        num_computed_tokens_np=starts,
        num_computed_prefill_tokens=starts,
    )
    return runner


def bind_dispatch(mgr, output, *, coordinated=True, corrupt=False):
    runner = _graph_runner(mgr, output, coordinated=coordinated)
    bindings = []

    def forward(group):
        step = loop_execution.get()
        batch, _ = runner.gather_batch_req_state(group, False)
        if corrupt:
            batch = batch._replace(is_prefilling_np=~batch.is_prefilling_np)
        initial = BatchExecutionDescriptor(Mode.NONE, batch.num_tokens, len(group.spans))
        desc, _, _ = runner._loop_input_builder._prepare_input_layout(
            runner, step, batch, initial, 0
        )
        bindings.append((step, desc))
        return None

    runner._submit_forward = forward
    runner.execute_model(output)
    return bindings


def test_required_replay_rejects_fallback_only_for_transfer(graph_config):
    cfg, _ = graph_config
    mgr = LoopCudaGraphManager(cfg, Mode.FULL_DECODE_ONLY)
    mgr.full_decode_sizes = (1,)
    out = LoopSchedulerOutput.for_step(LoopOp.PRELUDE, (LoopSpan("r", 7, 1, 0),))
    [(step, desc)] = bind_dispatch(mgr, out)
    assert desc.cg_mode is Mode.FULL
    fn = Mock(return_value=7)
    with pytest.raises(RuntimeError, match="Required transfer"):
        mgr._fallback(step, "key miss", fn, ())
    fn.assert_not_called()
    cfg.kv_transfer_config = None
    assert mgr._fallback(step, "key miss", fn, ()) == (7, False)


@pytest.mark.parametrize("mode", [Mode.FULL_DECODE_ONLY, Mode.PIECEWISE])
@pytest.mark.parametrize("failure", ["oom", "assert", "rows", "miss"])
def test_transfer_graph_preserves_forward_errors(graph_config, mode, failure):
    cfg, _ = graph_config
    mgr = LoopCudaGraphManager(cfg, mode)
    mgr.full_decode_sizes = mgr.piecewise_sizes = (1,)
    prefill = mode is Mode.PIECEWISE
    out = LoopSchedulerOutput.for_step(LoopOp.CORE, (LoopSpan("r", 7, 1, 0, prefill=prefill),))
    error = torch.OutOfMemoryError("allocation") if failure == "oom" else AssertionError("op")
    eager = Mock()
    runner = _graph_runner(mgr, out)

    def forward(output):
        step = loop_execution.get()
        batch, _ = runner.gather_batch_req_state(output, False)
        if failure == "rows":
            batch = batch._replace(is_prefilling_np=~batch.is_prefilling_np)
        runner._loop_input_builder._prepare_input_layout(
            runner, step, batch, BatchExecutionDescriptor(Mode.NONE, 1, 1), 0
        )
        if failure == "miss":
            return mgr._fallback(step, "key miss", eager, ())
        raise error

    runner._submit_forward = forward
    if failure in ("rows", "miss"):
        reason = "incompatible local rows" if failure == "rows" else "key miss"
        with pytest.raises(
            RuntimeError, match=f"^Required transfer graph replay failed: {reason}$"
        ):
            runner.execute_model(out)
    else:
        with pytest.raises(type(error)) as caught:
            runner.execute_model(out)
        assert caught.value is error
    cfg.parallel_config.tensor_parallel_size = 2
    with pytest.raises(SystemExit, match="TP graph replay failed"):
        runner.execute_model(out)
    eager.assert_not_called()
    assert loop_execution.get() is None


def test_transfer_tp_intersection_keeps_complete_shared_buckets(graph_config, monkeypatch):
    from tests.plugin.test_cuda_graph_execution import _tp_runner
    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.worker import parallel_graph

    cfg, _ = graph_config
    runner = _tp_runner()
    runner.vllm_config.kv_transfer_config = cfg.kv_transfer_config
    assert not parallel_graph._supports_tp_graphs(runner)
    mgr = LoopCudaGraphManager(cfg, Mode.FULL_DECODE_ONLY)
    mgr.full_decode_sizes = (1, 2, 4)
    runner._loop_cudagraph_manager = mgr
    runner.kv_connector = object()
    assert not parallel_graph._supports_tp_graphs(runner)
    runner.kv_connector = TransferOnlyKVConnector(Mock())
    mgr.warmed_up = True
    layout = LoopLayout.from_model_config(cfg.model_config)
    ops = [(LoopOp.PRELUDE, 0), (LoopOp.CODA, 0)]
    ops += [(LoopOp.CORE, i) for i in range(layout.num_loops)]
    for width in mgr.full_decode_sizes:
        for op in ops:
            key = Mode.FULL, op, width, 1, ("data", width), 7, None
            mgr.entries[key] = NS(operation=op, metadata_layout=("conv", width))
    peer = mgr.capture_inventory(layout)
    del peer[Mode.FULL, 2]
    peer[Mode.FULL, 4] = set()
    monkeypatch.setattr(parallel_graph, "get_tp_group", lambda: NS(cpu_group=123))

    def gather(peers, local, *, group):
        assert group == 123 and len(peers) == 2 and local
        peers[:] = [local, (local[0], peer)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    assert parallel_graph.coordinate_tp_graphs(runner, mgr, layout)
    assert mgr.full_decode_sizes == (1,)
    spans = (LoopSpan("a", 13, 1, 0), LoopSpan("b", 17, 1, 0))
    for rows, expected in ((1, Mode.FULL), (2, Mode.NONE)):
        plan = LoopSchedulerOutput.for_step(LoopOp.CORE, spans[:rows])
        [(step, desc)] = bind_dispatch(mgr, plan)
        assert desc.cg_mode is step.cudagraph_mode_override is expected


@pytest.mark.parametrize(
    "computed,pcp,eligible", [(6, False, True), (0, False, False), (6, True, False)]
)
@pytest.mark.parametrize("op", [LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CODA])
def test_native_mrv2_admits_extension_on_existing_kv(graph_config, computed, pcp, eligible, op):
    cfg, _ = graph_config
    mgr = LoopCudaGraphManager(cfg, Mode.FULL_DECODE_ONLY)
    mgr.full_decode_sizes = (1, 2, 4)
    runner = NS(
        _loop_cudagraph_manager=mgr,
        dp_size=1,
        parallel_config=cfg.parallel_config,
        vllm_config=cfg,
        decode_query_len=1,
        use_pp=False,
        pcp_manager=object() if pcp else None,
        fast_prefill=None,
        _decode_pipeline=False,
        model=NS(),
        dcp_size=1,
        ubatch_runner=None,
        speculator=None,
        req_states=NS(
            num_computed_tokens_np=np.array([26, computed]),
            req_id_to_index={"extension": 1, "active": 0},
            prefill_len=NS(np=np.array([8, 7])),
            num_computed_prefill_tokens=np.array([8, computed]),
        ),
    )
    spans = (LoopSpan("extension", 6, 1, 0, prefill=True), LoopSpan("active", 26, 1, 0))
    out = LoopSchedulerOutput.for_step(op, spans)
    if op is LoopOp.PRELUDE:
        req = request("extension", prompt=list(range(7)))
        req.num_computed_tokens = 6
        out.scheduled_new_reqs.append(
            NewRequestData.from_request(req, ([1, 2],), list(req.all_token_ids))
        )
    step = LoopExecution(op, spans, {}, {}, mgr)
    runner.kv_connector = TransferOnlyKVConnector(Mock())
    token = loop_execution.set(step)
    builder = LoopInputBuilder()
    try:
        batch, query = builder.gather_batch_req_state(runner, out, False)
        desc = BatchExecutionDescriptor(Mode.NONE, 2, 2)
        if not eligible:
            with pytest.raises(RuntimeError, match="local rows"):
                builder._prepare_input_layout(runner, step, batch, desc, 0)
            return
        actual, rows, _ = builder._prepare_input_layout(runner, step, batch, desc, 0)
        assert actual.cg_mode is Mode.FULL
        assert query == 1 and batch is not None and batch.has_prefill
        assert batch.prefill_runs_as_decode_np is not None
        assert [
            k for k, b in zip(batch.req_ids, batch.prefill_runs_as_decode_np, strict=True) if b
        ] == ["extension"]
        assert step.is_uniform_decode and mgr.mode_for(step) is Mode.FULL
        assert step.spans[0].prefill
        # Row order may differ, but ownership must agree through the final Coda.
        step.spans = tuple(reversed(spans))
        assert builder._resolve_input_rows(runner, step, batch, 0)[0] == rows
        stale = batch._replace(is_prefilling_np=~batch.is_prefilling_np)
        bad, _ = builder._resolve_input_rows(runner, step, stale, 0)
        assert bad is None
        with pytest.raises(RuntimeError, match="local rows"):
            builder._check_graph_rows(runner, step, stale, bad, transfer=True)
        cfg.parallel_config.tensor_parallel_size = 2
        builder.tp_graph_padding = True
        with pytest.raises(SystemExit, match="local rows"):
            builder._check_graph_rows(runner, step, stale, bad, transfer=True)
    finally:
        loop_execution.reset(token)


@pytest.mark.parametrize(
    "change",
    [
        {"chunk_id": 1},
        {"token_start": 0},
        {"token_start": 5},
        {"token_count": 2},
        {"explicit_position": True},
        {"prefill": False},
    ],
)
def test_imported_token_replay_requires_first_exact_suffix(engines, change):
    from dataclasses import replace

    p, d = engines
    prepare(engines)
    d.schedule()
    acknowledge(d, finished_recving={"dest"})
    acknowledge(p, finished_sending={"source"})
    first = d.schedule()
    assert first.force_eager and first.scheduled_new_reqs
    complete(d, first)
    step = d.schedule()
    assert not step.force_eager and step.op is LoopOp.CORE
    trial = LoopSchedulerOutput.for_step(step.op, (replace(step.spans[0], **change),))
    assert not d._can_replay_dispatch(trial)


@pytest.mark.parametrize("field", ["preempted_req_ids", "finished_req_ids"])
def test_decode_rejects_a_removed_row_without_new_installs(engines, field):
    _, d = engines
    prepare(engines)
    d.schedule()
    acknowledge(d, finished_recving={"dest"})
    complete(d, d.schedule())
    step = d.schedule()
    assert not step.force_eager and not step.scheduled_new_reqs
    step.finished_req_ids = {"unrelated"}
    assert d._can_replay_dispatch(step)
    setattr(step, field, {"dest"})
    assert not d._can_replay_dispatch(step)


def test_decode_eligibility_rejects_an_inconsistent_token_total(engines):
    p, d = engines
    prepare(engines)
    d.schedule()
    acknowledge(d, finished_recving={"dest"})
    acknowledge(p, finished_sending={"source"})
    complete(d, d.schedule())
    step = d.schedule()
    assert not step.force_eager
    step.total_num_scheduled_tokens += 1
    assert not d._can_replay_dispatch(step)


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("live,padded", [(1, 1), (3, 4), (5, 8), (9, None)])
def test_decode_padding_uses_only_captured_width_and_live_slots(graph_config, tp, live, padded):
    cfg, _ = graph_config
    cfg.parallel_config.tensor_parallel_size = tp
    mgr = LoopCudaGraphManager(cfg, Mode.FULL_DECODE_ONLY)
    mgr.full_decode_sizes = (1, 2, 4, 8)
    spans = tuple(LoopSpan(str(i), 64 + i, 1, 0, prefill=i == 0) for i in range(live))
    plan = LoopSchedulerOutput.for_step(LoopOp.CORE, spans)
    [(step, actual)] = bind_dispatch(mgr, plan)
    if padded is None:
        assert actual.cg_mode is Mode.NONE and step.cudagraph_manager is None
    else:
        assert actual.cg_mode is Mode.FULL
        assert actual.num_tokens == actual.num_reqs == padded
        assert step.is_uniform_decode and step.spans[0].prefill
    assert plan.total_num_scheduled_tokens == len(plan.spans) == live
    assert plan.num_scheduled_tokens == {s.request_id: 1 for s in spans}


def test_padding_skips_transfer_and_worker_install_then_covers_committed_suffix(
    graph_config,
    scheduler_config_factory,
):
    cfg, kv = graph_config
    producer, p_kv = config_for(scheduler_config_factory, "kv_producer", tp=1)
    p = InklingNixlScheduler(producer, p_kv, None, 4, 4)
    d = InklingNixlScheduler(cfg, kv, None, 4, 4)
    try:
        req = prepare((p, d), length=16)
        plan = d.schedule()
        assert not plan.spans
        source = plan.kv_connector_metadata.reqs_to_recv["dest"]
        assert len(source.local_block_ids[0]) == 4
        acknowledge(d, finished_recving={"dest"})
        acknowledge(p, finished_sending={"source"})
        for i in range(2):
            for j in range(d.layout.num_loops + 2):
                plan = d.schedule()
                assert plan.force_eager == (i == j == 0)
                assert plan.total_num_scheduled_tokens == 1
                assert plan.spans[0].token_start == 16 + i
                assert plan.spans[0].prefill == (i == 0)
                assert len(d._kv_cache_manager.get_block_ids("dest")[0]) == 5
                complete(d, plan, 17 + i)
        assert list(req.output_token_ids) == [17, 18]
    finally:
        d.shutdown()
        p.shutdown()


@pytest.mark.parametrize("length", [1, 15, 16, 17, 33])
def test_producer_replays_only_owned_chunks_and_publishes_after_last_coda(
    scheduler_config_factory, length
):
    cfg, kv = config_for(scheduler_config_factory, "kv_producer", max_num_batched_tokens=16)
    cfg.model_config.enforce_eager = False
    cfg.compilation_config.cudagraph_mode = Mode.PIECEWISE
    p = InklingNixlScheduler(cfg, kv, None, 4, 4)
    try:
        req = request("source", prompt=list(range(length)), max_tokens=1)
        req.kv_transfer_params = {"do_remote_decode": True}
        p.add_request(req)
        for start in range(0, length, 16):
            for op in (LoopOp.PRELUDE, *[LoopOp.CORE] * p.layout.num_loops, LoopOp.CODA):
                plan = p.schedule()
                if plan.kv_connector_metadata is not None:
                    # The connector announces the allocation before the first Core.
                    assert not plan.spans
                    assert not plan.kv_connector_metadata.reqs_to_send
                    complete(p, plan)
                    plan = p.schedule()
                assert plan.op is op and not p._sending
                assert not plan.force_eager
                assert plan.kv_connector_metadata is None
                (span,) = plan.spans
                assert span.prefill and span.token_start == start
                assert span.token_end == min(start + 16, length)
                result = complete(p, plan, 42)
                if not req.is_finished():
                    assert not result and not p._sending
        assert req.is_finished() and list(req.output_token_ids) == [42]
        assert result[0].outputs[0].kv_transfer_params["remote_num_tokens"] == length
        send = p.schedule()
        assert send.kv_connector_metadata.reqs_to_send and not send.spans
        assert p.has_request(req.request_id)
        acknowledge(p, finished_sending={req.request_id})
        assert not p.has_request(req.request_id)
        local = request("local", prompt=[11, 12, 13], max_tokens=1)
        p.add_request(local)
        for _ in range(p.layout.num_loops + 2):
            plan = p.schedule()
            assert plan.force_eager
            complete(p, plan, 43)
        assert list(local.output_token_ids) == [43]
    finally:
        p.shutdown()


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize(
    "lengths,physical", [((1,), 8), ((3, 2), 8), ((8,), 8), ((4, 5), 16), ((13, 4), None)]
)
def test_padded_prefill_uses_total_tokens_and_preserves_logical_spans(
    graph_config, tp, lengths, physical
):
    cfg, _ = graph_config
    cfg.parallel_config.tensor_parallel_size = tp
    cfg.compilation_config.cudagraph_mode = Mode.PIECEWISE
    mgr = LoopCudaGraphManager(cfg, Mode.PIECEWISE)
    mgr.piecewise_sizes = (8, 16)
    spans = tuple(LoopSpan(str(i), 16, n, 0, prefill=True) for i, n in enumerate(lengths))
    plan = LoopSchedulerOutput.for_step(LoopOp.CORE, spans)
    [(step, actual)] = bind_dispatch(mgr, plan)
    if physical is None:
        assert actual.cg_mode is Mode.NONE and step.cudagraph_manager is None
    else:
        assert actual.cg_mode is Mode.PIECEWISE and actual.num_tokens == physical
        assert actual.num_reqs is None and not step.is_uniform_decode
    assert plan.total_num_scheduled_tokens == sum(lengths) and step.spans == spans


def test_prefill_rejects_inconsistent_plan_and_local_rows(graph_config, scheduler_config_factory):
    from dataclasses import replace

    cfg, kv = config_for(scheduler_config_factory, "kv_producer")
    cfg.model_config.enforce_eager = False
    cfg.compilation_config.cudagraph_mode = Mode.PIECEWISE
    p = InklingNixlScheduler(cfg, kv, None, 4, 4)
    try:
        req = request("a", prompt=[1, 2, 3], max_tokens=1)
        req.kv_transfer_params = {"do_remote_decode": True}
        p.add_request(req)
        plan = p.schedule()
        assert not plan.force_eager
        assert not p._can_replay_dispatch(replace(plan, total_num_scheduled_tokens=4))
        assert not p._can_replay_dispatch(
            replace(plan, spans=(replace(plan.spans[0], prefill=False),))
        )
        req.num_preemptions = 1
        assert not p._can_replay_dispatch(plan)
        mgr = LoopCudaGraphManager(cfg, Mode.PIECEWISE)
        mgr.piecewise_sizes = (8,)
        with pytest.raises(SystemExit, match="incompatible local rows"):
            bind_dispatch(mgr, plan, corrupt=True)
    finally:
        p.shutdown()


@pytest.mark.parametrize("decode", [True, False])
@pytest.mark.parametrize("veto", [False, True])
@pytest.mark.parametrize("width", [3, 4, 5])
def test_bind_never_rounds_again_or_promotes_an_eager_step(
    graph_config, monkeypatch, decode, veto, width
):
    cfg, _ = graph_config
    cfg.parallel_config.tensor_parallel_size = 2
    mgr = LoopCudaGraphManager(cfg, Mode.FULL_DECODE_ONLY if decode else Mode.PIECEWISE)
    mgr.full_decode_sizes = mgr.piecewise_sizes = (2, 4)
    spans = tuple(LoopSpan(str(i), 6, 1, 0, prefill=not decode) for i in range(width))
    output = LoopSchedulerOutput.for_step(LoopOp.CORE, spans)
    output.force_eager = veto
    lookup = mgr.get_padded_num_reqs if decode else mgr.padded_piecewise_size
    count = Mock(wraps=lookup)
    mgr.get_padded_num_reqs = mgr.padded_piecewise_size = count
    resolve = LoopInputBuilder._resolve_input_rows

    def check_order(*args, **kwargs):
        assert count.call_count == int(not veto)
        count.side_effect = AssertionError("second width selection")
        return resolve(*args, **kwargs)

    monkeypatch.setattr(LoopInputBuilder, "_resolve_input_rows", check_order)
    [(step, actual)] = bind_dispatch(mgr, output)
    assert count.call_count == int(not veto)
    if veto or width > 4:
        assert actual.cg_mode is Mode.NONE and step.cudagraph_manager is None
    else:
        assert actual.cg_mode is (Mode.FULL if decode else Mode.PIECEWISE)
        assert actual.num_tokens == 4
    assert output.total_num_scheduled_tokens == width


def test_transfer_requires_single_group_and_coordinated_tp(graph_config):
    cfg, _ = graph_config
    cfg.parallel_config.tensor_parallel_size = 2
    mgr = LoopCudaGraphManager(cfg, Mode.FULL_DECODE_ONLY)
    mgr.full_decode_sizes = (1, 2)
    spans = (LoopSpan("a", 17, 1, 0), LoopSpan("b", 18, 1, 1))
    split = bind_dispatch(mgr, LoopSchedulerOutput.for_step(LoopOp.CORE, spans))
    assert len(split) == 2 and all(step.cudagraph_manager is None for step, _ in split)
    out = LoopSchedulerOutput.for_step(LoopOp.CORE, spans[:1])
    [(step, desc)] = bind_dispatch(mgr, out, coordinated=False)
    assert step.cudagraph_manager is None and desc.cg_mode is Mode.NONE
    with pytest.raises(SystemExit, match="TP graph replay failed"):
        bind_dispatch(mgr, out, corrupt=True)
