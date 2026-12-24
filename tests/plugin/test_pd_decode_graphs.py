"""CPU scheduler and graph-contract tests. No simulated GPU transfer claims."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode as Mode
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from tests.plugin._scheduler_helpers import complete, request
from tests.plugin.test_pd_nixl import acknowledge, config_for, export, prepare
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.core.pd_nixl import InklingNixlScheduler
from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
from vllm_rlt.worker.input_batch import LoopInputBuilder
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution
from vllm_rlt.worker.model_runner import LoopModelRunner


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


def test_decode_replay_starts_after_admission(engines):
    p, d = engines
    req = prepare(engines)
    control = d.schedule()
    assert control.kv_connector_metadata.reqs_to_recv and not control.transfer_replay
    assert not d.schedule().spans
    acknowledge(d, finished_recving={"dest"})
    acknowledge(p, finished_sending={"source"})
    for token in (13, 14, 15):
        for op in (LoopOp.PRELUDE, *[LoopOp.CORE] * d.layout.num_loops, LoopOp.CODA):
            out = d.schedule()
            assert out.op is op
            assert out.transfer_replay == (
                None if token == 13 and op is LoopOp.PRELUDE else "exact"
            )
            assert out.spans[0].prefill == (token == 13)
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
    assert first.op is LoopOp.PRELUDE and not first.transfer_replay
    assert d._receives["late"].pages is None
    complete(d, first)

    control = d.schedule()
    assert not control.transfer_replay and not control.spans
    assert control.kv_connector_metadata.reqs_to_recv["late"].awaiting_kvs
    complete(d, control)
    core = d.schedule()
    assert core.op is LoopOp.CORE and core.transfer_replay
    assert [s.request_id for s in core.spans] == [active.request_id]
    assert core.kv_connector_metadata is None
    complete(d, core)

    d.finish_requests("late", RequestStatus.FINISHED_ABORTED)
    assert d._receives["late"].pages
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


def _plan(mgr, output, *, coordinated=True, single_group=True):
    builder = LoopInputBuilder()
    builder.tp_graph_padding = coordinated
    step = LoopExecution(output.op, output.spans, {}, {}, mgr)
    builder.plan_transfer_graph(step, output, single_group=single_group)
    return step


def test_exact_width_or_eager_and_no_local_fallback(graph_config):
    cfg, _ = graph_config
    mgr = LoopCudaGraphManager(cfg, Mode.FULL_DECODE_ONLY)
    mgr.full_decode_sizes = (1, 2, 4)
    for rows in (1, 2, 3, 4):
        spans = tuple(LoopSpan(str(j), 7, 1, 0) for j in range(rows))
        out = LoopSchedulerOutput.for_step(LoopOp.PRELUDE, spans)
        assert _plan(mgr, out).cudagraph_manager is None
        out.transfer_replay = "exact"
        step = _plan(mgr, out)
        assert (step.cudagraph_manager is mgr) == (rows != 3)
    out.kv_connector_metadata = object()
    with pytest.raises(RuntimeError, match="transfer"):
        _plan(mgr, out)
    step.cudagraph_mode_override = Mode.FULL
    fn = Mock(return_value=7)
    with pytest.raises(RuntimeError, match="Required transfer"):
        mgr._fallback(step, "key miss", fn, ())
    fn.assert_not_called()
    step = LoopExecution(LoopOp.PRELUDE, spans, {}, {}, mgr)
    step.cudagraph_mode_override = Mode.FULL
    assert mgr._fallback(step, "key miss", fn, ()) == (7, False)


@pytest.mark.parametrize("mode", [Mode.FULL_DECODE_ONLY, Mode.PIECEWISE])
@pytest.mark.parametrize("failure", ["oom", "assert", "rows", "miss"])
def test_transfer_graph_preserves_forward_errors(graph_config, mode, failure):
    cfg, _ = graph_config
    mgr = LoopCudaGraphManager(cfg, mode)
    mgr.full_decode_sizes = mgr.piecewise_sizes = (1,)
    prefill = mode is Mode.PIECEWISE
    out = LoopSchedulerOutput.for_step(LoopOp.CORE, (LoopSpan("r", 7, 1, 0, prefill=prefill),))
    out.transfer_replay = "exact"
    error = torch.OutOfMemoryError("allocation") if failure == "oom" else AssertionError("op")
    eager = Mock()

    def forward(output):
        step = loop_execution.get()
        rows = None if failure == "rows" else (("r", 0, 7, 1, prefill),)
        step.transfer_graph.bind(
            cfg,
            step,
            NS(num_tokens=1, decode_graph_eligible=True),
            BatchExecutionDescriptor(Mode.NONE, 1, 1),
            rows,
        )
        if failure == "miss":
            return mgr._fallback(step, "key miss", eager, ())
        raise error

    runner = NS(vllm_config=cfg, _submit_forward=forward)
    if failure in ("rows", "miss"):
        reason = "incompatible local rows" if failure == "rows" else "key miss"
        with pytest.raises(
            RuntimeError, match=f"^Required transfer graph replay failed: {reason}$"
        ):
            LoopModelRunner._execute_loop_group(runner, _plan(mgr, out), out, (), {})
    else:
        with pytest.raises(type(error)) as caught:
            LoopModelRunner._execute_loop_group(runner, _plan(mgr, out), out, (), {})
        assert caught.value is error
    cfg.parallel_config.tensor_parallel_size = 2
    with pytest.raises(SystemExit, match="TP graph replay failed"):
        LoopModelRunner._execute_loop_group(runner, _plan(mgr, out), out, (), {})
    eager.assert_not_called()
    assert loop_execution.get() is None


def test_transfer_tp_intersection_keeps_complete_shared_buckets(graph_config, monkeypatch):
    from tests.plugin.test_cuda_graph_execution import _tp_runner
    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.worker import parallel_graph
    from vllm_rlt.worker.kv_transfer import TransferOnlyKVConnector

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


@pytest.mark.parametrize(
    "computed,pcp,eligible", [(6, False, True), (0, False, False), (6, True, False)]
)
@pytest.mark.parametrize("op", [LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CODA])
def test_native_mrv2_admits_extension_on_existing_kv(graph_config, computed, pcp, eligible, op):
    import numpy as np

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
    out.transfer_replay = "exact"
    if op is LoopOp.PRELUDE:
        req = request("extension", prompt=list(range(7)))
        req.num_computed_tokens = 6
        out.scheduled_new_reqs.append(
            NewRequestData.from_request(req, ([1, 2],), list(req.all_token_ids))
        )
    step = _plan(mgr, out)
    token = loop_execution.set(step)
    builder = LoopInputBuilder()
    try:
        batch, query = builder.gather_batch_req_state(runner, out, False)
        desc = BatchExecutionDescriptor(Mode.NONE, 2, 2)
        rows, _ = builder._resolve_input_rows(runner, step, batch, 0)
        if not eligible:
            with pytest.raises(RuntimeError, match="local rows"):
                builder._pad_graph_inputs(runner, step, batch, desc, rows)
            return
        assert builder._pad_graph_inputs(runner, step, batch, desc, rows).cg_mode is Mode.FULL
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
            builder._pad_graph_inputs(runner, step, stale, desc, bad)
        cfg.parallel_config.tensor_parallel_size = 2
        builder.tp_graph_padding = True
        with pytest.raises(SystemExit, match="local rows"):
            builder._pad_graph_inputs(runner, step, stale, desc, bad)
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
    assert not first.transfer_replay and first.scheduled_new_reqs
    complete(d, first)
    step = d.schedule()
    assert step.transfer_replay and step.op is LoopOp.CORE
    trial = LoopSchedulerOutput.for_step(step.op, (replace(step.spans[0], **change),))
    d._graph_policy.authorize(trial, d._request_states, d._receives)
    assert trial.transfer_replay is None


@pytest.mark.parametrize("field", ["preempted_req_ids", "finished_req_ids"])
def test_decode_rejects_a_removed_row_without_new_installs(engines, graph_config, field):
    _, d = engines
    prepare(engines)
    d.schedule()
    acknowledge(d, finished_recving={"dest"})
    complete(d, d.schedule())
    step = d.schedule()
    assert step.transfer_replay == "exact" and not step.scheduled_new_reqs
    cfg, _ = graph_config
    mgr = LoopCudaGraphManager(cfg, Mode.FULL_DECODE_ONLY)
    mgr.full_decode_sizes = (1,)
    step.finished_req_ids = {"unrelated"}
    d._graph_policy.authorize(step, d._request_states, d._receives)
    assert step.transfer_replay == "exact"
    setattr(step, field, {"dest"})
    with pytest.raises(RuntimeError, match="decode geometry"):
        _plan(mgr, step)
    d._graph_policy.authorize(step, d._request_states, d._receives)
    assert step.transfer_replay is None


def test_decode_eligibility_rejects_an_inconsistent_token_total(engines):
    p, d = engines
    prepare(engines)
    d.schedule()
    acknowledge(d, finished_recving={"dest"})
    acknowledge(p, finished_sending={"source"})
    complete(d, d.schedule())
    step = d.schedule()
    assert step.transfer_replay == "exact"
    step.total_num_scheduled_tokens += 1
    d._graph_policy.authorize(step, d._request_states, d._receives)
    assert step.transfer_replay is None


@pytest.mark.parametrize("bad", ["true", 1, None, [], {}])
def test_padding_requires_explicit_boolean(graph_config, bad):
    cfg, kv = graph_config
    cfg.kv_transfer_config.kv_connector_extra_config["rlt_graph_padding"] = bad
    with pytest.raises(ValueError, match="rlt_graph_padding"):
        InklingNixlScheduler(cfg, kv, None, 4, 4)


def test_eager_does_not_silently_accept_padding(graph_config):
    cfg, kv = graph_config
    cfg.model_config.enforce_eager = True
    cfg.kv_transfer_config.kv_connector_extra_config["rlt_graph_padding"] = True
    with pytest.raises(ValueError, match="rlt_graph_padding"):
        InklingNixlScheduler(cfg, kv, None, 4, 4)


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("live,padded", [(1, 1), (3, 4), (5, 8), (9, None)])
def test_decode_padding_uses_only_captured_width_and_live_slots(graph_config, tp, live, padded):
    cfg, _ = graph_config
    cfg.parallel_config.tensor_parallel_size = tp
    mgr = LoopCudaGraphManager(cfg, Mode.FULL_DECODE_ONLY)
    mgr.full_decode_sizes = (1, 2, 4, 8)
    runner = NS(
        dp_size=1, parallel_config=cfg.parallel_config, vllm_config=cfg, _loop_cudagraph_manager=mgr
    )
    builder = LoopInputBuilder()
    builder.tp_graph_padding = tp > 1
    spans = tuple(LoopSpan(str(i), 64 + i, 1, 0, prefill=i == 0) for i in range(live))
    plan = LoopSchedulerOutput.for_step(LoopOp.CORE, spans)
    plan.transfer_replay = "padded"
    rows = tuple((s.request_id, i, s.token_start, 1, s.prefill) for i, s in enumerate(spans))
    batch = NS(num_tokens=live, has_prefill=True, decode_graph_eligible=True)
    desc = BatchExecutionDescriptor(Mode.NONE, live, live)
    step = LoopExecution(LoopOp.CORE, spans, {}, {}, mgr)
    builder.plan_transfer_graph(step, plan, single_group=True)
    actual = builder._pad_graph_inputs(runner, step, batch, desc, rows)
    if padded is None:
        assert actual is desc and step.cudagraph_manager is None
    else:
        assert actual.cg_mode is Mode.FULL
        assert actual.num_tokens == actual.num_reqs == padded
        assert step.is_uniform_decode and step.spans[0].prefill
    assert plan.total_num_scheduled_tokens == len(plan.spans) == len(rows) == live
    assert plan.num_scheduled_tokens == {s.request_id: 1 for s in spans}


def test_padding_skips_transfer_and_worker_install_then_covers_committed_suffix(
    graph_config,
    scheduler_config_factory,
):
    cfg, kv = graph_config
    cfg.kv_transfer_config.kv_connector_extra_config["rlt_graph_padding"] = True
    producer, p_kv = config_for(scheduler_config_factory, "kv_producer", tp=1)
    p = InklingNixlScheduler(producer, p_kv, None, 4, 4)
    d = InklingNixlScheduler(cfg, kv, None, 4, 4)
    try:
        req = prepare((p, d), length=16)
        plan = d.schedule()
        assert plan.transfer_replay is None
        source = plan.kv_connector_metadata.reqs_to_recv["dest"]
        assert len(source.local_block_ids[0]) == 4
        acknowledge(d, finished_recving={"dest"})
        acknowledge(p, finished_sending={"source"})
        for i in range(2):
            for j in range(d.layout.num_loops + 2):
                plan = d.schedule()
                assert plan.transfer_replay == (None if i == j == 0 else "padded")
                assert plan.total_num_scheduled_tokens == 1
                assert plan.spans[0].token_start == 16 + i
                assert plan.spans[0].prefill == (i == 0)
                assert len(d._kv_cache_manager.get_block_ids("dest")[0]) == 5
                complete(d, plan, 17 + i)
        assert list(req.output_token_ids) == [17, 18]
    finally:
        d.shutdown()
        p.shutdown()


@pytest.mark.parametrize("padding", [False, True])
@pytest.mark.parametrize("length", [1, 15, 16, 17, 33])
def test_producer_replays_only_owned_chunks_and_publishes_after_last_coda(
    scheduler_config_factory, padding, length
):
    cfg, kv = config_for(scheduler_config_factory, "kv_producer", max_num_batched_tokens=16)
    cfg.model_config.enforce_eager = False
    cfg.compilation_config.cudagraph_mode = Mode.PIECEWISE
    cfg.kv_transfer_config.kv_connector_extra_config["rlt_graph_padding"] = padding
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
                    assert not plan.spans and not plan.transfer_replay
                    assert not plan.kv_connector_metadata.reqs_to_send
                    complete(p, plan)
                    plan = p.schedule()
                assert plan.op is op and not p._sending
                assert plan.transfer_replay == ("padded" if padding else "exact")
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
        assert send.kv_connector_metadata.reqs_to_send and not send.transfer_replay
        assert p.has_request(req.request_id)
        acknowledge(p, finished_sending={req.request_id})
        assert not p.has_request(req.request_id)
        local = request("local", prompt=[11, 12, 13], max_tokens=1)
        p.add_request(local)
        for _ in range(p.layout.num_loops + 2):
            plan = p.schedule()
            assert not plan.transfer_replay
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
    runner = NS(
        dp_size=1, parallel_config=cfg.parallel_config, vllm_config=cfg, _loop_cudagraph_manager=mgr
    )
    builder = LoopInputBuilder()
    builder.tp_graph_padding = tp > 1
    spans = tuple(LoopSpan(str(i), 16, n, 0, prefill=True) for i, n in enumerate(lengths))
    plan = LoopSchedulerOutput.for_step(LoopOp.CORE, spans)
    plan.transfer_replay = "exact"
    live = sum(lengths)
    assert (_plan(mgr, plan).cudagraph_manager is mgr) == (live in mgr.piecewise_sizes)
    plan.transfer_replay = "padded"
    rows = tuple((s.request_id, i, s.token_start, s.token_count, True) for i, s in enumerate(spans))
    batch = NS(num_tokens=live, has_prefill=True, decode_graph_eligible=live == 1)
    desc = BatchExecutionDescriptor(Mode.NONE, live, len(spans))
    step = LoopExecution(plan.op, spans, {}, {}, mgr)
    builder.plan_transfer_graph(step, plan, single_group=True)
    actual = builder._pad_graph_inputs(runner, step, batch, desc, rows)
    if physical is None:
        assert actual is desc and step.cudagraph_manager is None
    else:
        assert actual.cg_mode is Mode.PIECEWISE and not step.is_uniform_decode
        assert actual.num_tokens == physical and actual.num_reqs is None
    assert plan.total_num_scheduled_tokens == live
    assert plan.num_scheduled_tokens == {str(i): n for i, n in enumerate(lengths)}
    assert step.spans == spans


def test_prefill_rejects_inconsistent_plan_and_local_rows(graph_config):
    cfg, _ = graph_config
    cfg.compilation_config.cudagraph_mode = Mode.PIECEWISE
    mgr = LoopCudaGraphManager(cfg, Mode.PIECEWISE)
    mgr.piecewise_sizes = (8,)
    span = LoopSpan("a", 0, 3, 0, prefill=True)
    mixed = LoopSchedulerOutput.for_step(LoopOp.CORE, (span, LoopSpan("b", 3, 1, 0)))
    mixed.transfer_replay = "padded"
    with pytest.raises(RuntimeError, match="prefill geometry"):
        _plan(mgr, mixed)
    plan = LoopSchedulerOutput.for_step(LoopOp.CORE, (span,))
    plan.transfer_replay = "padded"
    plan.total_num_scheduled_tokens += 1
    with pytest.raises(RuntimeError, match="prefill geometry"):
        _plan(mgr, plan)
    plan.total_num_scheduled_tokens -= 1
    runner = NS(
        dp_size=1, parallel_config=cfg.parallel_config, vllm_config=cfg, _loop_cudagraph_manager=mgr
    )
    step = _plan(mgr, plan)
    with pytest.raises(RuntimeError, match="incompatible local rows"):
        LoopInputBuilder()._pad_graph_inputs(
            runner,
            step,
            NS(num_tokens=3),
            BatchExecutionDescriptor(Mode.NONE, 3, 1),
            (("a", 0, 0, 3, False),),
        )


@pytest.mark.parametrize("decode", [True, False])
@pytest.mark.parametrize("policy", ["exact", "padded", None])
@pytest.mark.parametrize("width", [3, 4])
def test_bind_never_rounds_again_or_promotes_an_eager_step(
    graph_config, monkeypatch, decode, policy, width
):
    from vllm_rlt.worker import transfer_graph

    cfg, _ = graph_config
    cfg.parallel_config.tensor_parallel_size = 2
    mgr = LoopCudaGraphManager(cfg, Mode.FULL_DECODE_ONLY if decode else Mode.PIECEWISE)
    mgr.full_decode_sizes = mgr.piecewise_sizes = (2, 4)
    spans = tuple(LoopSpan(str(i), 6, 1, 0, prefill=not decode) for i in range(width))
    output = LoopSchedulerOutput.for_step(LoopOp.CORE, spans)
    output.transfer_replay = policy
    rows = tuple((s.request_id, i, 6, 1, s.prefill) for i, s in enumerate(spans))
    batch = NS(num_tokens=width, decode_graph_eligible=decode, has_prefill=not decode)
    count = Mock(wraps=transfer_graph.get_padded_size)
    monkeypatch.setattr(transfer_graph, "get_padded_size", count)
    step = _plan(mgr, output)
    assert count.call_count == int(policy == "padded")
    # A late lookup here would reclassify exact misses or widen an approved step.
    count.side_effect = AssertionError("second width selection")
    mgr.get_padded_num_reqs = mgr.padded_piecewise_size = count
    runner = NS(vllm_config=cfg, _loop_cudagraph_manager=mgr)
    desc = BatchExecutionDescriptor(Mode.NONE, width, width)
    actual = LoopInputBuilder()._pad_graph_inputs(runner, step, batch, desc, rows)
    if policy is None or (policy == "exact" and width == 3):
        assert actual is desc and step.cudagraph_manager is None
    else:
        assert actual.cg_mode is (Mode.FULL if decode else Mode.PIECEWISE)
        assert actual.num_tokens == 4
    assert output.total_num_scheduled_tokens == width


def test_transfer_plan_requires_single_group_and_coordinated_tp(graph_config):
    cfg, _ = graph_config
    cfg.parallel_config.tensor_parallel_size = 2
    mgr = LoopCudaGraphManager(cfg, Mode.FULL_DECODE_ONLY)
    mgr.full_decode_sizes = (1,)
    out = LoopSchedulerOutput.for_step(LoopOp.CORE, (LoopSpan("a", 17, 1, 0),))
    out.transfer_replay = "padded"
    assert _plan(mgr, out, single_group=False).cudagraph_manager is None
    assert _plan(mgr, out, coordinated=False).cudagraph_manager is None
    step = _plan(mgr, out)
    assert step.cudagraph_manager is mgr
    runner = NS(vllm_config=cfg, _loop_cudagraph_manager=mgr)
    with pytest.raises(SystemExit, match="TP graph replay failed"):
        LoopInputBuilder()._pad_graph_inputs(
            runner, step, NS(num_tokens=1), BatchExecutionDescriptor(Mode.NONE, 1, 1), None
        )
