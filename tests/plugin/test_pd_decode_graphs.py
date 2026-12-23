"""CPU scheduler and graph-contract tests. No simulated GPU transfer claims."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode as Mode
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
    with pytest.raises(ValueError, match="Inkling"):
        InklingNixlScheduler(cfg, kv, None, 4, 4)


def test_exact_width_or_eager_and_no_local_fallback(graph_config):
    cfg, _ = graph_config
    mgr = LoopCudaGraphManager(cfg, Mode.FULL_DECODE_ONLY)
    mgr.isolated_transfer = True
    mgr.full_decode_sizes = (1, 2, 4)
    for rows in (1, 2, 3, 4):
        spans = tuple(LoopSpan(str(j), 7, 1, 0) for j in range(rows))
        out = LoopSchedulerOutput.for_step(LoopOp.PRELUDE, spans)
        assert not mgr.can_replay_transfer(out)
        out.transfer_replay = "exact"
        assert mgr.can_replay_transfer(out) == (rows != 3)
    out.kv_connector_metadata = object()
    with pytest.raises(RuntimeError, match="transfer"):
        mgr.can_replay_transfer(out)
    step = LoopExecution(LoopOp.PRELUDE, spans, {}, {}, mgr)
    step.cudagraph_mode_override = Mode.FULL
    fn = Mock(return_value=7)
    with pytest.raises(RuntimeError, match="Required transfer"):
        mgr._fallback(step, "key miss", fn, ())
    fn.assert_not_called()
    mgr.isolated_transfer = False
    assert mgr._fallback(step, "key miss", fn, ()) == (7, False)


def test_transfer_tp_intersection_keeps_complete_shared_buckets(graph_config, monkeypatch):
    from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR

    from tests.plugin.test_cuda_graph_execution import _tp_runner
    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.worker import parallel_graph

    cfg, _ = graph_config
    runner = _tp_runner()
    runner.vllm_config.kv_transfer_config = cfg.kv_transfer_config
    assert not parallel_graph._supports_tp_graphs(runner)
    mgr = LoopCudaGraphManager(cfg, Mode.FULL_DECODE_ONLY)
    mgr.isolated_transfer = True
    mgr.full_decode_sizes = (1, 2, 4)
    runner._loop_cudagraph_manager = mgr
    runner._transfer = object()
    runner.kv_connector = object()
    assert not parallel_graph._supports_tp_graphs(runner)
    runner.kv_connector = NO_OP_KV_CONNECTOR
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
def test_native_mrv2_admits_extension_on_existing_kv(graph_config, computed, pcp, eligible):
    import numpy as np

    cfg, _ = graph_config
    mgr = LoopCudaGraphManager(cfg, Mode.FULL_DECODE_ONLY)
    mgr.isolated_transfer = True
    mgr.full_decode_sizes = (1, 2, 4)
    runner = NS(
        _loop_cudagraph_manager=mgr,
        dp_size=1,
        parallel_config=cfg.parallel_config,
        vllm_config=cfg,
        decode_query_len=1,
        use_pp=False,
        pcp_manager=object() if pcp else None,
        req_states=NS(
            req_id_to_index={"extension": 1, "active": 0},
            prefill_len=NS(np=np.array([8, 7])),
            num_computed_prefill_tokens=np.array([8, computed]),
        ),
    )
    spans = (LoopSpan("extension", 6, 1, 0, prefill=True), LoopSpan("active", 26, 1, 0))
    out = LoopSchedulerOutput.for_step(LoopOp.CORE, spans)
    out.transfer_replay = "exact"
    step = LoopExecution(LoopOp.CORE, spans, {}, {}, mgr)
    token = loop_execution.set(step)
    builder = LoopInputBuilder()
    try:
        batch, query = builder.gather_batch_req_state(runner, out, False)
        desc = BatchExecutionDescriptor(Mode.NONE, 2, 2)
        rows = (("extension", 1, 6, 1, True), ("active", 0, 26, 1, False))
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
    assert not d._can_replay_decode(trial)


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
    mgr.isolated_transfer = True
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
    selected = mgr if mgr.can_replay_transfer(plan) else None
    step = LoopExecution(LoopOp.CORE, spans, {}, {}, selected)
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
