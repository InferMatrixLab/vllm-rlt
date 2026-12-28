"""An MP step preserves the scheduler receipt and the native future queue."""

from collections import deque
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

pytest.importorskip("vllm")

from vllm.config import ParallelConfig
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.executor.multiproc_executor import FutureWrapper, MultiprocExecutor, WorkerProc
from vllm.v1.outputs import ModelRunnerOutput

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.core.output import LoopModelRunnerOutput, LoopSchedulerOutput
from vllm_rlt.worker import gpu_worker, multiproc_executor
from vllm_rlt.worker.gpu_worker import LoopWorker
from vllm_rlt.worker.multiproc_executor import LoopMultiprocExecutor


@pytest.fixture(autouse=True)
def cuda_platform(monkeypatch):
    monkeypatch.setattr(
        multiproc_executor, "current_platform", SimpleNamespace(is_cuda=lambda: True)
    )


def executor():
    mp = object.__new__(LoopMultiprocExecutor)
    mp.scheduler_config = SimpleNamespace(
        async_scheduling=True, scheduler_cls="vllm_rlt.core.async_scheduler.LoopAsyncScheduler"
    )
    mp.vllm_config = SimpleNamespace(
        scheduler_config=mp.scheduler_config,
        max_concurrent_batches=2,
        model_config=SimpleNamespace(runner_type="generate"),
        parallel_config=ParallelConfig(
            worker_cls="vllm_rlt.worker.gpu_worker.LoopWorker",
            tensor_parallel_size=2,
            distributed_executor_backend="mp",
        ),
        is_mm_encoder_only=False,
        kv_transfer_config=None,
        ec_transfer_config=None,
        speculative_config=None,
        additional_config={},
    )
    mp.kv_output_aggregator = mp.ec_output_aggregator = None
    mp.output_rank = 0
    mp.collective_rpc = Mock(side_effect=lambda *a, **kw: Future())
    return mp


def step(op=LoopOp.CORE):
    return LoopSchedulerOutput.for_step(op, [LoopSpan("a", 1, 1, 0)])


def test_loop_pass_has_one_worker_receipt():
    mp = executor()
    out = step()
    fut = mp.execute_model(out, non_block=True)
    assert mp.sample_tokens(None, non_block=True) is fut
    assert mp.collective_rpc.call_count == 1
    call = mp.collective_rpc.call_args
    assert call.args == ("execute_loop_step",)
    assert call.kwargs["args"] == (out,)
    assert call.kwargs["unique_reply_rank"] == mp.output_rank
    assert call.kwargs["non_block"]
    next_step = mp.execute_model(step(LoopOp.CODA), non_block=True)
    assert mp.sample_tokens(None, non_block=True) is next_step
    assert next_step is not fut
    fut.set_exception(RuntimeError("RPC transport failed"))
    with pytest.raises(RuntimeError, match="RPC transport failed"):
        fut.result()


def test_no_lost_receipts():
    mp = executor()
    saved = mp.execute_model(step(), non_block=True)
    with pytest.raises(RuntimeError, match="awaits"):
        mp.execute_model(step(), non_block=True)
    assert mp.sample_tokens(None, non_block=True) is saved
    assert mp._step_result is None
    assert mp.collective_rpc.call_count == 1


def assert_native_dispatch(mp, out, *, non_block=True):
    mp.execute_model(out, non_block=non_block)
    call = mp.collective_rpc.call_args
    assert call.args == ("execute_model",)
    assert call.kwargs["args"] == (out,)
    assert call.kwargs["non_block"] == non_block
    assert mp._step_result is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("op", None),
        ("total_num_scheduled_tokens", 0),
    ],
)
def test_empty_steps_use_native_rpc(field, value):
    out = step()
    setattr(out, field, value)
    assert_native_dispatch(executor(), out)


@pytest.mark.parametrize(
    "field,value",
    [("propose_draft", True), ("draft_coda", True), ("block_start", 0), ("input_token", 0)],
)
def test_drafts_in_any_row_use_native_rpc(field, value):
    mp = executor()
    mp.vllm_config.additional_config["rlt_self_speculation"] = True
    first = LoopSpan("a", 1, 1, 0)
    second = replace(first, request_id="b", **{field: value})
    assert_native_dispatch(mp, LoopSchedulerOutput.for_step(LoopOp.CORE, (first, second)))


def test_other_dispatch_contracts_use_native_rpc():
    mp = executor()
    assert_native_dispatch(mp, LoopSchedulerOutput.make_empty())
    assert_native_dispatch(mp, SchedulerOutput.make_empty())
    assert_native_dispatch(mp, step(), non_block=False)


@pytest.mark.parametrize(
    "field,value",
    [
        ("scheduler_config.async_scheduling", False),
        ("max_concurrent_batches", 1),
        ("is_mm_encoder_only", True),
        ("model_config.runner_type", "pooling"),
        ("parallel_config.worker_cls", "auto"),
        ("parallel_config.tensor_parallel_size", 1),
    ],
)
def test_explicit_executor_rechecks_the_native_queue_contract(field, value):
    mp = executor()
    cfg = mp.vllm_config
    group, _, name = field.rpartition(".")
    setattr(getattr(cfg, group) if group else cfg, name, value)
    assert_native_dispatch(mp, step())


@pytest.mark.parametrize("direct", [True, False])
def test_worker_step_uses_the_same_receipt(direct):
    worker = Mock()
    receipt = ModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[]])
    worker.execute_model.return_value = receipt if direct else None
    worker.sample_tokens.return_value = receipt
    out = step()
    assert LoopWorker.execute_loop_step(worker, out) is receipt
    worker.execute_model.assert_called_once_with(out)
    if direct:
        worker.sample_tokens.assert_not_called()
    else:
        worker.sample_tokens.assert_called_once_with(None)


def test_native_sampling_is_preserved_and_blocking_result_is_consumed(monkeypatch):
    mp = executor()
    normal = Mock()
    monkeypatch.setattr(MultiprocExecutor, "sample_tokens", normal)
    grammar = object()
    assert mp.sample_tokens(grammar, True) is normal.return_value
    normal.assert_called_once_with(grammar, True)
    receipt = ModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[3]])
    future = mp.execute_model(step(), non_block=True)
    future.set_result(receipt)
    assert mp.sample_tokens(None) is receipt
    assert mp._step_result is None


@pytest.mark.parametrize("aggregator", ["kv", "ec"])
def test_aggregation_installed_after_first_step_keeps_native_routing(aggregator, monkeypatch):
    mp = executor()
    support = Mock(wraps=multiproc_executor.can_combine_loop_steps)
    monkeypatch.setattr(multiproc_executor, "can_combine_loop_steps", support)
    cfg = mp.vllm_config
    setattr(cfg, f"{aggregator}_transfer_config", object())
    cfg.additional_config["rlt_self_speculation"] = True
    cfg.lora_config = object()
    mp.output_rank = 1
    for op in (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CODA):
        future = mp.execute_model(step(op), non_block=True)
        assert mp.sample_tokens(None, non_block=True) is future
        assert mp.collective_rpc.call_args.kwargs["unique_reply_rank"] == 1
    # Native MP must receive both halves and the actual aggregator.
    owner = object()
    attribute = f"{aggregator}_output_aggregator"
    setattr(mp, attribute, owner)
    mp.execute_model(step(), non_block=True)
    mp.sample_tokens(None, non_block=True)
    last = mp.collective_rpc.call_args_list[-2:]
    assert [call.args[0] for call in last] == ["execute_model", "sample_tokens"]
    assert all(call.kwargs[attribute] is owner for call in last)
    assert mp._step_result is None
    support.assert_called_once_with(cfg)


@pytest.mark.parametrize("depth", [2, 3])
def test_native_engine_drains_fused_step_before_deferred_grammar(depth):
    from vllm.v1.engine.core import EngineCore

    mp = executor()
    mp.vllm_config.max_concurrent_batches = depth
    first = step(LoopOp.PRELUDE)
    deferred = SchedulerOutput.make_empty()
    deferred.num_scheduled_tokens = {"other": 1}
    deferred.total_num_scheduled_tokens = 1
    deferred.pending_structured_output_tokens = deferred.has_structured_output_requests = True
    grammar = object()
    queue = deque()
    outputs = [object(), None, object()]
    futures = [FutureWrapper(queue, lambda value=value: value) for value in outputs]
    mp.collective_rpc.side_effect = futures
    engine = MagicMock(
        batch_queue=deque(),
        batch_queue_size=depth,
        model_executor=mp,
        num_executed_steps=0,
        is_pooling_model=False,
        is_mm_encoder_only=False,
        deferred_step=None,
    )
    engine.scheduler.should_schedule.side_effect = [True, True, False]
    engine.scheduler.schedule.side_effect = [first, deferred]
    engine.scheduler.get_grammar_bitmask.side_effect = [None, grammar]
    engine._wait_for_new_request.return_value = False
    engine._wait_for_output.side_effect = lambda future: future.result()
    EngineCore.step_with_batch_queue(engine)
    assert engine.batch_queue[0] == (futures[0], first, futures[0])
    EngineCore.step_with_batch_queue(engine)
    assert engine.batch_queue[0] == (futures[2], deferred, futures[1])
    EngineCore.step_with_batch_queue(engine)
    assert not queue and not engine.batch_queue and mp._step_result is None
    calls = mp.collective_rpc.call_args_list
    assert [call.args[0] for call in calls] == [
        "execute_loop_step",
        "execute_model",
        "sample_tokens",
    ]
    assert calls[-1].kwargs["args"] == (grammar,)
    assert [c.args for c in engine.scheduler.update_from_output.call_args_list] == [
        (first, outputs[0]),
        (deferred, outputs[2]),
    ]


def test_native_future_order_across_passes():
    queue = deque()
    reads = []
    first = FutureWrapper(queue, lambda: reads.append(0), response_ready=lambda: False)
    last = FutureWrapper(queue, lambda: reads.append(1), response_ready=lambda: True)
    assert not last.poll()
    assert reads == []
    last.result()
    assert first.done() and reads == [0, 1] and not queue


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("failing_hook", ["execute_model", "sample_tokens"])
def test_native_worker_cannot_drop_a_fused_failure(monkeypatch, caplog, rank, failing_hook):
    monkeypatch.setattr("vllm.v1.executor.multiproc_executor.get_watch_dog", Mock())
    worker = Mock(rank=rank)
    worker.execute_loop_step.side_effect = lambda out: LoopWorker.execute_loop_step(worker, out)
    receipt = LoopModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[]], exit_depths=(None,))
    proc = SimpleNamespace(rank=rank, worker=worker, handle_output=Mock())
    rpc = ("execute_loop_step", (step(LoopOp.PRELUDE),), {}, 0)
    worker.execute_model.return_value = None
    worker.sample_tokens.return_value = receipt
    WorkerProc._execute_worker_rpc(proc, rpc)
    if rank == 0:
        proc.handle_output.assert_called_once_with(receipt)
    else:
        proc.handle_output.assert_not_called()
    proc.handle_output.reset_mock()
    error = RuntimeError("failed on rank")
    getattr(worker, failing_hook).side_effect = error
    with pytest.raises(SystemExit, match="failed on rank") as stopped:
        WorkerProc._execute_worker_rpc(proc, rpc)
    assert stopped.value.__cause__ is error
    failures = [r for r in caplog.records if r.name == gpu_worker.logger.name]
    assert len(failures) == 1
    assert failures[0].exc_info[1] is error
    assert f"rank {rank} (op=prelude, phase={failing_hook})" in failures[0].getMessage()
    proc.handle_output.assert_not_called()


def test_non_speculative_executor_skips_draft_scan(monkeypatch):
    scan = Mock(side_effect=AssertionError("ordinary dispatch scanned the batch"))
    monkeypatch.setattr(multiproc_executor, "has_draft_work", scan)
    mp = executor()
    load = Mock(wraps=multiproc_executor.LoopRuntimeConfig.from_additional_config)
    monkeypatch.setattr(multiproc_executor.LoopRuntimeConfig, "from_additional_config", load)
    for _ in range(2):
        assert mp.can_fuse_step(step(), True)
    load.assert_called_once_with(mp.vllm_config.additional_config)
    scan.assert_not_called()


def test_loop_scheduler_rejects_grammar_before_dispatch(batch_scheduler_factory):
    from tests.plugin._scheduler_helpers import request

    scheduler = batch_scheduler_factory()
    req = request("grammar")
    req.structured_output_request = object()
    scheduler.add_request(req)
    assert not scheduler.schedule().spans
    (rejected,) = scheduler._rejected_outputs_by_client[req.client_index]
    assert rejected.error.code == "validation_error"
    assert "structured output" in rejected.error.message
    assert scheduler.get_grammar_bitmask(step()) is None
