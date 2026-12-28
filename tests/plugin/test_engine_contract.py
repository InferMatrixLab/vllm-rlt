import inspect
import pickle
from collections import deque
from concurrent.futures import Future
from queue import Queue
from types import SimpleNamespace

import pytest

from vllm_rlt.core.loop_types import LoopOp, LoopSpan


def _ready_future(value):
    future = Future()
    future.set_result(value)
    return future


def _make_engine(scheduler, execute_model, sample_tokens, *, depth=2):
    from vllm.v1.engine.core import EngineCore

    core = object.__new__(EngineCore)
    core.scheduler = scheduler
    core.model_executor = SimpleNamespace(execute_model=execute_model, sample_tokens=sample_tokens)
    core.vllm_config = SimpleNamespace(
        observability_config=SimpleNamespace(enable_logging_iteration_details=False),
        gpu_iteration_timing=False,
    )
    core.collect_stats = core.log_stats = False
    core.num_executed_steps = 0
    core.prefill_schedule_interval = 1
    core.is_mm_encoder_only = False
    core.is_pooling_model = False
    core.batch_queue_size = depth
    core._pp_admission = False
    core.batch_queue = deque(maxlen=depth)
    core.deferred_step = None
    core.aborts_queue = Queue()
    core._weight_version = "test"
    return core


def test_loop_plan_keeps_same_request_spans_after_serialization():
    pytest.importorskip("vllm")
    from vllm_rlt.core.output import LoopSchedulerOutput

    spans = (LoopSpan("a", 0, 16, 1), LoopSpan("a", 16, 16, 0))
    plan = LoopSchedulerOutput.for_step(LoopOp.CORE, spans)

    restored = pickle.loads(pickle.dumps(plan))
    assert restored.op is LoopOp.CORE
    assert restored.spans == spans
    assert restored.num_scheduled_tokens == {"a": 32}
    assert restored.total_num_scheduled_tokens == 32


@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_engine_core_accepts_loop_steps_without_sampled_tokens(async_scheduling):
    pytest.importorskip("vllm")
    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.outputs import ModelRunnerOutput

    from vllm_rlt.core.output import LoopSchedulerOutput

    plan_sequence = [
        LoopSchedulerOutput.for_step(op, [LoopSpan("a", 8, 1, depth)])
        for op, depth in (
            (LoopOp.PRELUDE, 0),
            (LoopOp.CORE, 0),
            (LoopOp.CORE, 1),
            (LoopOp.CODA, 1),
        )
    ]
    pending = deque(plan_sequence)
    completed = []
    launched = []

    def update_from_output(plan, result):
        assert result.req_ids == ["a"]
        completed.append(plan)
        if result.sampled_token_ids[0]:
            return {0: EngineCoreOutputs(outputs=[EngineCoreOutput("a", [42])])}
        return {}

    def execute_model(plan, *, non_block):
        assert non_block
        launched.append(pickle.loads(pickle.dumps(plan)))
        return _ready_future(None)

    def sample_tokens(grammar_output, *, non_block=False):
        assert grammar_output is None
        tokens = [42] if launched[-1].op is LoopOp.CODA else []
        result = ModelRunnerOutput(req_ids=["a"], sampled_token_ids=[tokens])
        return _ready_future(result) if non_block else result

    scheduler = SimpleNamespace(
        has_requests=lambda: bool(pending),
        should_schedule=lambda: bool(pending),
        schedule=lambda _: pending.popleft(),
        get_grammar_bitmask=lambda _: None,
        update_from_output=update_from_output,
    )
    core = _make_engine(scheduler, execute_model, sample_tokens)

    step = core.step_with_batch_queue if async_scheduling else core.step
    tokens = []
    for _ in range(len(plan_sequence) + int(async_scheduling)):
        outputs, executed = step()
        if outputs:
            assert completed == plan_sequence
            tokens.extend(outputs[0].outputs[0].new_token_ids)
        if executed:
            assert launched[-1].total_num_scheduled_tokens == 1

    assert launched == plan_sequence
    assert completed == plan_sequence
    assert tokens == [42]
    if "num_executed_steps" in inspect.getsource(EngineCore):
        assert core.num_executed_steps == len(plan_sequence)
    assert not core.batch_queue


@pytest.mark.parametrize("depth", [2, 3])
@pytest.mark.parametrize("eos", [False, True], ids=["continue", "eos"])
def test_inkling_decode_lookahead_in_engine_queue(scheduler_factory, depth, eos):
    from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput

    from tests.plugin._scheduler_helpers import request

    scheduler = scheduler_factory(async_scheduling=True, async_scheduling_depth=depth)
    req = request("a", prompt=list(range(8)), loops=3, max_tokens=3)
    if eos:
        req.sampling_params.update_from_generation_config({}, eos_token_id=43)
    scheduler.add_request(req)

    # Only the worker is simulated. EngineCore decides when to collect each receipt.
    samples = {0: 42, 8: 43, 9: 44}
    submitted = {pos: [] for pos in samples}
    pending = []
    removed = []

    def execute_model(plan, *, non_block):
        assert non_block
        if plan.op is None:
            removed.extend(plan.finished_req_ids)
            return _ready_future(EMPTY_MODEL_RUNNER_OUTPUT)
        (span,) = plan.spans
        stage = f"C{span.depth}" if plan.op is LoopOp.CORE else plan.op.name
        submitted[span.token_start].append(stage)
        pending.append(span)
        return _ready_future(None)

    def sample_tokens(grammar_output, *, non_block):
        assert non_block and grammar_output is None
        span = pending.pop()
        tokens = [samples[span.token_start]] if span.sample else []
        return _ready_future(ModelRunnerOutput(req_ids=["a"], sampled_token_ids=[tokens]))

    core = _make_engine(scheduler, execute_model, sample_tokens, depth=depth)
    early = ["PRELUDE"] if depth == 2 else ["PRELUDE", "C0"]
    emitted = []
    for _ in range(32):
        if not (scheduler.has_requests() or core.batch_queue):
            break
        outputs, executed = core.step_with_batch_queue()
        # Only the decode-to-decode transition must stay busy. Prompt and tail
        # can queue empty plans while waiting for the last Coda receipt.
        if emitted == [42]:
            assert executed
        if outputs and outputs[0].outputs:
            (out,) = outputs[0].outputs
            (token,) = out.new_token_ids
            emitted.append(token)
            if token == 43:
                assert submitted[9] == early
                assert req.num_computed_tokens == 9
                # Even an EOS must retain KV until the early work drains.
                assert scheduler.has_request("a")
                assert any(scheduler._kv_cache_manager.get_block_ids("a"))

    full = ["PRELUDE", "C0", "C1", "C2", "CODA"]
    assert submitted == {0: full, 8: full, 9: early if eos else full}
    assert emitted == ([42, 43] if eos else [42, 43, 44])
    assert req.num_computed_tokens == (9 if eos else 10)
    assert removed == ["a"]
    assert not core.batch_queue and not scheduler.has_requests()
    assert not scheduler.has_request("a")
    assert not any(scheduler._kv_cache_manager.get_block_ids("a"))
