"""Create test requests and acknowledge scheduler output without a GPU worker."""

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.core.ready_queue import ReadyQueueView

PRE, CORE, CODA = LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CODA


def request(
    request_id,
    loops=None,
    *,
    prompt=None,
    block_hasher=None,
    threshold=None,
    max_tokens=3,
    stop_token_ids=None,
    priority=0,
):
    from vllm import SamplingParams

    from vllm_rlt.core.request import LoopRequest

    extra_args = {}
    if loops is not None:
        extra_args["rlt_target_loops"] = loops
    if threshold is not None:
        extra_args["rlt_exit_threshold"] = threshold
    return LoopRequest(
        request_id=request_id,
        priority=priority,
        prompt_token_ids=prompt or [1, 2, 3],
        sampling_params=SamplingParams(
            temperature=0,
            max_tokens=max_tokens,
            stop_token_ids=stop_token_ids,
            extra_args=extra_args or None,
        ),
        pooling_params=None,
        block_hasher=block_hasher,
    )


def complete(scheduler, plan, token=42):
    from vllm.v1.outputs import ModelRunnerOutput

    return scheduler.update_from_output(
        plan,
        ModelRunnerOutput(
            req_ids=[span.request_id for span in plan.spans],
            sampled_token_ids=[[token] if span.sample else [] for span in plan.spans],
        ),
    )


def seed(s, name, op, rows=1, *, depth=0, decode=False, prompt=None, **kwargs):
    """Prepare an entry or advance a real reserved span to the requested queue."""
    from vllm.v1.request import RequestStatus

    req = request(name, prompt=prompt or [1] * (1 if decode else rows), **kwargs)
    req.arrival_time = len(s._request_states)
    s.add_request(req)
    state = s._request_states[name]
    if decode:
        req.append_output_token_ids(11)
        req.num_computed_tokens = req.num_prompt_tokens
        req.status = RequestStatus.RUNNING
    if op is PRE:
        return state
    work = s._reserve_span(state, rows, [], allow_preemption=False)
    assert work is not None and work.token_count == rows
    work.next_op = op
    work.next_depth = depth
    work.completed_depth = depth if op is CODA else depth - 1
    return state


def view(s, capacity=None):
    cap = s._prefill_capacity() if capacity is None else capacity
    return ReadyQueueView(s._dispatch_context(cap), s._collect_ready_work(False, cap))


def batch_builder(s, queue=None, capacity=None):
    from vllm_rlt.core.batch_builder import LoopBatchBuilder

    cap = s._prefill_capacity() if capacity is None else capacity
    ctx = s._dispatch_context(cap)
    q = ReadyQueueView(ctx, s._collect_ready_work(False, cap)) if queue is None else queue
    return LoopBatchBuilder(ctx, q)


def dispatch(s, expected):
    plan = s.schedule()
    assert s.last_selected_op == expected
    return plan


def aborted():
    from vllm.v1.request import RequestStatus

    return RequestStatus.FINISHED_ABORTED


POLICY_ORDERS = ("policy_a", "policy_b", "policy_c", "policy_d")


def make_policy_order(
    order: str = "policy_a",
    layout=None,
    *,
    enable_merge: bool = True,
    enable_full_core: bool = True,
    enable_cross_depth: bool = True,
    enable_coda_for_prelude_merge: bool = True,
):
    """Build alternative policy orders and ablations for scheduler tests only."""
    from vllm_rlt.core.scheduling_policy import ScheduleOp as Op

    has_prelude = True if layout is None else layout.has_prelude
    has_coda = True if layout is None else layout.has_coda
    same = (Op.SAME_DEPTH_CORE_FULL,) if enable_full_core else ()
    cross = (Op.CROSS_DEPTH_CORE_FULL,) if same and enable_cross_depth else ()
    refill = ()
    if enable_merge:
        refill = (
            *((Op.CORE_FOR_CODA_MERGE,) if has_coda else ()),
            *((Op.PRELUDE_FOR_CORE_REFILL,) if has_prelude else ()),
        )
    continuation = (
        (Op.CODA_FOR_PRELUDE_MERGE,)
        if (refill and has_prelude and has_coda and enable_coda_for_prelude_merge)
        else ()
    )
    merge = refill + continuation
    if order == "policy_a":
        middle = same + cross + merge
    elif order == "policy_b":
        middle = same + merge + cross
    elif order == "policy_c":
        middle = merge + same + cross
    elif order == "policy_d":
        middle = same + refill + cross + continuation
    else:
        raise ValueError(f"Unknown test policy order {order!r}")
    fallback = (
        *((Op.CODA_SUBMIT,) if has_coda else ()),
        Op.CORE_BEST_EFFORT,
        *((Op.PRELUDE_SUBMIT,) if has_prelude else ()),
    )
    return (Op.AGING_SUBMIT, *middle, *fallback)
