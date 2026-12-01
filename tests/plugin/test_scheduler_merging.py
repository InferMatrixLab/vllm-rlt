"""Operation-driven scheduler regressions with real KV reservations."""

import pytest

from tests.plugin._scheduler_helpers import CODA, CORE, PRE, complete, dispatch, seed, view
from vllm_rlt.config import POLICY_ORDERS
from vllm_rlt.core.scheduling_policy import ScheduleOp as Op


def test_c4_exit_first_despite_prelude_and_earlier_nonexit(batch_scheduler_factory):
    s = batch_scheduler_factory(additional_config={"rlt_scheduler_policy_order": "policy_c"})
    seed(s, "busy", CORE, 48, depth=0)
    seed(s, "target", CODA, 16, depth=2)
    seed(s, "exit", CORE, 48, depth=2)
    seed(s, "unrelated", PRE, 64)
    step = dispatch(s, Op.CORE_FOR_CODA_MERGE)
    assert step.num_scheduled_tokens == {"exit": 48}
    complete(s, step)
    step = dispatch(s, Op.CODA_SUBMIT)
    assert step.num_scheduled_tokens == {"target": 16, "exit": 48}


@pytest.mark.parametrize(
    ("core", "prelude", "expected"),
    [
        (40, 24, Op.SAME_DEPTH_CORE_FULL),
        (16, 16, Op.CORE_BEST_EFFORT),
    ],
)
def test_c5_c6_prefill_refills_core(batch_scheduler_factory, core, prelude, expected):
    s = batch_scheduler_factory()
    seed(s, "core", CORE, core)
    seed(s, "entry", PRE, prelude)
    step = dispatch(s, Op.PRELUDE_FOR_CORE_REFILL)
    complete(s, step)
    together = dispatch(s, expected)
    assert together.num_scheduled_tokens == {"core": core, "entry": prelude}


def test_coda_for_prelude_merge_uses_its_own_producer_group(batch_scheduler_factory):
    s = batch_scheduler_factory(speculate=True, additional_config={"rlt_speculative_tokens": 4})
    seed(s, "continuing", CODA, decode=True, loops=1, max_tokens=6)
    for name in ("draft-0", "draft-1"):
        draft = seed(s, name, CODA, decode=True, max_tokens=6)
        next(iter(draft.spans.values())).draft_coda = True
    seed(s, "prompt", PRE, 2)
    assert dispatch(s, Op.CODA_FOR_PRELUDE_MERGE).num_scheduled_tokens == {"continuing": 1}


@pytest.mark.parametrize("order", POLICY_ORDERS)
def test_policy_same_depth_full_vs_exit_merge(batch_scheduler_factory, order):
    s = batch_scheduler_factory(tokens=8, additional_config={"rlt_scheduler_policy_order": order})
    seed(s, "full", CORE, 8)
    seed(s, "exit", CORE, 3, depth=2)
    seed(s, "coda", CODA, 5, depth=2)
    if order == "policy_c":
        assert dispatch(s, Op.CORE_FOR_CODA_MERGE).num_scheduled_tokens == {"exit": 3}
    else:
        assert dispatch(s, Op.SAME_DEPTH_CORE_FULL).num_scheduled_tokens == {"full": 8}


@pytest.mark.parametrize("order", POLICY_ORDERS)
def test_policy_cross_depth_full_vs_exit_merge(batch_scheduler_factory, order):
    s = batch_scheduler_factory(tokens=8, additional_config={"rlt_scheduler_policy_order": order})
    seed(s, "d0", CORE, 4)
    seed(s, "d1", CORE, 4, depth=1)
    seed(s, "exit", CORE, 3, depth=2)
    seed(s, "coda", CODA, 5, depth=2)
    if order == "policy_a":
        assert dispatch(s, Op.CROSS_DEPTH_CORE_FULL).num_scheduled_tokens == {"d0": 4, "d1": 4}
    else:
        step = dispatch(s, Op.CORE_FOR_CODA_MERGE)
        assert step.num_scheduled_tokens == {"exit": 3, "d0": 4}


@pytest.mark.parametrize("enabled", [True, False])
def test_op5_dispatch_then_actually_merge_successor_with_waiting_entry(
    batch_scheduler_factory, enabled
):
    s = batch_scheduler_factory(
        tokens=8, additional_config={"rlt_scheduler_enable_coda_for_prelude_merge": enabled}
    )
    seed(s, "entry", PRE, 7)
    seed(s, "emits", CODA, depth=2, decode=True, max_tokens=4)
    plan = dispatch(s, Op.CODA_FOR_PRELUDE_MERGE if enabled else Op.CODA_SUBMIT)
    complete(s, plan)
    assert dispatch(s, Op.PRELUDE_SUBMIT).num_scheduled_tokens == {"entry": 7, "emits": 1}


@pytest.mark.parametrize("stop", ["token-limit", "context-limit", "stop-id", "eos", "nonsampling"])
def test_op5_requires_known_continuation(batch_scheduler_factory, stop):
    s = batch_scheduler_factory()
    seed(s, "entry", PRE, 2)
    state = seed(
        s,
        "coda",
        CODA,
        depth=2,
        decode=stop != "nonsampling",
        prompt=[1] * (3 if stop == "nonsampling" else 1),
        max_tokens=2 if stop == "token-limit" else 4,
        stop_token_ids=[43] if stop == "stop-id" else None,
    )
    if stop == "context-limit":
        s.max_model_len = state.request.num_tokens + 1
    if stop == "eos":
        state.request.sampling_params.update_from_generation_config({}, eos_token_id=43)
    assert dispatch(s, Op.CODA_SUBMIT).op is CODA


@pytest.mark.parametrize("unified", [True, False])
def test_variable_depth_coda_merge_requires_matching_worker_class(batch_scheduler_factory, unified):
    s = batch_scheduler_factory(additional_config={"rlt_unified_coda": unified})
    seed(s, "coda", CODA, decode=True, depth=0, loops=1)
    seed(s, "ending", CORE, decode=True, depth=1, loops=2)
    if unified:
        plan = dispatch(s, Op.CORE_FOR_CODA_MERGE)
        complete(s, plan)
        assert set(dispatch(s, Op.CODA_SUBMIT).num_scheduled_tokens) == {"coda", "ending"}
    else:
        assert dispatch(s, Op.CODA_SUBMIT).num_scheduled_tokens == {"coda": 1}


@pytest.mark.parametrize("depth", [1, 2])
def test_prelude_does_not_refill_a_deeper_core_even_when_cross_depth_fits(
    batch_scheduler_factory, depth
):
    s = batch_scheduler_factory(tokens=8)
    seed(s, "deep", CORE, depth=depth, decode=True)
    seed(s, "prefill", PRE, 6)
    seed(s, "decode", PRE, decode=True)
    step = dispatch(s, Op.CORE_BEST_EFFORT)
    assert step.num_scheduled_tokens == {"deep": 1}


def test_prelude_does_not_refill_a_full_core0_queue_of_indivisible_spans(batch_scheduler_factory):
    s = batch_scheduler_factory(tokens=8)
    seed(s, "first", CORE, 6)
    seed(s, "second", CORE, 6)
    seed(s, "entry", PRE, 2)
    assert dispatch(s, Op.CORE_BEST_EFFORT).num_scheduled_tokens == {"first": 6}


def test_refill_needs_room_in_core0_even_with_a_smaller_deeper_group(batch_scheduler_factory):
    s = batch_scheduler_factory(
        tokens=8, additional_config={"rlt_scheduler_policy_order": "policy_c"}
    )
    seed(s, "core0", CORE, 7)
    seed(s, "deep", CORE, 1, depth=1)
    seed(s, "entry", PRE, 2)
    assert dispatch(s, Op.CROSS_DEPTH_CORE_FULL).num_scheduled_tokens == {"core0": 7, "deep": 1}


def test_compatible_exits_are_found_beyond_the_first_coda_class(batch_scheduler_factory):
    s = batch_scheduler_factory(additional_config={"rlt_unified_coda": False})
    seed(s, "unrelated", CODA, depth=0, decode=True, loops=1)
    seed(s, "target", CODA, depth=1, decode=True, loops=2)
    seed(s, "exit", CORE, depth=1, decode=True, loops=2)
    q = view(s)
    assert len(q.coda_by_key) == 2
    step = dispatch(s, Op.CORE_FOR_CODA_MERGE)
    assert step.num_scheduled_tokens == {"exit": 1}


def test_op5_checks_successor_reservation_as_well_as_raw_capacity(batch_scheduler_factory):
    s = batch_scheduler_factory(tokens=8)
    seed(s, "decode", CORE, decode=True)
    seed(s, "indivisible", CORE, 6)
    seed(s, "prompt", PRE, 7)
    seed(s, "coda", CODA, depth=2, decode=True, max_tokens=5)
    # The 7-token entry and next decode would fit in isolation. Keeping the
    # promised CORE[0] decode row forces a different chunk in the real PRELUDE.
    assert dispatch(s, Op.CODA_SUBMIT).num_scheduled_tokens == {"coda": 1}


@pytest.mark.parametrize(
    ("capacity", "expected"), [(8, Op.CODA_SUBMIT), (9, Op.CODA_FOR_PRELUDE_MERGE)]
)
def test_op5_counts_consecutive_prompt_chunks(batch_scheduler_factory, capacity, expected):
    s = batch_scheduler_factory(tokens=capacity, long_prefill_token_threshold=4)
    seed(s, "prompt", PRE, 8)
    seed(s, "coda", CODA, depth=2, decode=True, max_tokens=5)
    complete(s, dispatch(s, expected))
    pre = dispatch(s, Op.PRELUDE_SUBMIT)
    assert pre.num_scheduled_tokens == {"prompt": capacity - 1, "coda": 1}
    chunks = [i for i in pre.spans if i.prefill]
    assert [i.token_start for i in chunks] == [0, 4]


def test_coda_saving_uses_future_fcfs_order_for_indivisible_chunks(batch_scheduler_factory):
    s = batch_scheduler_factory(tokens=10)
    # 6+4 would fit twice, but FCFS puts both 4-row producers first.
    # The real CODA batches would be [4,4], [6], [6].
    for name in ("first", "second"):
        seed(s, name, CORE, 4, depth=2)
    for name in ("waiting", "also-waiting"):
        seed(s, name, CODA, 6, depth=2)
    assert dispatch(s, Op.CODA_SUBMIT).num_scheduled_tokens == {"waiting": 6}
