"""Regression tests for scheduler/packing edge cases found in PR review."""

from tests.plugin._scheduler_helpers import CORE, request, seed
from vllm_rlt.core.batch_builder import LoopBatchBuilder
from vllm_rlt.core.ready_queue import ReadyQueueView


def test_deferral_does_not_wedge_idle_engine_on_long_prompt_burst(
    batch_scheduler_factory, monkeypatch
):
    import vllm_rlt.core.scheduler as scheduler_mod

    monkeypatch.setattr(scheduler_mod, "_DEFER_NEW_PREFILL", True)
    monkeypatch.setattr(scheduler_mod, "_DEFER_NEW_PREFILL_MIN", 2048)
    monkeypatch.setattr(scheduler_mod, "_DEFER_NEW_PREFILL_STEPS", 2)
    monkeypatch.setattr(scheduler_mod, "_DEFER_NEW_PREFILL_STEPS_PRESSURE", None)
    monkeypatch.setattr(scheduler_mod, "_DEFER_NEW_PREFILL_MIN_DECODE", 5)
    monkeypatch.setattr(scheduler_mod, "_DEFER_NEW_PREFILL_MIN_GROUP", 4)
    s = batch_scheduler_factory(
        tokens=8256,
        slots=8,
        max_model_len=8192,
        num_kv_blocks=2048,
        block_size=64,
    )
    for index in range(4):
        s.add_request(request(f"long-{index}", prompt=[1] * 4096, max_tokens=8))

    plan = s.schedule()
    assert plan.spans
    assert plan.total_num_scheduled_tokens > 0


def test_starvation_valve_respects_hard_token_budget_pack_in_order(
    batch_scheduler_factory, monkeypatch
):
    monkeypatch.setenv("VLLM_RLT_PACK_TOKEN_CAP", "32")
    s = batch_scheduler_factory(tokens=64, slots=4, num_kv_blocks=128)
    seed(s, "wide", CORE, 64)
    seed(s, "decode", CORE, decode=True)
    ready = s._collect_ready_work(False, s._prefill_capacity())
    builder = LoopBatchBuilder(s, ReadyQueueView(s, ready), s._prefill_capacity())
    packed = builder._pack_in_order(ready).work
    assert sum(item.token_count for item in packed) <= 64


def test_starvation_valve_respects_hard_token_budget_pack(batch_scheduler_factory, monkeypatch):
    monkeypatch.setenv("VLLM_RLT_PACK_TOKEN_CAP", "32")
    s = batch_scheduler_factory(tokens=64, slots=4, num_kv_blocks=128)
    seed(s, "wide", CORE, 64)
    seed(s, "decode", CORE, decode=True)
    ready = s._collect_ready_work(False, s._prefill_capacity())
    builder = LoopBatchBuilder(s, ReadyQueueView(s, ready), s._prefill_capacity())
    packed = builder.pack(ready, cross=False, reserve=False)
    assert sum(item.token_count for item in packed) <= 64
    # Also exercise the reserve/required-work path where the wide prefill is
    # ordered ahead of the decode token.
    wide = next(item for item in ready if item.state.request.request_id == "wide")
    packed_required = builder.pack(ready, cross=False, reserve=True, required_work=wide)
    assert sum(item.token_count for item in packed_required) <= 64


def test_cache_first_idle_single_request_admission_uses_real_block_size(
    batch_scheduler_factory, monkeypatch
):
    import vllm_rlt.core.ready_queue as ready_queue_mod
    import vllm_rlt.core.scheduler as scheduler_mod

    monkeypatch.setattr(scheduler_mod, "_CACHE_FIRST", True)
    monkeypatch.setattr(ready_queue_mod, "_CACHE_FIRST", True)
    s = batch_scheduler_factory(
        tokens=1024,
        slots=2,
        max_model_len=1024,
        num_kv_blocks=16,
        block_size=64,
    )
    assert s._kv_block_size() == 64
    s.add_request(request("single", prompt=[1] * 512, max_tokens=8))

    plan = s.schedule()
    assert plan.spans
    assert plan.total_num_scheduled_tokens > 0


def test_cache_first_idle_single_request_default_lookahead_admission(
    batch_scheduler_factory, monkeypatch
):
    import vllm_rlt.core.ready_queue as ready_queue_mod
    import vllm_rlt.core.scheduler as scheduler_mod

    monkeypatch.setattr(scheduler_mod, "_CACHE_FIRST", True)
    monkeypatch.setattr(ready_queue_mod, "_CACHE_FIRST", True)
    monkeypatch.delenv("VLLM_RLT_ENTRY_LOOKAHEAD", raising=False)
    s = batch_scheduler_factory(
        tokens=1024,
        slots=2,
        max_model_len=1024,
        num_kv_blocks=16,
        block_size=64,
    )
    assert s._entry_lookahead_tokens == 0
    s.add_request(request("single-default-lookahead", prompt=[1] * 896, max_tokens=8))

    plan = s.schedule()
    assert plan.spans
    assert plan.total_num_scheduled_tokens > 0


def test_prefill_tail_hold_stages_only_variable_length_bursts(batch_scheduler_factory, monkeypatch):
    import vllm_rlt.core.scheduler as scheduler_mod

    monkeypatch.setattr(scheduler_mod, "_PREFILL_TAIL_HOLD", 3)
    monkeypatch.setattr(scheduler_mod, "_PREFILL_TAIL_HOLD_MIN_STATES", 16)
    s = batch_scheduler_factory(tokens=4096, slots=32, max_model_len=2048, num_kv_blocks=512)
    for index in range(16):
        s.add_request(request(f"mix-{index}", prompt=[1] * (40 + index), max_tokens=4))
    ready = s._collect_ready_work(False, s._prefill_capacity())
    assert len([item for item in ready if item.progress is None and item.prefill]) == 13


def test_prefill_tail_hold_skips_uniform_prompts(batch_scheduler_factory, monkeypatch):
    import vllm_rlt.core.scheduler as scheduler_mod

    monkeypatch.setattr(scheduler_mod, "_PREFILL_TAIL_HOLD", 3)
    monkeypatch.setattr(scheduler_mod, "_PREFILL_TAIL_HOLD_MIN_STATES", 16)
    s = batch_scheduler_factory(tokens=4096, slots=32, max_model_len=2048, num_kv_blocks=512)
    for index in range(16):
        s.add_request(request(f"same-{index}", prompt=[1] * 64, max_tokens=4))
    ready = s._collect_ready_work(False, s._prefill_capacity())
    assert len([item for item in ready if item.progress is None and item.prefill]) == 16


def test_short_prefill_cap_bounds_multi_arrival_but_not_lone_prompt(
    batch_scheduler_factory, monkeypatch
):
    from types import SimpleNamespace

    monkeypatch.setenv("VLLM_RLT_PACK_TOKEN_CAP", "5120")
    monkeypatch.setenv("VLLM_RLT_SHORT_PREFILL_PACK_CAP", "640")
    text = SimpleNamespace(model_type="nanbeige", num_loops=2)
    s = batch_scheduler_factory(
        tokens=8256,
        slots=8,
        max_model_len=2048,
        num_kv_blocks=512,
        block_size=64,
        text_config=text,
    )
    s.add_request(request("lone", prompt=[1] * 800, max_tokens=4))
    ready = s._collect_ready_work(False, s._prefill_capacity())
    lone = LoopBatchBuilder(s, ReadyQueueView(s, ready), s._prefill_capacity())
    assert lone.pack_token_cap == 5120
    s.add_request(request("burst", prompt=[1] * 400, max_tokens=4))
    ready = s._collect_ready_work(False, s._prefill_capacity())
    burst = LoopBatchBuilder(s, ReadyQueueView(s, ready), s._prefill_capacity())
    assert burst.pack_token_cap == 640


def test_single_request_fast_path_respects_pause_state(batch_scheduler_factory):
    from types import SimpleNamespace

    from vllm.v1.core.sched.interface import PauseState
    from vllm.v1.request import RequestStatus

    text = SimpleNamespace(model_type="nanbeige", num_loops=2)
    for paused in (PauseState.PAUSED_NEW, PauseState.PAUSED_ALL):
        s = batch_scheduler_factory(
            tokens=256,
            slots=2,
            max_model_len=512,
            num_kv_blocks=128,
            block_size=4,
            text_config=text,
        )
        s.add_request(request("solo", prompt=[1] * 128, max_tokens=8))
        s.set_pause_state(paused)
        plan = s.schedule()
        assert plan.total_num_scheduled_tokens == 0
        assert not plan.spans
        state = s._request_states["solo"]
        assert state.request.status == RequestStatus.WAITING
        assert not state.spans

        s.set_pause_state(PauseState.UNPAUSED)
        resumed = s.schedule()
        assert len(resumed.spans) == 1
        assert resumed.total_num_scheduled_tokens == 128
        assert state.request.status == RequestStatus.RUNNING


def test_single_request_core_fast_path_schedules_full_prompt(batch_scheduler_factory):
    from types import SimpleNamespace

    from vllm_rlt.core.loop_types import LoopOp
    from vllm_rlt.core.scheduling_policy import ScheduleOp

    text = SimpleNamespace(model_type="nanbeige", num_loops=2)
    s = batch_scheduler_factory(
        tokens=256,
        slots=2,
        max_model_len=512,
        num_kv_blocks=128,
        block_size=4,
        text_config=text,
    )
    s.add_request(request("solo", prompt=[1] * 128, max_tokens=8))
    plan = s.schedule()
    assert len(plan.spans) == 1
    assert plan.op is LoopOp.CORE
    assert plan.total_num_scheduled_tokens == 128
    assert s.last_selected_op is ScheduleOp.CORE_BEST_EFFORT
