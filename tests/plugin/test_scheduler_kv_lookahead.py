"""Regression tests for bounded entry decode lookahead and admission gating."""

from tests.plugin._scheduler_helpers import CORE, request, seed


def _record_allocations(scheduler, monkeypatch):
    calls = []
    allocate = scheduler._kv_cache_manager.allocate_slots

    def record(req, count, **kwargs):
        calls.append((req.request_id, count, kwargs.get("num_lookahead_tokens", 0)))
        return allocate(req, count, **kwargs)

    monkeypatch.setattr(scheduler._kv_cache_manager, "allocate_slots", record)
    return calls


def test_entry_decode_lookahead_reserves_bounded_tail(scheduler_factory, monkeypatch):
    s = scheduler_factory(
        max_num_batched_tokens=8256,
        max_num_seqs=4,
        max_model_len=2048,
        num_kv_blocks=256,
        block_size=64,
    )
    calls = _record_allocations(s, monkeypatch)
    s.add_request(request("long", prompt=[1] * 128, max_tokens=512))
    plan = s.schedule()
    assert plan.spans
    assert calls == [("long", 128, 128)]


def test_entry_decode_lookahead_skips_short_outputs(scheduler_factory, monkeypatch):
    s = scheduler_factory(
        max_num_batched_tokens=8256,
        max_num_seqs=4,
        max_model_len=2048,
        num_kv_blocks=256,
        block_size=64,
    )
    calls = _record_allocations(s, monkeypatch)
    s.add_request(request("short", prompt=[1] * 128, max_tokens=3))
    plan = s.schedule()
    assert plan.spans
    assert calls == [("short", 128, 0)]


def test_admission_gate_defers_cold_prefill_while_other_work_runs(scheduler_factory, monkeypatch):
    s = scheduler_factory(
        max_num_batched_tokens=8256,
        max_num_seqs=4,
        max_model_len=2048,
        num_kv_blocks=16,
        block_size=64,
    )
    seed(s, "running", CORE, 1, decode=True, max_tokens=128)
    s.add_request(request("waiting", prompt=[1] * 512, max_tokens=128))
    plan = s.schedule()
    assert "waiting" not in plan.num_scheduled_tokens
    assert s._request_states["waiting"].request.status.name == "WAITING"
    assert s._entry_kv_admission_blocked(s._request_states["waiting"].request) is True


def test_idle_request_is_not_blocked_by_admission_gate(scheduler_factory):
    s = scheduler_factory(
        max_num_batched_tokens=8256,
        max_num_seqs=4,
        max_model_len=2048,
        num_kv_blocks=12,
        block_size=64,
    )
    s.add_request(request("solo", prompt=[1] * 512, max_tokens=128))
    plan = s.schedule()
    assert plan.num_scheduled_tokens == {"solo": 512}
