"""Regression tests for variable-length prefill tail holding."""

from types import SimpleNamespace

from tests.plugin._scheduler_helpers import request


def _scheduler(batch_scheduler_factory):
    return batch_scheduler_factory(
        tokens=4096,
        slots=32,
        max_model_len=2048,
        num_kv_blocks=512,
        block_size=64,
        text_config=SimpleNamespace(model_type="arloop", loop_count=2),
        architecture="ARLoopForCausalLM",
    )


def _ready_prefills(s):
    ready = s._collect_ready_work(False, s._prefill_capacity())
    return [item for item in ready if item.progress is None and item.prefill]


def test_tail_hold_stages_last_variable_length_arrivals(batch_scheduler_factory):
    s = _scheduler(batch_scheduler_factory)
    for index in range(16):
        s.add_request(request(f"mix-{index}", prompt=[1] * (40 + index), max_tokens=4))
    assert len(_ready_prefills(s)) == 13


def test_tail_hold_skips_uniform_prompts(batch_scheduler_factory):
    s = _scheduler(batch_scheduler_factory)
    for index in range(16):
        s.add_request(request(f"same-{index}", prompt=[1] * 64, max_tokens=4))
    assert len(_ready_prefills(s)) == 16


def test_tail_hold_skips_low_concurrency(batch_scheduler_factory):
    s = _scheduler(batch_scheduler_factory)
    for index in range(8):
        s.add_request(request(f"mix-{index}", prompt=[1] * (40 + index), max_tokens=4))
    assert len(_ready_prefills(s)) == 8
