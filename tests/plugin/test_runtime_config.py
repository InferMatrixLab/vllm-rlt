import pytest

from vllm_rlt.config import LoopRuntimeConfig


def test_runtime_options_share_vllm_config_without_consuming_other_keys():
    options = LoopRuntimeConfig.from_additional_config(
        {"rlt_trace_steps": True, "other_setting": "enabled"}
    )
    assert options == LoopRuntimeConfig(trace_steps=True)


@pytest.mark.parametrize(
    ("config", "aging", "prefill_lookahead"),
    [
        ({"rlt_self_speculation": False}, 16, True),
        ({"rlt_self_speculation": True}, 4, False),
        ({"rlt_self_speculation": True, "rlt_speculative_tokens": 4}, 4, True),
    ],
)
def test_aging_tracks_the_internal_mode(config, aging, prefill_lookahead):
    options = LoopRuntimeConfig.from_additional_config(config)
    assert options.scheduler_aging_steps == aging
    assert options.async_prefill_lookahead is prefill_lookahead


@pytest.mark.parametrize(
    "key,value",
    [
        ("rlt_trace_steps", "false"),
        ("rlt_self_speculation", "false"),
        ("rlt_speculative_tokens", 0),
        ("rlt_speculative_tokens", True),
        ("rlt_speculative_tokens", 4),
        ("rlt_wavefront_prefil", True),
    ],
)
def test_runtime_config_rejects_invalid_values_and_unknown_flags(key, value):
    with pytest.raises(ValueError, match=key):
        LoopRuntimeConfig.from_additional_config({key: value})
