import pytest

from vllm_rlt.config import LoopRuntimeConfig


def test_runtime_options_share_vllm_config_without_consuming_other_keys():
    options = LoopRuntimeConfig.from_additional_config(
        {"rlt_trace_steps": True, "other_setting": "enabled"}
    )
    assert options == LoopRuntimeConfig(trace_steps=True)


@pytest.mark.parametrize(("speculate", "aging"), [(False, 16), (True, 4)])
def test_aging_tracks_the_internal_mode(speculate, aging):
    options = LoopRuntimeConfig.from_additional_config({"rlt_self_speculation": speculate})
    assert options.scheduler_aging_steps == aging
    assert options.async_prefill_lookahead is not speculate


@pytest.mark.parametrize(
    "key,value",
    [
        ("rlt_trace_steps", "false"),
        ("rlt_tp_decode_padding", "false"),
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


def test_tp_decode_padding_is_opt_in_without_changing_positional_options():
    assert LoopRuntimeConfig(True, False, 1) == LoopRuntimeConfig(trace_steps=True)
    assert LoopRuntimeConfig.from_additional_config(
        {"rlt_tp_decode_padding": True}
    ).tp_decode_padding
