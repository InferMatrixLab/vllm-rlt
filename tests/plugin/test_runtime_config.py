from dataclasses import fields

import pytest

from vllm_rlt.config import LoopRuntimeConfig


def test_runtime_options_share_vllm_config_without_consuming_other_keys():
    options = LoopRuntimeConfig.from_additional_config(
        {"rlt_trace_steps": True, "other_setting": "enabled"}
    )
    assert options == LoopRuntimeConfig(trace_steps=True)
    assert [f.name for f in fields(LoopRuntimeConfig)] == [
        "trace_steps",
        "self_speculation",
        "speculative_tokens",
        "piggyback_draft_coda",
    ]


@pytest.mark.parametrize(
    ("config", "aging", "prefill_lookahead", "block_spec"),
    [
        ({"rlt_self_speculation": False}, 16, True, False),
        ({"rlt_self_speculation": True}, 4, False, False),
        ({"rlt_self_speculation": True, "rlt_piggyback_draft_coda": True}, 4, False, True),
        ({"rlt_self_speculation": True, "rlt_speculative_tokens": 4}, 4, True, True),
    ],
)
def test_derived_defaults_track_public_runtime_options(
    scheduler_factory, config, aging, prefill_lookahead, block_spec
):
    options = LoopRuntimeConfig.from_additional_config(config)
    assert options.async_prefill_lookahead is prefill_lookahead
    assert options.block_speculation is block_spec
    scheduler = scheduler_factory(additional_config=config)
    assert scheduler._base_aging_steps == aging


@pytest.mark.parametrize(
    "key,value",
    [
        ("rlt_trace_steps", "false"),
        ("rlt_self_speculation", "false"),
        ("rlt_speculative_tokens", 0),
        ("rlt_speculative_tokens", True),
        ("rlt_speculative_tokens", 4),
        ("rlt_piggyback_draft_coda", "true"),
        ("rlt_wavefront_prefil", True),
    ],
)
def test_runtime_config_rejects_invalid_values_and_unknown_flags(key, value):
    with pytest.raises(ValueError, match=key):
        LoopRuntimeConfig.from_additional_config({key: value})
