"""Operation-driven scheduler regressions with real KV reservations."""

from argparse import ArgumentParser

import pytest

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.core.scheduling_policy import ScheduleOp as Op
from vllm_rlt.core.scheduling_policy import (
    estimate_batches,
    estimate_dispatches_saved,
    is_full,
    policy_order,
)
from vllm_rlt.entrypoints.runtime_args import add_runtime_args, apply_runtime_args


def test_integer_metrics_and_slot_limit():
    assert is_full(3, 3, 64, 3)
    assert not is_full(63, 2, 64, 3)
    assert estimate_batches(0, 0, 64, 3) == 0
    assert estimate_batches(4, 4, 64, 3) == 2
    assert estimate_dispatches_saved(40, 1, 40, 1, 64, 8) == 0
    assert estimate_dispatches_saved(16, 1, 48, 1, 64, 8) == 1
    assert estimate_dispatches_saved(2, 2, 2, 2, 64, 3) == 0


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("scheduler_policy_order", "policy_d_graph"),
        ("scheduler_policy_order", []),
        ("scheduler_aging_steps", False),
        ("scheduler_aging_steps", 0),
        ("scheduler_aging_steps", 2.0),
        ("scheduler_enable_merge", 1),
        ("scheduler_enable_decode_reservation", "true"),
    ],
)
def test_config_validation(key, value):
    with pytest.raises(ValueError, match=f"rlt_{key}"):
        LoopRuntimeConfig.from_additional_config({f"rlt_{key}": value})


@pytest.mark.parametrize(
    ("flags", "aging"),
    [
        ([], 16),
        (["--rlt-scheduler-aging-steps", "4"], 4),
        (["--rlt-self-speculation"], 4),
        (["--rlt-self-speculation", "--rlt-scheduler-aging-steps", "16"], 16),
    ],
)
def test_cli_scheduler_options(flags, aging):
    parser = ArgumentParser()
    parser.set_defaults(
        additional_config={},
        async_scheduling=True,
        scheduler_cls=None,
        worker_cls="auto",
    )
    add_runtime_args(parser)
    args = parser.parse_args(flags)
    apply_runtime_args(args)
    config = LoopRuntimeConfig.from_additional_config(args.additional_config)
    assert config.scheduler_aging_steps == aging


def test_removed_scheduler_selector_is_unrecognized():
    parser = ArgumentParser()
    add_runtime_args(parser)
    flags = ["--rlt-scheduler-policy", "removed"]
    _, unrecognized = parser.parse_known_args(flags)
    assert unrecognized == flags
    with pytest.raises(ValueError, match="Unknown RLT runtime option 'rlt_scheduler_policy'"):
        LoopRuntimeConfig.from_additional_config({"rlt_scheduler_policy": "removed"})


def test_policy_order_is_additional_config_only():
    parser = ArgumentParser()
    add_runtime_args(parser)
    flags = ["--rlt-scheduler-policy-order", "policy_d"]
    _, unrecognized = parser.parse_known_args(flags)
    assert unrecognized == flags

    for order in ("policy_a", "policy_b", "policy_c", "policy_d"):
        config = LoopRuntimeConfig.from_additional_config({"rlt_scheduler_policy_order": order})
        assert config.scheduler_policy_order == order


@pytest.mark.parametrize(
    "field",
    [
        "scheduler_enable_merge",
        "scheduler_enable_coda_for_prelude_merge",
        "scheduler_enable_full_core",
        "scheduler_enable_cross_depth",
        "scheduler_enable_decode_reservation",
    ],
)
def test_ablation_options_are_additional_config_only(field):
    parser = ArgumentParser()
    key = f"rlt_{field}"
    parser.set_defaults(
        additional_config={key: False},
        async_scheduling=True,
        scheduler_cls=None,
        worker_cls="auto",
    )
    add_runtime_args(parser)
    option = key.replace("_", "-")
    flags = [f"--{option}", f"--no-{option}"]
    args, unrecognized = parser.parse_known_args(flags)
    assert unrecognized == flags
    apply_runtime_args(args)
    config = LoopRuntimeConfig.from_additional_config(args.additional_config)
    assert getattr(config, field) is False


@pytest.mark.parametrize(
    ("merge", "full", "reservation"),
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (True, True, True),
    ],
)
def test_ablation_switches(merge, full, reservation):
    config = LoopRuntimeConfig(
        scheduler_enable_merge=merge,
        scheduler_enable_full_core=full,
        scheduler_enable_decode_reservation=reservation,
    )
    order = policy_order(config)
    assert order[0] is Op.AGING_SUBMIT
    assert order[-3:] == (Op.CODA_SUBMIT, Op.CORE_BEST_EFFORT, Op.PRELUDE_SUBMIT)
    assert (Op.SAME_DEPTH_CORE_FULL in order) == (Op.CROSS_DEPTH_CORE_FULL in order) == full
    assert (Op.CORE_FOR_CODA_MERGE in order) == (Op.PRELUDE_FOR_CORE_REFILL in order) == merge
    assert (Op.CODA_FOR_PRELUDE_MERGE in order) == merge
