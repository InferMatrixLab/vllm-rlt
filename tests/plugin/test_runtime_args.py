import sys
from argparse import ArgumentParser
from importlib.util import find_spec

import pytest

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.entrypoints.cli import main
from vllm_rlt.entrypoints.runtime_args import add_runtime_args, apply_runtime_args


@pytest.mark.parametrize("speculative_tokens", [1, 4])
def test_cli_explicit_flags_overlay_additional_config(monkeypatch, speculative_tokens):
    if find_spec("vllm") is not None:
        import vllm.platforms

        monkeypatch.setattr(vllm.platforms.current_platform, "device_type", "cuda")
    parser = ArgumentParser()
    parser.set_defaults(
        additional_config={"rlt_trace_steps": True, "other_setting": "enabled"},
        async_scheduling=False,
        scheduler_cls=None,
        worker_cls="auto",
    )
    add_runtime_args(parser)
    args = parser.parse_args(
        [
            "--no-rlt-trace-steps",
            "--rlt-self-speculation",
            "--rlt-speculative-tokens",
            str(speculative_tokens),
        ]
    )
    apply_runtime_args(args)

    assert args.additional_config == {
        "rlt_self_speculation": True,
        "rlt_trace_steps": False,
        "rlt_speculative_tokens": speculative_tokens,
        "other_setting": "enabled",
    }
    assert args.scheduler_cls == "vllm_rlt.core.scheduler.LoopScheduler"
    assert args.worker_cls == "vllm_rlt.worker.gpu_worker.LoopWorker"


def test_cli_leaves_explicit_upstream_classes_and_config():
    parser = ArgumentParser()
    parser.set_defaults(
        additional_config={"other_setting": "enabled"},
        async_scheduling=True,
        scheduler_cls="custom.Scheduler",
        worker_cls="custom.Worker",
    )
    add_runtime_args(parser)
    args = parser.parse_args([])
    apply_runtime_args(args)

    assert args.additional_config == {"other_setting": "enabled"}
    assert args.scheduler_cls == "custom.Scheduler"
    assert args.worker_cls == "custom.Worker"


@pytest.mark.parametrize(
    ("device_type", "expected_worker"),
    [
        ("cuda", "vllm_rlt.worker.gpu_worker.LoopWorker"),
        ("npu", "vllm_rlt.worker.npu_worker.LoopNPUWorker"),
    ],
)
def test_cli_selects_worker_cls_for_platform(monkeypatch, device_type, expected_worker):
    pytest.importorskip("vllm")
    import vllm.platforms

    monkeypatch.setattr(vllm.platforms.current_platform, "device_type", device_type)
    parser = ArgumentParser()
    parser.set_defaults(
        additional_config={},
        async_scheduling=True,
        scheduler_cls=None,
        worker_cls="auto",
    )
    add_runtime_args(parser)
    args = parser.parse_args([])
    apply_runtime_args(args)

    assert args.worker_cls == expected_worker


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_serve_accepts_vllm_scheduling_policy(monkeypatch, policy, async_scheduling):
    pytest.importorskip("vllm")
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.cli.serve import ServeSubcommand

    expected = (
        "vllm_rlt.core.async_scheduler.LoopAsyncScheduler"
        if async_scheduling
        else "vllm_rlt.core.scheduler.LoopScheduler"
    )

    def check_policy(args):
        assert AsyncEngineArgs.from_cli_args(args).scheduling_policy == policy
        assert args.additional_config == {}
        assert args.scheduler_cls == expected

    argv = ["vllm-rlt", "serve", "model", "--scheduling-policy", policy]
    if async_scheduling:
        argv.append("--async-scheduling")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(ServeSubcommand, "cmd", staticmethod(check_policy))
    main()


@pytest.mark.parametrize(
    "option",
    [
        "async-prefill-lookahead",
        "compact-mixed-core",
        "cross-depth-decode",
        "decode-pipeline",
        "decode-state-slots",
        "merge-decode-core",
        "merge-prefill-core",
        "mixed-core",
        "packed-prefill",
        "prefill-chunk-size",
        "scheduler-aging-steps",
        "scheduler-enable-coda-for-prelude-merge",
        "scheduler-enable-cross-depth",
        "scheduler-enable-decode-reservation",
        "scheduler-enable-full-core",
        "scheduler-enable-merge",
        "scheduler-policy",
        "scheduler-policy-order",
        "silu-and-mul",
        "split-prefill-coda",
        "unified-coda",
    ],
)
def test_internal_execution_options_are_rejected(option):
    parser = ArgumentParser()
    add_runtime_args(parser)
    flags = [f"--rlt-{option}", f"--no-rlt-{option}"]
    _, unrecognized = parser.parse_known_args(flags)
    assert unrecognized == flags
    key = "rlt_" + option.replace("-", "_")
    with pytest.raises(ValueError, match=f"Unknown RLT runtime option '{key}'"):
        LoopRuntimeConfig.from_additional_config({key: True})


def test_prefill_window_is_a_supported_additional_config_option():
    config = LoopRuntimeConfig.from_additional_config({"rlt_prefill_window": 16384})
    assert config.prefill_window == 16384

    with pytest.raises(ValueError, match="rlt_prefill_window must be a positive integer"):
        LoopRuntimeConfig.from_additional_config({"rlt_prefill_window": 0})
