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


def test_cli_sensenova_full_forward_is_opt_in():
    parser = ArgumentParser()
    parser.set_defaults(
        additional_config=None, async_scheduling=True, scheduler_cls=None, worker_cls="auto"
    )
    add_runtime_args(parser)
    args = parser.parse_args(["--rlt-sensenova-full-forward"])
    apply_runtime_args(args)
    assert args.additional_config == {"rlt_sensenova_full_forward": True}
    assert args.scheduler_cls == "vllm_rlt.core.async_scheduler.LoopAsyncScheduler"


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_serve_accepts_vllm_scheduling_policy(monkeypatch, policy):
    pytest.importorskip("vllm")
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.cli.serve import ServeSubcommand

    def check_policy(args):
        assert AsyncEngineArgs.from_cli_args(args).scheduling_policy == policy
        assert args.additional_config == {}
        assert args.scheduler_cls == "vllm_rlt.core.async_scheduler.LoopAsyncScheduler"

    monkeypatch.setattr(sys, "argv", ["vllm-rlt", "serve", "model", "--scheduling-policy", policy])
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
        "prefill-window",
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
