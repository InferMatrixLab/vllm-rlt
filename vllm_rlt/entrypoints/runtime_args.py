"""Map explicit RLT launch flags to the vLLM engine configuration."""

import os
from argparse import ArgumentParser, BooleanOptionalAction, Namespace

from vllm_rlt.config import LoopRuntimeConfig

_BOOL_OPTIONS = {
    "trace-steps": "Log loop steps and Ouro's committed depths.",
    "self-speculation": "Enable Inkling greedy self-speculation.",
    "pd": "Enable same-host Prefill/Decode KV transfer.",
}


def add_runtime_args(parser: ArgumentParser) -> None:
    group = parser.add_argument_group("RLT")
    for option, help_text in _BOOL_OPTIONS.items():
        group.add_argument(f"--rlt-{option}", action=BooleanOptionalAction, help=help_text)
    group.add_argument(
        "--rlt-speculative-tokens",
        type=int,
        help="Maximum drafts per block. Default: one candidate.",
    )
    group.add_argument("--rlt-pd-prefill-devices", help="Comma-separated Prefill device indices.")
    group.add_argument("--rlt-pd-decode-devices", help="Comma-separated Decode device indices.")
    group.add_argument("--rlt-pd-device-type", choices=("npu", "cuda"))
    group.add_argument("--rlt-pd-backend", help="PD transport backend. Ascend uses HCCL.")
    group.add_argument("--rlt-pd-role", choices=("prefill", "decode"))
    group.add_argument("--rlt-pd-master-addr")
    group.add_argument("--rlt-pd-master-port", type=int)
    group.add_argument("--rlt-pd-pair-index", type=int)
    for option in (
        "transfer-chunk-bytes",
        "max-inflight-bytes",
        "max-transfer-descriptors",
        "max-control-messages",
        "max-pending-requests",
        "max-receiving-requests",
        "max-draining-requests",
    ):
        group.add_argument(f"--rlt-pd-{option}", type=int)
    for option in ("startup-timeout", "request-timeout", "shutdown-timeout"):
        group.add_argument(f"--rlt-pd-{option}", type=float)


def apply_runtime_args(args: Namespace) -> None:
    options = dict(args.additional_config or {})
    pd_options_values: dict[str, object] = {}
    pd_options = (
        "prefill-devices",
        "decode-devices",
        "device-type",
        "backend",
        "role",
        "master-addr",
        "master-port",
        "pair-index",
        "transfer-chunk-bytes",
        "max-inflight-bytes",
        "max-transfer-descriptors",
        "max-control-messages",
        "max-pending-requests",
        "max-receiving-requests",
        "max-draining-requests",
        "startup-timeout",
        "request-timeout",
        "shutdown-timeout",
    )
    for flag in (*_BOOL_OPTIONS, "speculative-tokens"):
        key = "rlt_" + flag.replace("-", "_")
        value = getattr(args, key)
        if value is not None:
            if flag == "pd":
                pd_options_values[key] = value
            else:
                options[key] = value
    for flag in pd_options:
        key = "rlt_pd_" + flag.replace("-", "_")
        value = getattr(args, key)
        if value is not None:
            pd_options_values[key] = value
    if pd_options_values:
        transfer_config = vars(args).get("kv_transfer_config")
        if transfer_config is None:
            options.update(pd_options_values)
        elif isinstance(transfer_config, dict):
            transfer_config.setdefault("kv_connector_extra_config", {}).update(pd_options_values)
        else:
            transfer_config.kv_connector_extra_config.update(pd_options_values)
    LoopRuntimeConfig.from_additional_config(options)
    args.additional_config = options
    if args.scheduler_cls is None:
        args.scheduler_cls = (
            "vllm_rlt.core.async_scheduler.LoopAsyncScheduler"
            if args.async_scheduling
            else "vllm_rlt.core.scheduler.LoopScheduler"
        )
    if args.worker_cls == "auto":
        args.worker_cls = (
            "vllm_rlt.worker.npu_worker.LoopNPUWorker"
            if os.environ.get("VLLM_TARGET_DEVICE") == "npu"
            else "vllm_rlt.worker.gpu_worker.LoopWorker"
        )
