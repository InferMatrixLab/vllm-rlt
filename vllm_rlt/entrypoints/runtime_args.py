"""Map explicit RLT launch flags to the vLLM engine configuration."""

from argparse import ArgumentParser, BooleanOptionalAction, Namespace

from vllm_rlt.config import LoopRuntimeConfig

_BOOL_OPTIONS = {
    "trace-steps": "Log loop steps and Ouro's committed depths.",
    "sensenova-full-forward": "Submit all SenseNova stages together at fixed depth.",
    "sensenova-packed-core": "Route mixed SenseNova CDB rows through shared KV views.",
    "sensenova-cdb": "Batch compatible SenseNova Core spans across depths.",
    "self-speculation": "Enable Inkling greedy self-speculation.",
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


def apply_runtime_args(args: Namespace) -> None:
    options = dict(args.additional_config or {})
    for flag in (*_BOOL_OPTIONS, "speculative-tokens"):
        key = "rlt_" + flag.replace("-", "_")
        value = getattr(args, key)
        if value is not None:
            options[key] = value
    LoopRuntimeConfig.from_additional_config(options)
    args.additional_config = options
    if args.scheduler_cls is None:
        args.scheduler_cls = (
            "vllm_rlt.core.async_scheduler.LoopAsyncScheduler"
            if args.async_scheduling
            else "vllm_rlt.core.scheduler.LoopScheduler"
        )
    if args.worker_cls == "auto":
        args.worker_cls = "vllm_rlt.worker.gpu_worker.LoopWorker"
