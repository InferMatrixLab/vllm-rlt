"""Map explicit RLT launch flags to the vLLM engine configuration."""

from argparse import ArgumentParser, BooleanOptionalAction, Namespace

from vllm_rlt.config import POLICY_ORDERS, SCHEDULER_POLICIES, LoopRuntimeConfig

_BOOL_OPTIONS = {
    "trace-steps": "Log loop steps and Ouro's committed depths.",
    "packed-prefill": "Pack mixed Inkling prefill CORE rows into one ragged batch.",
    "decode-pipeline": "Start the next Inkling token before draft validation.",
    "mixed-core": "Share Inkling CORE projections and MoE across pass depths.",
    "compact-mixed-core": "Test shared Inkling CORE with compact MRv2 attention groups.",
    "self-speculation": "Enable Inkling greedy self-speculation.",
    "merge-decode-core": "Run terminal and continuing Inkling decode rows together at each depth.",
    "merge-prefill-core": "Share each CORE with terminal rows and rows that continue past it.",
    "decode-state-slots": "Keep Inkling decode state in GPU buffers indexed by MRv2 request slot.",
    "unified-coda": "Batch Inkling CODA rows after different final CORE passes.",
    "cross-depth-decode": "Batch compatible Inkling decode CORE rows across pass depths.",
    "split-prefill-coda": "Use spare CODA capacity for part of a ready Inkling prompt chunk.",
    "silu-and-mul": "Use the compiled RLT SiLU-and-Mul kernel in Ouro.",
    "v1-enable-merge": "Prioritize work that saves a successor dispatch.",
    "v1-enable-coda-for-prelude-merge": "Use known CODA continuations to refill PRELUDE.",
    "v1-enable-full-core": "Prioritize full CORE batches and fill across compatible depths.",
    "v1-enable-cross-depth": "Allow V1 to pack compatible CORE depths together.",
    "v1-enable-decode-reservation": "Reserve space for decode when sizing prefill entries.",
}


def add_runtime_args(parser: ArgumentParser) -> None:
    group = parser.add_argument_group("RLT")
    for option, help_text in _BOOL_OPTIONS.items():
        group.add_argument(f"--rlt-{option}", action=BooleanOptionalAction, help=help_text)
    group.add_argument(
        "--rlt-prefill-chunk-size", type=int, help="Maximum prompt tokens in one chunk."
    )
    group.add_argument(
        "--rlt-prefill-window", type=int, help="Maximum uncompleted prefill CORE rows."
    )
    group.add_argument(
        "--rlt-speculative-tokens",
        type=int,
        help="Maximum drafts per block. Default: one candidate.",
    )
    group.add_argument("--rlt-scheduler-policy", choices=SCHEDULER_POLICIES)
    group.add_argument("--rlt-v1-policy-order", choices=POLICY_ORDERS)
    group.add_argument("--rlt-v1-aging-steps", type=int, help="Nonempty dispatches before aging.")


def apply_runtime_args(args: Namespace) -> None:
    options = dict(args.additional_config or {})
    for flag in (*_BOOL_OPTIONS, "prefill-chunk-size", "prefill-window", "speculative-tokens",
                 "scheduler-policy", "v1-policy-order", "v1-aging-steps"):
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
