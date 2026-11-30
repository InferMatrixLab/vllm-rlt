"""Benchmark Dory's SiLU product and justnorm operator against eager Torch."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

import torch
import triton

from vllm_rlt.kernels.activation import (
    silu_mul_and_justnorm,
    silu_mul_and_justnorm_reference,
)
from vllm_rlt.kernels.dory_triton import (
    silu_mul_and_justnorm_strided_triton,
    silu_mul_and_justnorm_triton,
)

DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _graph_latency(fn, graph_calls: int, graph_replays: int) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(graph_calls):
            fn()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(graph_replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (graph_calls * graph_replays)


def _parse_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",")]


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    paths = (
        "csrc/activation/silu_mul_and_norm.cu",
        "csrc/ops.h",
        "csrc/torch_bindings.cpp",
        "setup.py",
        "vllm_rlt/kernels/activation.py",
        "vllm_rlt/kernels/dory_triton.py",
        "vllm_rlt/models/dory.py",
        "benchmarks/kernels/silu_mul_and_justnorm.py",
    )
    return {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in paths}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="1,16,128")
    parser.add_argument("--widths", default="7168")
    parser.add_argument("--dtypes", default="bfloat16,float16,float32")
    parser.add_argument("--layouts", default="separate,packed")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--graph-calls", type=int, default=20)
    parser.add_argument("--graph-replays", type=int, default=20)
    parser.add_argument("--triton-num-warps", type=int, default=8)
    parser.add_argument(
        "--skip-correctness",
        action="store_true",
        help="Skip output comparison and measure latency only",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    if args.repeats < 3:
        raise ValueError("Use at least three timing repetitions")

    torch.manual_seed(0)
    device = torch.cuda.current_device()
    results = []
    rng = random.Random(0)
    with torch.inference_mode():
        for dtype_name in args.dtypes.split(","):
            dtype = DTYPES[dtype_name]
            for width in _parse_ints(args.widths):
                for rows in _parse_ints(args.rows):
                    for layout in args.layouts.split(","):
                        if layout == "packed":
                            projection = torch.randn((rows, 2 * width), device=device, dtype=dtype)
                            gate, up = projection.chunk(2, dim=-1)
                        elif layout == "interleaved":
                            projection = torch.randn((rows, 2 * width), device=device, dtype=dtype)
                            gate, up = projection[..., ::2], projection[..., 1::2]
                        elif layout == "separate":
                            gate = torch.randn((rows, width), device=device, dtype=dtype)
                            up = torch.randn_like(gate)
                        else:
                            raise ValueError(f"Unknown layout: {layout}")

                        if not args.skip_correctness:
                            expected = silu_mul_and_justnorm_reference(gate, up)
                            actual_triton_strided = silu_mul_and_justnorm_strided_triton(
                                gate, up, num_warps=args.triton_num_warps
                            )
                            tolerance = (2e-5, 2e-6) if dtype == torch.float32 else (2e-3, 2e-4)
                            torch.testing.assert_close(
                                actual_triton_strided,
                                expected,
                                rtol=tolerance[0],
                                atol=tolerance[1],
                            )
                            if layout != "interleaved":
                                actual = silu_mul_and_justnorm(gate, up)
                                actual_triton = silu_mul_and_justnorm_triton(
                                    gate, up, num_warps=args.triton_num_warps
                                )
                                torch.testing.assert_close(
                                    actual,
                                    expected,
                                    rtol=tolerance[0],
                                    atol=tolerance[1],
                                )
                                torch.testing.assert_close(
                                    actual_triton,
                                    expected,
                                    rtol=tolerance[0],
                                    atol=tolerance[1],
                                )

                        backends = {
                            "torch_eager": lambda: silu_mul_and_justnorm_reference(gate, up),
                            "triton_strided": lambda: silu_mul_and_justnorm_strided_triton(
                                gate, up, num_warps=args.triton_num_warps
                            ),
                        }
                        if layout != "interleaved":
                            backends["cuda_native"] = lambda: silu_mul_and_justnorm(gate, up)
                            backends["triton"] = lambda: silu_mul_and_justnorm_triton(
                                gate, up, num_warps=args.triton_num_warps
                            )
                        samples = {name: [] for name in backends}
                        for _ in range(args.repeats):
                            order = list(backends)
                            rng.shuffle(order)
                            for name in order:
                                samples[name].append(
                                    _graph_latency(
                                        backends[name], args.graph_calls, args.graph_replays
                                    )
                                )

                        medians = {
                            name: statistics.median(values) for name, values in samples.items()
                        }
                        result = {
                            "dtype": dtype_name,
                            "rows": rows,
                            "width": width,
                            "layout": layout,
                            "median_us": medians,
                            "samples_us": samples,
                            "strided_speedup_vs_torch": medians["torch_eager"]
                            / medians["triton_strided"],
                        }
                        if layout != "interleaved":
                            result.update(
                                {
                                    "speedup_vs_torch": medians["torch_eager"]
                                    / medians["cuda_native"],
                                    "triton_speedup_vs_cuda_native": medians["cuda_native"]
                                    / medians["triton"],
                                    "triton_strided_slowdown_vs_triton": medians["triton_strided"]
                                    / medians["triton"],
                                }
                            )
                        results.append(result)

    report = {
        "gpu": torch.cuda.get_device_name(device),
        "device_index": device,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "seed": 0,
        "correctness_checked": not args.skip_correctness,
        "source_sha256": _source_hashes(),
        "repeats": args.repeats,
        "graph_calls": args.graph_calls,
        "graph_replays": args.graph_replays,
        "triton_num_warps": args.triton_num_warps,
        "results": results,
    }
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
