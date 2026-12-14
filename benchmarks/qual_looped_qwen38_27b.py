#!/usr/bin/env python3
"""Reproducible serving qualification harness for Looped Qwen3.8-27B (v3.1).

Evaluates Arm A (Native vLLM fixed full depth), Arm B (vLLM-RLT fixed full
depth), and Arm C (vLLM-RLT request-level dynamic depth: 25% 1-loop, 25%
2-loop, 50% 3-loop) against identical server configurations and a frozen
tokenized replay corpus (RFC #236 Section 4.3).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import signal
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np


@dataclass(frozen=True)
class WorkloadCase:
    case_id: str
    group: str
    prompt_key: str
    output_cap: int
    concurrency: int
    requests: int
    ignore_eos: bool


ALL_CASES: tuple[WorkloadCase, ...] = (
    WorkloadCase("W1-C1-N8", "W1", "fixed_128_64", 128, 1, 8, True),
    WorkloadCase("W1-C1-N64", "W1", "fixed_128_64", 128, 1, 64, True),
    WorkloadCase("W2-C32-N64", "W2", "fixed_128_64", 128, 32, 64, True),
    WorkloadCase("W3-C1-N8", "W3", "fixed_4096_64", 128, 1, 8, True),
    WorkloadCase("W3-C1-N64", "W3", "fixed_4096_64", 128, 1, 64, True),
    WorkloadCase("W3-C4-N8", "W3", "fixed_4096_64", 128, 4, 8, True),
    WorkloadCase("W3-C16-N32", "W3", "fixed_4096_64", 128, 16, 32, True),
    WorkloadCase("W4-C32-N64", "W4", "fixed_4096_64", 128, 32, 64, True),
    WorkloadCase("W5-C8-N32", "W5", "fixed_1024_64", 512, 8, 32, True),
    WorkloadCase("W5-C8-N64", "W5", "fixed_1024_64", 512, 8, 64, True),
    WorkloadCase("W6-C8-N64", "W6", "sharegpt_256", 512, 8, 64, False),
    WorkloadCase("W6-C8-N256", "W6", "sharegpt_256", 512, 8, 256, False),
    WorkloadCase("W7-C32-N64", "W7", "sharegpt_256", 512, 32, 64, False),
    WorkloadCase("W7-C32-N256", "W7", "sharegpt_256", 512, 32, 256, False),
)
CASE_BY_ID = {c.case_id: c for c in ALL_CASES}


def build_dynamic_targets(prompts: list[list[int]]) -> list[int | None]:
    """Assign 25% 1-loop, 25% 2-loop, 50% 3-loop (half explicit 3, half omitted)."""
    n = len(prompts)
    by_len = sorted(range(n), key=lambda i: (len(prompts[i]), i))
    pattern = (1, 2, 3, None)
    assigned: list[int | None] = [None] * n
    for g in range(0, n, 4):
        group_indices = by_len[g : g + 4]
        rot = (g // 4) % 4
        for offset, orig_idx in enumerate(group_indices):
            assigned[orig_idx] = pattern[(offset + rot) % 4]
    return assigned


def load_case_prompts(corpus: dict[str, Any], case: WorkloadCase) -> list[list[int]]:
    raw = corpus.get(case.prompt_key)
    if not isinstance(raw, list) or len(raw) < case.requests:
        got = len(raw) if isinstance(raw, list) else 0
        raise ValueError(
            f"Corpus key {case.prompt_key!r} has {got} prompts, "
            f"but {case.case_id} requires {case.requests}"
        )
    if case.prompt_key == "sharegpt_256":
        return [item["prompt_token_ids"] for item in raw[: case.requests]]
    return list(raw[: case.requests])


def build_synthetic_corpus(seed: int = 0) -> dict[str, Any]:
    """Generate a deterministic token-ID corpus for W1–W5 when no ShareGPT corpus is supplied."""
    rng = np.random.default_rng(seed)

    def _make_fixed(length: int, count: int) -> list[list[int]]:
        return rng.integers(100, 10_000, size=(count, length), dtype=np.int64).tolist()

    return {
        "fixed_128_64": _make_fixed(128, 64),
        "fixed_1024_64": _make_fixed(1024, 64),
        "fixed_4096_64": _make_fixed(4096, 64),
    }


def build_server_cmd(
    engine: str,
    *,
    model_dir: str,
    adapter_ckpt: str,
    served_name: str,
    port: int,
    kv_cache_bytes: int,
    max_num_batched_tokens: int,
    vllm_bin: str,
    vllm_rlt_bin: str,
) -> list[str]:
    exe = vllm_rlt_bin if engine == "rlt" else vllm_bin
    graph_cfg = json.dumps(
        {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": [1, 2, 4, 8, 16, 24, 32],
        },
        separators=(",", ":"),
    )
    hf_overrides = json.dumps(
        {
            "architectures": ["LoopedQwen3_5ForCausalLM"],
            "looped_qwen": {"ckpt_path": adapter_ckpt, "num_passes": 3},
        },
        separators=(",", ":"),
    )
    kernel_cfg = json.dumps(
        {"enable_jit_warmup": False, "enable_flashinfer_autotune": False},
        separators=(",", ":"),
    )
    return [
        exe,
        "serve",
        model_dir,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        served_name,
        "--dtype",
        "bfloat16",
        "--generation-config",
        "vllm",
        "--seed",
        "0",
        "--async-scheduling",
        "--enable-chunked-prefill",
        "--no-enable-prefix-caching",
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "32",
        "--max-num-batched-tokens",
        str(max_num_batched_tokens),
        "--kv-cache-memory-bytes",
        str(kv_cache_bytes),
        "--gpu-memory-utilization",
        "0.93",
        "--disable-log-requests",
        "--kernel-config",
        kernel_cfg,
        "-cc",
        graph_cfg,
        "--hf-overrides",
        hf_overrides,
    ]


async def wait_for_server(
    base_url: str, proc: subprocess.Popen[bytes], timeout_s: float = 420.0
) -> None:
    t0 = time.monotonic()
    async with aiohttp.ClientSession() as session:
        while time.monotonic() - t0 < timeout_s:
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited prematurely with code {proc.returncode}")
            try:
                async with session.get(
                    f"{base_url}/health", timeout=aiohttp.ClientTimeout(total=3)
                ) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                pass
            await asyncio.sleep(1.0)
    raise TimeoutError(f"Server at {base_url} did not become healthy within {timeout_s}s")


def stop_server(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)


async def send_one_completion(
    session: aiohttp.ClientSession,
    base_url: str,
    served_name: str,
    prompt_ids: list[int],
    *,
    max_tokens: int,
    ignore_eos: bool,
    target_loops: int | None,
    capture_tokens: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": served_name,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 0,
        "ignore_eos": ignore_eos,
        "stream": True,
        "return_token_ids": True,
        "stream_options": {"include_usage": True},
    }
    if target_loops is not None:
        payload["vllm_xargs"] = {"rlt_target_loops": target_loops}

    t_submit = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    usage_completion_tokens: int | None = None
    streamed_token_count = 0
    token_ids: list[int] = []
    finish_reason: str | None = None
    saw_done = False

    async with session.post(
        f"{base_url}/v1/completions",
        json=payload,
        timeout=aiohttp.ClientTimeout(total=1800),
    ) as resp:
        if resp.status != 200:
            body = await resp.text()
            raise RuntimeError(f"HTTP {resp.status}: {body[:400]}")
        buf = b""
        async for raw_chunk in resp.content.iter_any():
            buf += raw_chunk
            while b"\n" in buf:
                line_b, buf = buf.split(b"\n", 1)
                line = line_b.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    saw_done = True
                    continue
                now = time.perf_counter()
                obj = json.loads(data_str)
                if obj.get("usage") and obj["usage"].get("completion_tokens") is not None:
                    usage_completion_tokens = int(obj["usage"]["completion_tokens"])
                choices = obj.get("choices") or []
                if choices:
                    c0 = choices[0]
                    if c0.get("finish_reason") is not None:
                        finish_reason = c0["finish_reason"]
                    txt = c0.get("text")
                    tids = c0.get("token_ids")
                    has_tok = bool(tids) or bool(txt)
                    if has_tok:
                        if t_first is None:
                            t_first = now
                        t_last = now
                        if tids:
                            streamed_token_count += len(tids)
                            if capture_tokens:
                                token_ids.extend(int(t) for t in tids)

    if not saw_done or finish_reason not in ("stop", "length") or usage_completion_tokens is None:
        raise RuntimeError(
            "Invalid or incomplete streaming completion: "
            f"saw_done={saw_done}, finish_reason={finish_reason!r}, "
            f"usage_completion_tokens={usage_completion_tokens!r}"
        )
    if t_first is None or t_last is None or usage_completion_tokens <= 0:
        raise RuntimeError(
            f"Completion produced no output tokens (usage={usage_completion_tokens})"
        )
    out_tokens = usage_completion_tokens
    if streamed_token_count != out_tokens:
        raise RuntimeError(
            f"Streamed token_ids count ({streamed_token_count}) != usage tokens ({out_tokens})"
        )
    if ignore_eos and out_tokens != max_tokens:
        raise RuntimeError(f"ignore_eos=True expected {max_tokens} output tokens, got {out_tokens}")
    if capture_tokens and len(token_ids) != out_tokens:
        raise RuntimeError(
            f"Captured token_ids count ({len(token_ids)}) != usage tokens ({out_tokens})"
        )
    t_done = t_last
    ttft_ms = (t_first - t_submit) * 1000.0
    e2e_ms = (t_done - t_submit) * 1000.0
    tpot_ms = ((t_done - t_first) * 1000.0 / (out_tokens - 1)) if out_tokens > 1 else 0.0
    rec: dict[str, Any] = {
        "prompt_tokens": len(prompt_ids),
        "output_tokens": out_tokens,
        "target_loops": target_loops,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_ms": e2e_ms,
        "finish_reason": finish_reason,
    }
    if capture_tokens:
        rec["token_ids"] = token_ids
    return rec


async def run_wave(
    base_url: str,
    served_name: str,
    prompts: list[list[int]],
    *,
    max_tokens: int,
    concurrency: int,
    ignore_eos: bool,
    targets: list[int | None] | None = None,
    capture_tokens: bool = False,
) -> dict[str, Any]:
    n = len(prompts)
    results: list[dict[str, Any] | None] = [None] * n
    next_idx = 0
    connector = aiohttp.TCPConnector(limit=max(concurrency + 8, 64))

    async with aiohttp.ClientSession(connector=connector) as session:
        t_wall0 = time.perf_counter()

        async def worker() -> None:
            nonlocal next_idx
            while True:
                idx = next_idx
                if idx >= n:
                    return
                next_idx += 1
                tgt = None if targets is None else targets[idx]
                results[idx] = await send_one_completion(
                    session,
                    base_url,
                    served_name,
                    prompts[idx],
                    max_tokens=max_tokens,
                    ignore_eos=ignore_eos,
                    target_loops=tgt,
                    capture_tokens=capture_tokens,
                )

        await asyncio.gather(*(worker() for _ in range(min(concurrency, n))))
        wall_s = time.perf_counter() - t_wall0

    recs = [r for r in results if r is not None]
    total_out = sum(r["output_tokens"] for r in recs)
    ttfts = np.array([r["ttft_ms"] for r in recs], dtype=np.float64)
    tpots = np.array([r["tpot_ms"] for r in recs if r["output_tokens"] > 1], dtype=np.float64)
    e2es = np.array([r["e2e_ms"] for r in recs], dtype=np.float64)

    summary = {
        "requests": n,
        "concurrency": concurrency,
        "wall_s": wall_s,
        "total_output_tokens": total_out,
        "output_tok_s": total_out / wall_s,
        "ttft_p50_ms": float(np.percentile(ttfts, 50)),
        "ttft_p95_ms": float(np.percentile(ttfts, 95)),
        "tpot_p50_ms": float(np.percentile(tpots, 50)) if len(tpots) else 0.0,
        "tpot_p95_ms": float(np.percentile(tpots, 95)) if len(tpots) else 0.0,
        "e2e_p50_ms": float(np.percentile(e2es, 50)),
        "e2e_p95_ms": float(np.percentile(e2es, 95)),
    }
    return {"summary": summary, "requests": recs}


def aggregate_waves(waves: list[dict[str, Any]]) -> dict[str, Any]:
    sums = [w["summary"] for w in waves]
    return {
        "num_waves": len(sums),
        "output_tok_s": float(statistics.median(s["output_tok_s"] for s in sums)),
        "ttft_p50_ms": float(statistics.median(s["ttft_p50_ms"] for s in sums)),
        "ttft_p95_ms": float(statistics.median(s["ttft_p95_ms"] for s in sums)),
        "tpot_p50_ms": float(statistics.median(s["tpot_p50_ms"] for s in sums)),
        "tpot_p95_ms": float(statistics.median(s["tpot_p95_ms"] for s in sums)),
        "e2e_p50_ms": float(statistics.median(s["e2e_p50_ms"] for s in sums)),
        "e2e_p95_ms": float(statistics.median(s["e2e_p95_ms"] for s in sums)),
        "median_output_tokens": float(statistics.median(s["total_output_tokens"] for s in sums)),
        "per_wave": sums,
    }


async def run_engine_suite(
    engine: str,
    cases: list[WorkloadCase],
    corpus: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"server_{engine}.log"
    cmd = build_server_cmd(
        engine,
        model_dir=args.model_dir,
        adapter_ckpt=args.adapter_ckpt,
        served_name=args.served_name,
        port=args.port,
        kv_cache_bytes=args.kv_cache_bytes,
        max_num_batched_tokens=args.max_num_batched_tokens,
        vllm_bin=args.vllm_bin,
        vllm_rlt_bin=args.vllm_rlt_bin,
    )
    env = os.environ.copy()
    env["VLLM_PLUGINS"] = "rlt"
    env["VLLM_LOOPED_CKPT"] = args.adapter_ckpt
    env["VLLM_LOOPED_NUM_PASSES"] = "3"

    with open(log_path, "wb") as log_f:
        proc = subprocess.Popen(
            cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        base_url = f"http://127.0.0.1:{args.port}"
        try:
            await wait_for_server(base_url, proc)
            parity_wave = await run_wave(
                base_url,
                args.served_name,
                corpus["fixed_128_64"][:2],
                max_tokens=64,
                concurrency=1,
                ignore_eos=True,
                capture_tokens=True,
            )
            results: dict[str, Any] = {
                "engine": engine,
                "cmd": cmd,
                "parity_check": parity_wave["requests"],
                "fixed": {},
                "dynamic": {},
            }
            for case in cases:
                prompts = load_case_prompts(corpus, case)
                for _ in range(args.warmups):
                    w_n = min(len(prompts), max(case.concurrency, 4))
                    await run_wave(
                        base_url,
                        args.served_name,
                        prompts[:w_n],
                        max_tokens=min(case.output_cap, 32),
                        concurrency=min(case.concurrency, w_n),
                        ignore_eos=case.ignore_eos,
                    )
                fixed_waves = [
                    await run_wave(
                        base_url,
                        args.served_name,
                        prompts,
                        max_tokens=case.output_cap,
                        concurrency=case.concurrency,
                        ignore_eos=case.ignore_eos,
                    )
                    for _ in range(args.waves)
                ]
                results["fixed"][case.case_id] = aggregate_waves(fixed_waves)
                (out_dir / f"raw_{engine}_fixed_{case.case_id}.json").write_text(
                    json.dumps(fixed_waves, indent=2)
                )

                if engine == "rlt" and args.dynamic:
                    targets = build_dynamic_targets(prompts)
                    for _ in range(args.warmups):
                        w_n = min(len(prompts), max(case.concurrency, 4))
                        await run_wave(
                            base_url,
                            args.served_name,
                            prompts[:w_n],
                            max_tokens=min(case.output_cap, 32),
                            concurrency=min(case.concurrency, w_n),
                            ignore_eos=case.ignore_eos,
                            targets=targets[:w_n],
                        )
                    dyn_waves = [
                        await run_wave(
                            base_url,
                            args.served_name,
                            prompts,
                            max_tokens=case.output_cap,
                            concurrency=case.concurrency,
                            ignore_eos=case.ignore_eos,
                            targets=targets,
                        )
                        for _ in range(args.waves)
                    ]
                    results["dynamic"][case.case_id] = aggregate_waves(dyn_waves)
                    (out_dir / f"raw_{engine}_dynamic_{case.case_id}.json").write_text(
                        json.dumps(dyn_waves, indent=2)
                    )
                (out_dir / f"summary_{engine}.json").write_text(json.dumps(results, indent=2))
            return results
        finally:
            stop_server(proc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Looped Qwen3.8-27B A100 qualification harness")
    parser.add_argument("--model-dir", required=True, help="Local Qwen3.8-27B checkpoint dir")
    parser.add_argument("--adapter-ckpt", required=True, help="Local v3.1/ckpt_200.safetensors")
    parser.add_argument(
        "--corpus",
        help="Frozen replay corpus JSON (required for W6/W7; optional with --synthetic-corpus)",
    )
    parser.add_argument(
        "--synthetic-corpus",
        action="store_true",
        help="Generate deterministic synthetic W1–W5 prompts instead of reading --corpus",
    )
    parser.add_argument("--served-name", default="looped-qwen38-27b")
    parser.add_argument("--cases", default="all", help="Comma-separated case IDs or 'all'")
    parser.add_argument("--engines", default="native,rlt")
    parser.add_argument("--port", type=int, default=8015)
    parser.add_argument("--kv-cache-bytes", type=int, default=19_327_352_832)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--waves", type=int, default=3)
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--vllm-bin", default=shutil.which("vllm") or "vllm")
    parser.add_argument("--vllm-rlt-bin", default=shutil.which("vllm-rlt") or "vllm-rlt")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    if args.synthetic_corpus:
        corpus = build_synthetic_corpus(seed=0)
    elif args.corpus:
        corpus = json.loads(Path(args.corpus).read_text())
    else:
        parser.error("Provide --corpus <path> or --synthetic-corpus")
    cases = (
        list(ALL_CASES)
        if args.cases == "all"
        else [CASE_BY_ID[c.strip()] for c in args.cases.split(",") if c.strip()]
    )
    # Fail fast if parity prompts or any requested case lack rows in the selected corpus.
    parity_prompts = corpus.get("fixed_128_64")
    if not isinstance(parity_prompts, list) or len(parity_prompts) < 2:
        raise ValueError("Corpus must provide at least 2 prompts under 'fixed_128_64' for parity")
    for case in cases:
        load_case_prompts(corpus, case)

    async def _run() -> None:
        summaries: dict[str, dict[str, Any]] = {}
        for eng in [e.strip() for e in args.engines.split(",") if e.strip()]:
            summaries[eng] = await run_engine_suite(eng, cases, corpus, args)
        if "native" in summaries and "rlt" in summaries:
            p_nat = summaries["native"]["parity_check"]
            p_rlt = summaries["rlt"]["parity_check"]
            if len(p_nat) != 2 or len(p_rlt) != 2:
                raise RuntimeError("Expected exactly 2 serial parity prompts per engine")
            for idx, (a, b) in enumerate(zip(p_nat, p_rlt, strict=True)):
                ta, tb = a.get("token_ids", []), b.get("token_ids", [])
                if len(ta) != 64 or ta != tb:
                    raise RuntimeError(
                        f"Serial greedy parity mismatch on prompt {idx}: "
                        f"native={len(ta)} tokens, rlt={len(tb)} tokens"
                    )

    asyncio.run(_run())


if __name__ == "__main__":
    main()
