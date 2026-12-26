"""Freeze SenseNova workloads and replay them with the vLLM serving benchmark."""

import argparse
import asyncio
import hashlib
import json
import random
from math import isfinite
from pathlib import Path
from statistics import median

WORKLOADS = {
    "W1-C1-N8": (128, 128, 1, 8),
    "W1-C1-N64": (128, 128, 1, 64),
    "W2-C32-N64": (128, 128, 32, 64),
    "W3-C1-N8": (4096, 128, 1, 8),
    "W3-C1-N64": (4096, 128, 1, 64),
    "W3-C4-N8": (4096, 128, 4, 8),
    "W3-C16-N32": (4096, 128, 16, 32),
    "W4-C32-N64": (4096, 128, 32, 64),
    "W5-C8-N32": (1024, 512, 8, 32),
    "W5-C8-N64": (1024, 512, 8, 64),
    "W6-C8-N64": (0, 512, 8, 64),
    "W6-C8-N256": (0, 512, 8, 256),
    "W7-C32-N64": (0, 512, 32, 64),
    "W7-C32-N256": (0, 512, 32, 256),
}
SHAREGPT_SHA256 = "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"
METRICS = ("output_throughput", "p50_ttft_ms", "p95_ttft_ms", "p50_tpot_ms", "p95_tpot_ms")


def freeze(tokenizer, corpus):
    vocab = sorted(set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids))
    prompts = {
        length: random.Random(length).choices(vocab, k=64 * length) for length in (128, 1024, 4096)
    }
    token_lists = {
        str(length): [ids[i : i + length] for i in range(0, len(ids), length)]
        for length, ids in prompts.items()
    }
    if corpus is not None:
        with corpus.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != SHAREGPT_SHA256:
            raise ValueError(f"Unexpected ShareGPT SHA-256: {digest}")
        conversations = json.loads(corpus.read_bytes())
        conversations = [row for row in conversations if len(row.get("conversations", [])) >= 2]
        random.Random(0).shuffle(conversations)
        selected = []
        seen = set()
        for row in conversations:
            ids = tokenizer.encode(row["conversations"][0]["value"], add_special_tokens=False)
            key = tuple(ids)
            if not 4 <= len(ids) <= 1024 or key in seen:
                continue
            seen.add(key)
            selected.append(ids)
            if len(selected) == 256:
                break
        if len(selected) != 256:
            raise ValueError("The ShareGPT corpus must yield 256 distinct valid prompts")
        token_lists["0"] = selected
    return token_lists


def valid_result(row, prompts, length, output, digest):
    count = len(prompts)
    sizes = row["output_lens"]
    return (
        row["workload_sha256"] == digest
        and row["completed"] == count
        and row["failed"] == 0
        and not any(row.get("errors", ()))
        and row["input_lens"] == [len(ids) for ids in prompts]
        and len(sizes) == count
        and all(0 < n <= output for n in sizes)
        and (not length or sizes == [output] * count)
        and all(isfinite(row[key]) and row[key] > 0 for key in METRICS)
    )


async def run(args, tokenizer):
    from vllm.benchmarks.datasets import SampleRequest
    from vllm.benchmarks.serve import TaskType, benchmark

    frozen_bytes = args.frozen.read_bytes()
    frozen = json.loads(frozen_bytes)
    digest = hashlib.sha256(frozen_bytes).hexdigest()
    if args.workload == "all":
        names = WORKLOADS
    else:
        names = {name: WORKLOADS[name] for name in args.workload.split(",")}
    args.output.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, (length, output, cap, count) in names.items():
        prompts = frozen[str(length)][:count]
        if len(prompts) != count or (length and any(len(ids) != length for ids in prompts)):
            raise ValueError(f"Invalid frozen prompts for {name}")
        requests = [
            SampleRequest(ids, len(ids), output, request_id=f"{name}-{i}")
            for i, ids in enumerate(prompts)
        ]
        for repetition in range(1, args.repetitions + 1):
            path = args.output / f"{name}-{args.arm}-{repetition}.json"
            if path.is_file():
                row = json.loads(path.read_text())
                if row.get("workload_sha256") != digest:
                    raise ValueError(f"Existing result uses different prompts: {path}")
            else:
                print(f"{name} {args.arm} run {repetition}", flush=True)
                row = await benchmark(
                    task_type=TaskType.GENERATION,
                    endpoint_type="openai",
                    api_url=f"{args.url}/v1/completions",
                    base_url=args.url,
                    model_id="sensenova",
                    model_name="sensenova",
                    tokenizer=tokenizer,
                    input_requests=requests,
                    logprobs=None,
                    request_rate=float("inf"),
                    burstiness=1,
                    disable_tqdm=True,
                    num_warmups=1,
                    profile=False,
                    selected_percentile_metrics=["ttft", "tpot", "itl", "e2el"],
                    selected_percentiles=[50, 95],
                    ignore_eos=bool(length),
                    goodput_config_dict={},
                    max_concurrency=cap,
                    lora_modules=None,
                    extra_headers=None,
                    extra_body={"temperature": 0},
                    ready_check_timeout_sec=0,
                )
                row["workload_sha256"] = digest
                path.write_text(json.dumps(row) + "\n")
            if not valid_result(row, prompts, length, output, digest):
                failed.append(path.name)
    if failed:
        raise SystemExit(f"Failed workload checks: {', '.join(failed)}")


def summarize(frozen, output, candidate="rlt-full"):
    frozen_bytes = frozen.read_bytes()
    digest = hashlib.sha256(frozen_bytes).hexdigest()
    tokens = json.loads(frozen_bytes)
    print(
        f"| Case | Runs/arm | Native tok/s | {candidate} tok/s | Throughput | "
        "TTFT P50/P95 | TPOT P50/P95 | Gate |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for name, (length, output_tokens, _, count) in WORKLOADS.items():
        groups = []
        # Include every measured repetition, including follow-ups. Gaps and
        # unequal arm sizes cannot silently become a passing three-run result.
        for arm in ("native", candidate):
            paths = list(output.glob(f"{name}-{arm}-[0-9]*.json"))
            groups.append(paths)
        runs, other = map(len, groups)
        if runs < 3 or other != runs:
            print(f"| {name} | {runs} / {other} | | | | | | Pending |")
            continue
        prompts = tokens.get(str(length), [])[:count]
        if (
            len(prompts) != count
            or (length and any(len(ids) != length for ids in prompts))
            or any(
                {path.stem.rsplit("-", 1)[1] for path in paths}
                != {str(i) for i in range(1, runs + 1)}
                for paths in groups
            )
        ):
            print(f"| {name} | {runs} | | | | | | Invalid run |")
            continue
        records = [[json.loads(p.read_text()) for p in paths] for paths in groups]
        if any(
            not valid_result(row, prompts, length, output_tokens, digest)
            for group in records
            for row in group
        ):
            print(f"| {name} | {runs} | | | | | | Invalid run |")
            continue
        native, rlt = [[median(row[k] for row in group) for k in METRICS] for group in records]
        throughput = rlt[0] / native[0]
        latencies = [a / b for a, b in zip(native[1:], rlt[1:], strict=True)]
        gate = "Pass" if min(throughput, *latencies) >= 0.95 else "Fail"
        t50, t95, p50, p95 = latencies
        print(
            f"| {name} | {runs} | {native[0]:.2f} | {rlt[0]:.2f} | {throughput:.1%} | "
            f"{t50:.1%} / {t95:.1%} | {p50:.1%} / {p95:.1%} | {gate} |"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("frozen", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("freeze")
    create.add_argument("--sharegpt", type=Path)
    replay = commands.add_parser("run")
    replay.add_argument("arm", choices=("native", "rlt-full", "rlt-cdb"))
    replay.add_argument("url")
    replay.add_argument("output", type=Path)
    replay.add_argument("--workload", default="all", help="Comma-separated workload names or all")
    replay.add_argument("--repetitions", default=3, type=int)
    summary = commands.add_parser("summarize")
    summary.add_argument("output", type=Path)
    summary.add_argument("--candidate", choices=("rlt-full", "rlt-cdb"), default="rlt-full")
    args = parser.parse_args()
    if args.command == "summarize":
        summarize(args.frozen, args.output, args.candidate)
        return

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint, local_files_only=True, trust_remote_code=False
    )
    if args.command == "freeze":
        args.frozen.write_text(
            json.dumps(freeze(tokenizer, args.sharegpt), separators=(",", ":")) + "\n"
        )
    else:
        asyncio.run(run(args, tokenizer))


if __name__ == "__main__":
    main()
