"""Forced token replay with synthetic, pass-specific Q/K/V."""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
from time import perf_counter

from oracle import capture, correct, dense


def workload(length, concurrency):
    def tokens(row, n, offset):
        return [(31 * i + 97 * row + offset) % 4093 + 32 for i in range(n)]

    return [
        dict(prompt=tokens(r, length, 5), forced=tokens(r, 64, 809)) for r in range(concurrency)
    ]


def run(rows, mode, recorded=None):
    trace, outputs = {}, {}
    for row, request in enumerate(rows):
        history = list(request["prompt"])
        for step, forced in enumerate(request["forced"]):
            pos = len(history) - 1
            for head in range(2):
                identity = f"{row}/{pos}/0/{head}"
                state = (history[-1] / 4096, head + 0.25)
                for depth in range(1, 5):
                    q = (state[0] + depth / 4, state[1] - depth / 7)
                    kv = {}
                    for p, token in enumerate(history):
                        angle = token * 0.091 + p * 0.17 + head + depth
                        kv[p] = (
                            (math.sin(angle), math.cos(angle)),
                            (math.cos(angle * 0.7), math.sin(angle * 0.3)),
                        )
                    if mode == "dense" or depth == 1:
                        state = dense(q, kv, pos)
                    elif depth == 2:
                        supplied = recorded[identity] if mode == "precomputed" else None
                        ref = capture(q, kv, pos, max(1, math.ceil(len(kv) * 0.1)), supplied)
                        state = ref.output
                    else:
                        trace[f"{identity}/{depth}"] = list(ref.keys)
                        state = correct(q, kv, ref)
                    outputs[f"{identity}/{depth}"] = state
            history.append(forced)
    return trace, outputs


def replay(rows, directory):
    path = directory / "indices.json"
    # Untimed preparation pass; the timed online run selects independently.
    trace, _ = run(rows, "online")
    path.write_text(
        json.dumps(
            {key[:-2]: value for key, value in trace.items() if key.endswith("/3")}, sort_keys=True
        )
    )
    start = perf_counter()
    recorded = json.loads(path.read_text())
    load_ms = (perf_counter() - start) * 1000
    results, elapsed = {}, {}
    for mode in ("dense", "precomputed", "online"):
        start = perf_counter()
        results[mode] = run(rows, mode, recorded)
        elapsed[mode] = (perf_counter() - start) * 1000
    actual, online = results["online"]
    used, pre = results["precomputed"]
    if actual != used:
        raise AssertionError("consumed absolute indices differ")
    delta = max(abs(a - b) for k in online for a, b in zip(online[k], pre[k]))
    if delta > 1e-12:
        raise AssertionError("sparse outputs differ")
    return dict(
        consumes=len(actual),
        max_sparse_delta=delta,
        indices_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        load_ms_excluded=load_ms,
        cpu_ms=elapsed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", action="store_true")
    args = parser.parse_args()
    if args.manifest:
        print(
            json.dumps(
                [
                    dict(context=n, concurrency=c, kind="synthetic", requests=workload(n, c))
                    for n in (512, 2048, 8192)
                    for c in (1, 4)
                ]
            )
        )
    else:
        with tempfile.TemporaryDirectory() as temp:
            print(json.dumps(replay(workload(12, 2), Path(temp)), indent=2))
