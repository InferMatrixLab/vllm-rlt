"""Interim RFC #236 gate scorer: B (plugin) vs C (native fallback), 5090 runs."""

import glob
import json
import statistics

CASES = [
    "W1a",
    "W1b",
    "W2",
    "W3a",
    "W3b",
    "W3c",
    "W3d",
    "W4",
    "W5a",
    "W5b",
    "W6a",
    "W6b",
    "W7a",
    "W7b",
]
ARMS = [
    ("B", "/workspace/wym/bench-results/B-8de28fd", "rlt-full"),
    ("C", "/workspace/wym/bench-results/C-native", "native"),
]
METRICS = ["output_throughput", "p50_ttft_ms", "p95_ttft_ms", "p50_tpot_ms", "p95_tpot_ms"]


def _load(path):
    with open(path) as fh:
        return json.load(fh)


total_pass = total_meas = 0
fails = []
for case in CASES:
    meds = {}
    for arm, directory, suffix in ARMS:
        files = sorted(glob.glob(f"{directory}/{case}-{suffix}-*.json"))
        if not files:
            continue
        runs = [_load(f) for f in files]
        meds[arm] = {m: statistics.median([x[m] for x in runs]) for m in METRICS}
    if "B" not in meds or "C" not in meds:
        continue
    B, C = meds["B"], meds["C"]
    gates = [
        ("thr", B["output_throughput"] / C["output_throughput"]),
        ("ttft50", C["p50_ttft_ms"] / B["p50_ttft_ms"]),
        ("ttft95", C["p95_ttft_ms"] / B["p95_ttft_ms"]),
        ("tpot50", C["p50_tpot_ms"] / B["p50_tpot_ms"]),
        ("tpot95", C["p95_tpot_ms"] / B["p95_tpot_ms"]),
    ]
    npass = sum(1 for _, v in gates if v >= 0.95)
    total_pass += npass
    total_meas += 5
    for name, v in gates:
        if v < 0.95:
            fails.append(f"{case}:{name}={v:.2f}")
    print(f"CASE {case}: {npass}/5  " + "  ".join(f"{n}={v:.2f}" for n, v in gates))
print(f"SCORE: {total_pass}/{total_meas}")
print("FAILS: " + " ".join(fails))
