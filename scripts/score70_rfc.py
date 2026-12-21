#!/usr/bin/env python3
"""RFC 001 /70 gate scoring: median across reps, 14 cases x 5 metrics.

Gates: throughput B/A >= 0.95; TTFT A/B >= 0.95; TPOT A/B >= 0.95.
A rep is valid only when the benchmark recorded failed == 0,
completed == num_prompts > 0, no request errors, and all five required
metrics are finite positive numbers. Each arm requires at least three
valid reps per case; a case with too few valid reps counts all its
checks as FAIL.
"""

import glob
import json
import math
import statistics as st
import sys

DIR = sys.argv[1] if len(sys.argv) > 1 else "./bench-results"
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
METRICS = ["output_throughput", "p50_ttft_ms", "p95_ttft_ms", "p50_tpot_ms", "p95_tpot_ms"]
GATE = {
    "output_throughput": "B/A",
    "p50_ttft_ms": "A/B",
    "p95_ttft_ms": "A/B",
    "p50_tpot_ms": "A/B",
    "p95_tpot_ms": "A/B",
}
MIN_VALID_REPS = 3


def _positive_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _validate_result(data):
    """Return an error string for an invalid benchmark rep, or None."""
    if not isinstance(data, dict):
        return "result is not a JSON object"
    if "failed" not in data:
        return "missing failed count"
    failed = data["failed"]
    if isinstance(failed, bool) or not isinstance(failed, int) or failed != 0:
        return f"failed={failed!r}"
    if "completed" not in data or "num_prompts" not in data:
        return "missing completed/num_prompts"
    completed = data["completed"]
    num_prompts = data["num_prompts"]
    if isinstance(completed, bool) or not isinstance(completed, int) or completed <= 0:
        return f"invalid completed={completed!r}"
    if isinstance(num_prompts, bool) or not isinstance(num_prompts, int) or num_prompts <= 0:
        return f"invalid num_prompts={num_prompts!r}"
    if completed != num_prompts:
        return f"completed={completed} != num_prompts={num_prompts}"
    errors = data.get("errors")
    if errors:
        if isinstance(errors, list):
            if any(bool(error) for error in errors):
                return "request errors present"
        else:
            return "non-empty errors field"
    missing = [m for m in METRICS if not _positive_number(data.get(m))]
    if missing:
        return f"missing/invalid metrics: {','.join(missing)}"
    return None


def collect(case, arm):
    vals = {m: [] for m in METRICS}
    files = sorted(glob.glob(f"{DIR}/{case}-{arm}-*.json"))
    invalid = []
    valid = 0
    for f in files:
        try:
            with open(f) as fh:
                data = json.load(fh)
        except Exception as exc:  # noqa: BLE001 - report malformed JSON as invalid rep
            invalid.append((f, f"json load failed: {exc!r}"))
            continue
        reason = _validate_result(data)
        if reason is not None:
            invalid.append((f, reason))
            continue
        valid += 1
        for m in METRICS:
            vals[m].append(float(data[m]))
    medians = {m: (st.median(v) if valid else None) for m, v in vals.items()}
    return medians, valid, len(files), invalid


total_pass = 0
total_checks = 0
rows = []
warnings = []
for c in CASES:
    a, na, na_files, invalid_a = collect(c, "main")
    b, nb, nb_files, invalid_b = collect(c, "plugin")
    for arm, invalid in (("main", invalid_a), ("plugin", invalid_b)):
        for path, reason in invalid:
            warnings.append(f"INVALID {c}-{arm} {path}: {reason}")
    if na_files == 0 and nb_files == 0:
        continue
    enough_reps = na >= MIN_VALID_REPS and nb >= MIN_VALID_REPS
    if not enough_reps:
        warnings.append(
            f"INSUFFICIENT_VALID_REPS {c}: main={na}/{na_files} plugin={nb}/{nb_files}"
            f" (need >= {MIN_VALID_REPS} valid reps per arm)"
        )
    has_invalid_reps = bool(invalid_a or invalid_b)
    if has_invalid_reps:
        warnings.append(
            f"CASE_INVALID {c}: invalid reps present "
            f"(main={len(invalid_a)}/{na_files}, plugin={len(invalid_b)}/{nb_files})"
        )
    case_valid = enough_reps and not has_invalid_reps
    checks = []
    for m in METRICS:
        a_val = a[m]
        b_val = b[m]
        if a_val is None or b_val is None:
            checks.append((None, "FAIL"))
            continue
        r = b_val / a_val if GATE[m] == "B/A" else a_val / b_val
        verdict = "PASS" if case_valid and r >= 0.95 else "FAIL"
        checks.append((r, verdict))
    npass = sum(1 for _, v in checks if v == "PASS")
    total_pass += npass
    total_checks += len(checks)
    rows.append((c, na, nb, a, b, checks, npass))

print(
    "| Case | reps A/B | A tok/s | B tok/s | B/A | TTFT p50 A/B (A/B) "
    "| TTFT p95 | TPOT p50 | TPOT p95 | pass |"
)
print("|---|---|---|---|---|---|---|---|---|---|")


def num(v):
    return "n/a" if v is None else f"{v:.1f}"


for c, na, nb, a, b, checks, npass in rows:

    def fmt(m):
        r, v = checks[METRICS.index(m)]
        if a[m] is None or b[m] is None:
            return "n/a"
        verdict = "" if v is None else f" {v}"
        ratio = "" if r is None else f"({r:.2f}{verdict})"
        return f"{a[m]:.1f}/{b[m]:.1f} {ratio}"

    thr = fmt("output_throughput")
    print(
        f"| {c} | {na}/{nb} | {num(a['output_throughput'])} | "
        f"{num(b['output_throughput'])} | {thr} | {fmt('p50_ttft_ms')} | "
        f"{fmt('p95_ttft_ms')} | {fmt('p50_tpot_ms')} | "
        f"{fmt('p95_tpot_ms')} | {npass}/5 |"
    )

print()
for warning in warnings:
    print(f"WARNING: {warning}", file=sys.stderr)
print(f"TOTAL: {total_pass} / {total_checks} checks PASS")
