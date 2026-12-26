"""Tests for the RFC #236 70-point gate scorer validation."""

import json
import pathlib
import subprocess
import sys

import pytest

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
METRICS = {
    "output_throughput": 100.0,
    "p50_ttft_ms": 20.0,
    "p95_ttft_ms": 25.0,
    "p50_tpot_ms": 10.0,
    "p95_tpot_ms": 12.0,
}


def _write_result(root, case, arm, rep, **overrides):
    data = {
        "failed": 0,
        "completed": 8,
        "num_prompts": 8,
        "errors": [""] * 8,
        **METRICS,
    }
    data.update(overrides)
    (root / f"{case}-{arm}-{rep}.json").write_text(json.dumps(data))


def _run_score(root):
    script = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "score70_rfc.py"
    return subprocess.run(
        [sys.executable, str(script), str(root)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_score70_accepts_complete_valid_results(tmp_path):
    for case in CASES:
        for arm in ("main", "plugin"):
            for rep in (1, 2, 3):
                _write_result(tmp_path, case, arm, rep)
    out = _run_score(tmp_path)
    assert out.returncode == 0
    assert "TOTAL: 70 / 70 checks PASS" in out.stdout
    assert "WARNING:" not in out.stderr


def test_score70_rejects_case_with_failed_reps(tmp_path):
    for case in CASES:
        for arm in ("main", "plugin"):
            for rep in (1, 2, 3):
                _write_result(tmp_path, case, arm, rep)
    # Two of three W2 main reps failed -> only one valid rep, case must fail.
    _write_result(tmp_path, "W2", "main", 1, failed=1)
    _write_result(tmp_path, "W2", "main", 2, failed=1)
    out = _run_score(tmp_path)
    assert out.returncode == 0
    assert "TOTAL: 70 / 70 checks PASS" not in out.stdout
    assert "TOTAL: 65 / 70 checks PASS" in out.stdout
    assert "| W2 | 1/3 |" in out.stdout
    assert "| 0/5 |" in out.stdout
    assert "INSUFFICIENT_VALID_REPS W2" in out.stderr


@pytest.mark.parametrize(
    ("overrides", "reason_fragment"),
    [
        ({"completed": 7}, "completed=7 != num_prompts=8"),
        ({"failed": 1}, "failed=1"),
        ({"p95_ttft_ms": 0.0}, "missing/invalid metrics: p95_ttft_ms"),
        ({"errors": ["boom"] + [""] * 7}, "request errors present"),
    ],
)
def test_score70_invalidates_malformed_reps(tmp_path, overrides, reason_fragment):
    for case in CASES:
        for arm in ("main", "plugin"):
            for rep in (1, 2, 3):
                _write_result(tmp_path, case, arm, rep)
    _write_result(tmp_path, "W4", "plugin", 1, **overrides)
    out = _run_score(tmp_path)
    assert "TOTAL: 70 / 70 checks PASS" not in out.stdout
    assert "TOTAL: 65 / 70 checks PASS" in out.stdout
    assert "INSUFFICIENT_VALID_REPS W4" in out.stderr
    assert reason_fragment in out.stderr


def test_score70_any_invalid_rep_in_campaign_fails_case(tmp_path):
    # Six scheduled reps per arm; W2 main has three valid and three failed.
    # The failed scheduled runs must enter the campaign verdict, not be
    # silently discarded while the remaining three pass.
    for case in CASES:
        for arm in ("main", "plugin"):
            for rep in range(1, 7):
                _write_result(tmp_path, case, arm, rep)
    for rep in (4, 5, 6):
        _write_result(tmp_path, "W2", "main", rep, failed=1)
    out = _run_score(tmp_path)
    assert "TOTAL: 70 / 70 checks PASS" not in out.stdout
    assert "TOTAL: 65 / 70 checks PASS" in out.stdout
    assert "| 0/5 |" in out.stdout
    assert "CASE_INVALID W2" in out.stderr
