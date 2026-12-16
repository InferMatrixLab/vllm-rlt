"""Check the matched serving report without starting an engine."""

import hashlib
import json
from pathlib import Path
from runpy import run_path

import pytest


@pytest.fixture
def report(tmp_path, capsys):
    harness = run_path(str(Path(__file__).parents[1] / "benchmarks/sensenova-serving.py"))
    harness["WORKLOADS"].clear()
    harness["WORKLOADS"]["case"] = (0, 512, 1, 2)
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({"0": [[1], [2, 3]]}))

    def write(arm, number, **updates):
        row = {
            "workload_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
            "completed": 2,
            "failed": 0,
            "input_lens": [1, 2],
            "output_lens": [1, 512],
            **dict.fromkeys(harness["METRICS"], 10),
            **updates,
        }
        (tmp_path / f"case-{arm}-{number}.json").write_text(json.dumps(row))

    def render(candidate="rlt-full"):
        harness["summarize"](frozen, tmp_path, candidate)
        return capsys.readouterr().out.splitlines()[-1]

    for arm in ("native", "rlt-full"):
        for i in range(1, 4):
            write(arm, i)
    return write, render


def test_summary_includes_all_paired_repetitions(report):
    write, render = report
    write("rlt-full", 3, p50_ttft_ms=20)
    assert "Pass" in render()
    write("native", 4)
    assert "Pending" in render()
    write("rlt-full", 4, p50_ttft_ms=20)
    assert "| 4 |" in (result := render())
    assert "66.7%" in result and "Fail" in result
    write("native", 6)
    write("rlt-full", 6)
    assert "Invalid run" in render()


@pytest.mark.parametrize(
    "invalid",
    [
        {"failed": 1},
        {"workload_sha256": "different"},
        {"input_lens": [2, 1]},
        {"output_lens": [0, 512]},
        {"output_lens": [1, 513]},
        {"p95_tpot_ms": float("nan")},
    ],
)
def test_summary_rejects_invalid_sharegpt_samples(report, invalid):
    write, render = report
    write("rlt-full", 2, **invalid)
    assert "Invalid run" in render()


def test_summary_keeps_cdb_separate_from_full_forward(report):
    write, render = report
    assert "Pending" in render("rlt-cdb")
    for i in range(1, 4):
        write("rlt-cdb", i, output_throughput=9)
    assert "90.0%" in (result := render("rlt-cdb"))
    assert "Fail" in result
    assert "Pass" in render()
