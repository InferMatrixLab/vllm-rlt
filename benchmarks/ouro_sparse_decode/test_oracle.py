import math
import tempfile
import unittest
from pathlib import Path

from oracle import capture, correct, dense
from replay import replay, run, workload


class OracleTests(unittest.TestCase):
    def test_rfc_example(self):
        kv = {i: ((math.log(p),), (v,)) for i, p, v in [(2, 0.1, 10), (7, 0.3, 20), (11, 0.6, 30)]}
        ref = capture((1,), kv, 11, 2)
        self.assertEqual(ref.keys, (11, 7))
        for got, want in zip((ref.mass, *ref.output, *ref.contribution), (0.9, 25, 24)):
            self.assertAlmostEqual(got, want)
        now = {7: ((math.log(3),), (20,)), 11: ((0,), (40,))}
        self.assertAlmostEqual(correct((1,), now, ref)[0], 23.5)

    def test_mask_and_tie(self):
        kv = {19: ((100,), (999,)), 1: None, 11: ((0,), (4,)), 3: ((0,), (6,))}
        ref = capture((1,), kv, 11, 1)
        self.assertEqual(
            (ref.keys, ref.mass, ref.output, ref.contribution), ((3,), 0.5, (5.0,), (3.0,))
        )
        for invalid in ([1], [19], [0], []):
            with self.assertRaises(ValueError):
                capture((1,), kv, 11, 1, invalid)

    def test_full_retention(self):
        kv = {p: ((p * 0.3, -p), (p, p * p)) for p in (2, 7, 11)}
        ref = capture((0.4, 0.6), kv, 11, 100)
        now = {p: (v, k) for p, (k, v) in kv.items()}
        for got, want in zip(correct((0.1, 0.02), now, ref), dense((0.1, 0.02), now, 11)):
            self.assertAlmostEqual(got, want, places=12)

    def test_loaded_selection_controls_consumption(self):
        rows = workload(12, 2)
        for row in rows:
            row["forced"] = [31]
        trace, online = run(rows, "online")
        table = {k[:-2]: v for k, v in trace.items() if k.endswith("/3")}
        self.assertGreater(len(set(map(tuple, table.values()))), 1)
        identity = "0/11/0/1"
        table[identity] = [p for p in range(12) if p not in table[identity]][:2]
        used, other = run(rows, "precomputed", table)
        for key in trace:
            target = key[:-2] == identity
            self.assertEqual(used[key], table[identity] if target else trace[key])
            self.assertEqual(other[key] != online[key], target)

    def test_fixed_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = replay(workload(8, 2), Path(tmp))
        self.assertEqual(result["consumes"], 512)
        self.assertEqual(result["max_sparse_delta"], 0)

    def test_workload_shapes(self):
        for n in (512, 2048, 8192):
            for c in (1, 4):
                rows = workload(n, c)
                self.assertEqual(len(rows), c)
                self.assertTrue(all(len(r["prompt"]) == n and len(r["forced"]) == 64 for r in rows))
