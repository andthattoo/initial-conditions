"""Synthetic audit checks for experiment 20. No measured artifacts are needed."""
from fractions import Fraction as F
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from deep_relu_identify import Observations
from evaluate_fourth import bracket_zero, compare_factors, evaluate
from evaluate_recursive_relu import exact_matrix
from fourth_teacher import api
from recursive_relu_lattice import ExactProgram, compile_turns


def fixture(holes=False, dead=False):
    # At most one B gate opens on h >= 0. Both C and D keep this property,
    # so selected negative cross terms can be removed without changing output.
    a = e = np.eye(4)
    b = 3 * a - 2
    c = 2 * a - 1
    d = c.copy()
    if dead:
        d[1, 1] = d[3, 3] = -2
    original = [exact_matrix(m) for m in (a, b, c, d, e)]
    a, b, c, d, e = [m.copy() for m in original]
    if holes:
        c[0, 1] = c[0, 2] = F(0)
        d[0, 1] = d[2, 3] = F(0)
    if dead:
        d[[1, 3]] = F(0)
        e[:, [1, 3]] = F(0)
    i, j, k, t = [2, 0, 3, 1], [1, 3, 0, 2], [3, 2, 0, 1], [1, 0, 3, 2]
    scales = np.arange(2, 18, dtype=object).reshape(4, 4) * F(1, 7)
    alpha, beta, gamma, delta = scales
    recovered = [a[i] * alpha[:, None], b[j][:, i] * beta[:, None] / alpha,
                 c[k][:, j] * gamma[:, None] / beta, d[t][:, k] / delta[:, None] / gamma,
                 e[:, t] * delta]
    return original, recovered


class FourthAuditTests(unittest.TestCase):
    def test_scales_and_permutations(self):
        original, recovered = fixture()
        audit = compare_factors(recovered, original)
        self.assertEqual(audit["third_order"], [3, 2, 0, 1])
        self.assertEqual(audit["fourth_order"], [1, 0, 3, 2])
        self.assertEqual(audit["third_coefficients"], 16)
        self.assertEqual(audit["fourth_coefficients"], 16)
        self.assertEqual(audit["invisible"], [])
        self.assertEqual(audit["dead"], [])

    def test_both_layers_omitted_and_multiple_dead(self):
        original, recovered = fixture(holes=True, dead=True)
        audit = compare_factors(recovered, original)
        self.assertEqual(audit["third_coefficients"], 14)
        self.assertEqual(audit["fourth_coefficients"], 6)
        self.assertEqual(audit["fourth_matched"], 2)
        self.assertEqual(audit["replaced_coefficients"], 4)
        self.assertEqual([x["teacher_row"] for x in audit["dead"]], [1, 3])
        self.assertEqual([x["layer"] for x in audit["invisible"]], [3, 4, 4])
        self.assertEqual(audit["invisible"][0]["teacher_columns"], [1, 2])
        json.dumps(audit, allow_nan=False)

    def test_corrupt_factors_and_false_dead_claims(self):
        original, recovered = fixture()
        recovered[2][1, 1] += F(1, 2**90)
        with self.assertRaises((ValueError, ArithmeticError)):
            compare_factors(recovered, original)
        original, recovered = fixture()
        recovered[3][1, 2] = F(0)  # D[0, 0] is the only positive input.
        with self.assertRaises((ValueError, ArithmeticError)):
            compare_factors(recovered, original)
        original, recovered = fixture()
        recovered[4][:, 0] = F(0)
        with self.assertRaises(ArithmeticError):
            compare_factors(recovered, original)
        recovered[3][0] = F(0)
        with self.assertRaises((ValueError, ArithmeticError)):
            compare_factors(recovered, original)

    def test_zero_on_a_bent_chord(self):
        def score(x):
            return 7 * max(x[0], 0) - 3 * x[1]
        left, right = np.array([[-10, 1], [1, 1]], dtype=object)
        np.testing.assert_array_equal(bracket_zero(left, right, score), [3, 7])

    @patch("evaluate_fourth.SAMPLES", 128)
    def test_exported_programs_and_corrupt_transcript(self):
        original, recovered = fixture(holes=True, dead=True)
        weights = np.asarray(original, dtype=float)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez(folder / "teacher.npz", weights=weights, task=weights)
            ExactProgram.from_maps(*recovered).save(folder / "exact_ring.json")
            compile_turns(*recovered).save(folder / "oscillator.npz")
            obs = Observations("exact", 4, api(weights, "exact"))
            for x in 8 * np.eye(4) + 1:
                obs(x)
            obs.save(folder / "observations.json.gz")
            (folder / "scan.json").write_text(json.dumps(dict(queries=4)), encoding="utf-8")
            scores = evaluate(folder)
            audit = scores["certificate"]
            self.assertEqual(audit["mismatches"], 0)
            self.assertEqual(audit["checked_queries"], 4)
            self.assertEqual(audit["third_boundaries"], 4)
            self.assertEqual(audit["fourth_boundaries"], 2)
            self.assertEqual(audit["tests"], (64 + 8 + 4 + 2 + 1) * 4)
            self.assertLess(scores["relative_fp64"], 1e-12)
            self.assertLess(scores["relative_fp32"], 1e-5)
            json.dumps(scores, allow_nan=False)
            obs.rows[0][1][0] += 1
            obs.save(folder / "observations.json.gz")
            with self.assertRaisesRegex(ArithmeticError, "corrupt observation"):
                evaluate(folder)


if __name__ == "__main__":
    unittest.main()
