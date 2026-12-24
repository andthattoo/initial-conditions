"""Synthetic audit fixtures for experiment 19. No saved teacher is needed."""
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from deep_relu_identify import Observations
from evaluate_adaptive import compare_factors, evaluate
from evaluate_recursive_relu import exact_matrix
from recursive_relu_lattice import ExactProgram, compile_turns
from recursive_relu_teacher import api


def fixture(dead):
    # For nonnegative h, b_i h > 0 forces all other second gates off.
    # Negative cross terms can thus change without affecting the output.
    a = d = np.eye(3)
    b = 3 * a - 2
    c = 2 * a - 1
    if dead:
        c[1] = -1
    original = [exact_matrix(m) for m in (a, b, c, d)]
    a, b, c, d = original
    first, second, last = [2, 0, 1], [1, 2, 0], [2, 1, 0]
    alpha, beta, delta = np.array([[3, 5, 2], [4, 3, 2], [2, 7, 5]], dtype=object)
    replacement = c.copy()
    replacement[~np.eye(3, dtype=bool)] = Fraction(-4)
    replacement[0, 1] = Fraction(0)
    out = d[:, last] * delta
    if dead:
        out[:, 1] = Fraction(0)
        replacement[1] = Fraction(0)
    recovered = [a[first] * alpha[:, None], b[second][:, first] * beta[:, None] / alpha,
                 replacement[last][:, second] / delta[:, None] / beta, out]
    anchors = 8 * np.eye(3) + 1
    z = anchors @ b.astype(float).T
    q = np.maximum(z, 0) @ c.astype(float).T
    m2 = (z[:, second] > 0).astype(int)
    m3 = (q[:, last] > 0).astype(int)
    if dead:
        m3 = m3[:, [0, 2]]  # Scan omits the dead row, ring retains a zero slot.
    patches = [dict(x=x.tolist(), m2=u.tolist(), m3=v.tolist())
               for x, u, v in zip(anchors, m2, m3)]
    info = dict(queries=3, coverage=(m3.T @ m2).tolist(), selected_patches=patches)
    return original, recovered, info


class AdaptiveAuditTests(unittest.TestCase):
    def test_scaled_permuted_replacements(self):
        for dead in (False, True):
            with self.subTest(dead=dead):
                original, recovered, info = fixture(dead)
                result = compare_factors(recovered, original, info["coverage"])
                self.assertEqual(result["third_order"], [2, 1, 0])
                self.assertEqual(result["third_matched"], 3 - dead)
                self.assertEqual(result["third_coefficients"], 3 - dead)
                self.assertEqual(result["replaced_coefficients"], 2 * (3 - dead))
                self.assertEqual(len(result["dead"]), int(dead))
                row = result["invisible"][-1]
                self.assertEqual(row["teacher_columns"], [1, 2])
                self.assertEqual(row["replacements"], [0, -4])
                json.dumps(result, allow_nan=False)

    def test_observed_entry_must_match_exactly(self):
        original, recovered, info = fixture(False)
        recovered[2][0, 1] += Fraction(1, 2**120)
        with self.assertRaises(ArithmeticError):
            compare_factors(recovered, original, info["coverage"])

    def test_invalid_fills_or_false_dead_claim_fail(self):
        original, recovered, info = fixture(False)
        recovered[2][0, 0] = Fraction(1)
        with self.assertRaises((ValueError, ArithmeticError)):
            compare_factors(recovered, original, info["coverage"])
        _, recovered, info = fixture(True)
        with self.assertRaises((ValueError, ArithmeticError)):
            compare_factors(recovered, original, info["coverage"])

    def test_absent_ray_requires_zero_row_and_coverage(self):
        original, recovered, info = fixture(True)
        full = np.insert(info["coverage"], 1, 0, axis=0)
        compare_factors(recovered, original, full)
        full[1, 1] = 1
        with self.assertRaises(ArithmeticError):
            compare_factors(recovered, original, full)
        recovered[2][1, 1] = Fraction(-1)
        with self.assertRaises(ArithmeticError):
            compare_factors(recovered, original, info["coverage"])

    @patch("evaluate_adaptive.WIDTH", 3)
    @patch("evaluate_recursive_relu.WIDTH", 3)
    @patch("evaluate_adaptive.SAMPLES", 128)
    def test_saved_pipeline_and_corrupt_evidence(self):
        original, recovered, info = fixture(True)
        weights = np.asarray(original, dtype=float)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez(folder / "teacher.npz", weights=weights, task=weights)
            ExactProgram.from_maps(*recovered).save(folder / "exact_ring.json")
            compile_turns(*recovered).save(folder / "oscillator.npz")
            obs = Observations("exact", 3, api(weights, "exact"))
            for p in info["selected_patches"]:
                obs(np.asarray(p["x"]))
            obs.save(folder / "observations.json.gz")
            scan = folder / "scan.json"
            scan.write_text(json.dumps(info), encoding="utf-8")
            scores = evaluate(folder)
            audit = scores["certificate"]
            self.assertEqual(audit["mismatches"], 0)
            self.assertEqual(audit["third_boundaries"], 2)
            self.assertEqual(audit["tests"], (64 + 6 + 2 + 1) * 3)
            self.assertLess(scores["relative_fp64"], 1e-12)
            self.assertLess(scores["relative_fp32"], 1e-5)
            json.dumps(scores, allow_nan=False)
            patch0 = info["selected_patches"][0]
            patch0["m3"][0] ^= 1
            scan.write_text(json.dumps(info), encoding="utf-8")
            with self.assertRaisesRegex(ArithmeticError, "gate mismatch"):
                evaluate(folder)
            patch0["m3"][0] ^= 1
            scan.write_text(json.dumps(info), encoding="utf-8")
            obs.rows[0][1][0] += 1
            obs.save(folder / "observations.json.gz")
            with self.assertRaisesRegex(ArithmeticError, "corrupt observation"):
                evaluate(folder)


if __name__ == "__main__":
    unittest.main()
