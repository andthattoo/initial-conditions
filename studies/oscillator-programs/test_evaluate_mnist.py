"""Synthetic wide-input and narrow-readout checks. No MNIST data required."""
from fractions import Fraction as F
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from evaluate_fourth import compare_factors
from evaluate_mnist import compare_scores, evaluate, teacher_integers
from evaluate_recursive_relu import exact_matrix
from mnist_lattice import ExactProgram, compile_turns
from recursive_relu_teacher import forward


def fixture():
    eye = np.eye(4)
    weights = [np.hstack((eye, -eye)), 3*eye-2, 2*eye-1, 2*eye-1,
               np.array([[2, -1, 1, -1], [-1, 2, -1, 2], [-1, -1, 2, 1]], dtype=float)]
    a, b, c, d, e = [exact_matrix(w) for w in weights]
    i, j, k, t = [2, 0, 3, 1], [1, 3, 0, 2], [3, 2, 0, 1], [1, 0, 3, 2]
    alpha, beta, gamma, delta = np.arange(2, 18, dtype=object).reshape(4, 4) * F(1, 7)
    # The B rows have disjoint positive regions on nonnegative inputs.
    c[0, 1] = d[2, 3] = F(0)
    recovered = [a[i] * alpha[:, None], b[j][:, i] * beta[:, None] / alpha,
                 c[k][:, j] * gamma[:, None] / beta, d[t][:, k] / delta[:, None] / gamma,
                 e[:, t] * delta]
    images = np.zeros((6, 8), dtype=np.uint8)
    images[:4, :4] = eye * 255
    images[5, :4] = [9, 1, 1, 1]
    labels = np.array([0, 1, 2, 1, 2, 0], dtype=np.uint8)
    return weights, recovered, images, labels


class MnistAuditTests(unittest.TestCase):
    def test_integer_teacher_matches_fraction_oracle(self):
        rng = np.random.default_rng(21031)
        weights = [rng.normal(size=s) for s in ((4, 8), (4, 4), (4, 4), (4, 4), (3, 4))]
        x = rng.integers(-500, 500, size=(8, 8))
        raw, denominator = teacher_integers(weights, x)
        actual = raw * F(1, denominator)
        ref = forward([exact_matrix(w) for w in weights], x.astype(object))
        np.testing.assert_array_equal(actual, ref)

    def test_single_bit_under_display_precision(self):
        den = 2**400
        raw = np.array([[den, -den]], dtype=object)
        self.assertEqual(compare_scores((raw, den), (raw*3, den*3)), 0)
        changed = raw.copy()
        changed[0, 0] += 1
        self.assertEqual(compare_scores((raw, den), (changed, den)), 1)

    def test_mismatched_rectangular_endpoint(self):
        weights, recovered, _, _ = fixture()
        recovered[-1] = recovered[-1][:-1]
        with self.assertRaises(ValueError):
            compare_factors(recovered, [exact_matrix(w) for w in weights])

    def test_rectangular_export_and_exact_scores(self):
        weights, recovered, images, labels = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez(folder / "teacher.npz", **dict(zip("ABCDE", weights)))
            ExactProgram.from_maps(*recovered).save(folder / "exact_ring.json")
            compile_turns(*recovered).save(folder / "oscillator.npz")
            (folder / "scan.json").write_text(json.dumps(dict(queries=9)), encoding="utf-8")
            report, predictions = evaluate(folder, images, labels)
            audit = report["certificate"]
            self.assertEqual(audit["replaced_coefficients"], 2)
            self.assertEqual(audit["tests"], 18)
            self.assertEqual(audit["mismatches"], 0)
            self.assertEqual(audit["off_distribution_mismatches"], 0)
            self.assertEqual(report["teacher_correct"], 5)
            self.assertEqual(report["lattice_correct"], 5)
            self.assertEqual(report["agreement"], 1.)
            self.assertLess(report["relative_fp64"], 1e-12)
            self.assertLess(report["relative_fp32"], 1e-5)
            np.testing.assert_array_equal(predictions["teacher"], [0, 1, 2, 1, 0, 0])
            np.testing.assert_array_equal(predictions["lattice"], predictions["teacher"])
            for name in ("teacher_logits", "lattice_logits"):
                np.testing.assert_array_equal(predictions[name], forward(weights, images / 256.))
            json.dumps(report, allow_nan=False)
            raw, den = teacher_integers(weights, images)
            raw[0, 1] += 1
            with patch.object(ExactProgram, "test_batch", return_value=(raw, den)):
                with self.assertRaisesRegex(ArithmeticError, "exact scalar scores"):
                    evaluate(folder, images, labels)


if __name__ == "__main__":
    unittest.main()
