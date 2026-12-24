"""Small, self-contained recovery and execution checks for Experiment 16."""
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from exact_relu_ring import ExactProgram
from linear_lattice import Program, compile_map
from relu_identify import capture, compile_observations, identify, run, solve_exact


def rational(rows):
    return np.array([[Fraction(v) for v in row] for row in rows], dtype=object)


def black_box(a, b):
    def query(x):
        values = np.array([Fraction(float(v)) for v in x], dtype=object)
        return b @ np.maximum(a @ values, 0)
    return query


class ReluIdentificationTests(unittest.TestCase):
    def setUp(self):
        self.a = rational([[2, 1, -3, 0], [1, -4, 0, 3], [0, 2, 1, -1], [1, 0, 2, 1]])
        self.b = rational([[-5, 1, 0, 0], [1, -2, 2, 0], [0, 1, 3, 1], [1, 0, 0, -4]])
        self.a[2, 1] = Fraction(7, 3)
        self.b[1, 2] = Fraction(2, 7)

    def test_exact_capture_and_recovery_only_from_serialized_data(self):
        observed = []
        def query(x):
            observed.append(x.copy())
            return black_box(self.a, self.b)(x)

        transcript = json.loads(json.dumps(capture(query, 4, "exact")))
        raw = transcript["rows"]
        np.testing.assert_array_equal(observed, [row[0] for row in raw])
        self.assertTrue(all(isinstance(y, str) for _, row in raw for y in row))
        self.assertEqual(len(observed), len(raw))
        a, b, info = identify(transcript)
        self.assertEqual(info["queries"], len(observed))
        self.assertEqual(info["counts"][-1][-1], 4)
        np.testing.assert_array_equal(b @ a, self.b @ self.a)
        # Compare *oriented* rays. Some dominant output coefficients are negative.
        recovered = {}
        for j in range(4):
            recovered[tuple(b[:, j])] = tuple(a[j])
        for j in range(4):
            scale = max(abs(self.b[:, j]))
            self.assertEqual(recovered[tuple(self.b[:, j] / scale)], tuple(self.a[j] * scale))

    def test_positive_rescaling_and_permutation_preserve_observations(self):
        order = [2, 0, 3, 1]
        scales = np.array([Fraction(7, 5), Fraction(2), Fraction(3, 8), Fraction(9)])
        other = black_box(self.a[order] * scales[:, None], self.b[:, order] / scales)
        original = capture(black_box(self.a, self.b), 4, "exact")
        self.assertEqual(capture(other, 4, "exact"), original)
        # A simultaneous sign reversal keeps BA fixed but changes the ReLU map.
        flipped = capture(black_box(-self.a, -self.b), 4, "exact")
        self.assertNotEqual(flipped["rows"], original["rows"])
        left, right, _ = identify(flipped)
        q = black_box(-self.a, -self.b)
        for x in np.eye(4):
            np.testing.assert_array_equal(black_box(left, right)(x), q(x))

    def test_export_disconnected_and_gate_ablation(self):
        query = black_box(self.a, self.b)
        cases = np.array([[2, -3, 1, 0], [-2, 3, -1, 0], [0, 0, 0, 0], [1, 1, 1, 1]])
        expected = np.stack([query(x) for x in cases])
        no_gate = cases @ (self.b @ self.a).T
        recorded = json.dumps(capture(query, 4, "exact"))
        self.a.fill(0)
        self.b.fill(0)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            source = folder / "observations.json"
            source.write_text(recorded, encoding="utf-8")
            compile_observations(source, folder)
            exact = ExactProgram.load(folder / "exact_ring.json")
            prog = Program.load(folder / "oscillator.npz")
        np.testing.assert_array_equal([exact.run(x) for x in cases], expected)
        np.testing.assert_allclose(run(prog, cases), expected.astype(float), atol=1e-12)
        ungated = run(prog, cases, rectify=False)
        np.testing.assert_allclose(ungated, no_gate.astype(float), atol=1e-12)
        self.assertGreater(np.linalg.norm(ungated - run(prog, cases)), 1.)

    def test_float_observations(self):
        for mode, tol in (("float64", 1e-10), ("float32", 1e-3)):
            with self.subTest(mode=mode):
                m, n = self.a.astype(mode), self.b.astype(mode)
                def query(x):
                    return n @ np.maximum(m @ x.astype(mode), 0)
                left, right, _ = identify(capture(query, 4, mode))
                x = np.random.default_rng(16).normal(size=(37, 4))
                p = Program.chain((compile_map(left), compile_map(right)))
                y = np.stack([query(row) for row in x])
                self.assertLess(np.linalg.norm(run(p, x) - y) / np.linalg.norm(y), tol)

    def test_reject_incomplete_reordered_or_extra_rows(self):
        data = capture(black_box(self.a, self.b), 4, "exact")
        rows = data["rows"]
        for broken in (rows[:-1], [rows[1], rows[0], *rows[2:]], rows + rows[:1]):
            with self.assertRaises(ValueError):
                identify(dict(data, rows=broken))

    def test_unidentifiable_and_invalid_protocols(self):
        with self.assertRaises(ValueError):
            capture(lambda x: x, 4, "exact", retries=1)
        with self.assertRaises(ValueError):
            capture(black_box(self.a, self.b), 4, "exact", max_depth=0, retries=1)
        with self.assertRaises(ValueError):
            capture(lambda x: x[:-1], 4, "float64")
        with self.assertRaises(ValueError):
            capture(lambda x: [np.nan] * 4, 4, "float32")
        with self.assertRaises(ValueError):
            run(compile_map(np.eye(3)), np.zeros(3))

    def test_exact_solver_pivoting_and_singularity(self):
        b = rational([[0, -2, 1], [0, 1, 4], [1, 0, 2]])
        a = rational([[1, 0, 1], [-1, 3, 4], [0, 2, -1]])
        a[1, 0] = Fraction(-2, 19)
        np.testing.assert_array_equal(solve_exact(b, b @ a), a)
        b[1] = b[2] * 2
        with self.assertRaises(ValueError):
            solve_exact(b, b @ a)


if __name__ == "__main__":
    unittest.main()
