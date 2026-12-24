"""End-to-end transcript recovery and failure checks for a small three-ReLU net."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from deep_relu_identify import Observations
from evaluate_recursive_relu import compare_factors, exact_matrix
from linear_lattice import Program
from recursive_relu_identify import identify, local_map, observe, push_open
from recursive_relu_lattice import ExactProgram, run
from recursive_relu_scan import Recurring, contrast_targets
from recursive_relu_teacher import api, forward


class RecursiveTests(unittest.TestCase):
    def setUp(self):
        self.n = 6
        rng = np.random.default_rng(5)
        self.weights = rng.integers(-16, 17, (4, self.n, self.n)).astype(float) / 16
        self.fresh = rng.standard_normal((128, self.n))

    def test_complete_replay(self):
        for mode in ("exact", "float64"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as work, \
                    redirect_stdout(io.StringIO()):
                folder = Path(work)
                capture = Observations(mode, self.n, oracle=api(self.weights, mode))
                observe(capture)
                path = folder / "observations.json.gz"
                capture.save(path)
                replay = Observations.load(path)
                self.assertIsNone(replay.oracle)
                identify(replay, folder)
                info = json.loads((folder / "scan.json").read_text())
                self.assertEqual(info["unseen"], [])
                self.assertEqual(info["queries"], capture.count)
                self.assertEqual(sum(p["new"] for p in info["selected_patches"]), self.n**2)
                actual = run(Program.load(folder / "oscillator.npz"), self.fresh)
                np.testing.assert_allclose(actual, forward(self.weights, self.fresh), atol=1e-8)
                if replay.exact:
                    ring = ExactProgram.load(folder / "exact_ring.json")
                    original = [exact_matrix(m) for m in self.weights]
                    audit = compare_factors(ring.maps(), original, info["coverage"])
                    self.assertEqual(audit["third_coefficients"], self.n**2)
                    self.assertFalse(audit["invisible"])
                    maps = ring.maps()
                    maps[2][0, 0] += 1
                    with self.assertRaisesRegex(ArithmeticError, "Different third"):
                        compare_factors(maps, original, info["coverage"])
                else:
                    self.assertFalse((folder / "exact_ring.json").exists())
                replay = Observations.load(path)
                replay.rows[0][0][0] += 1
                with self.assertRaisesRegex(ValueError, "Unmatched query"):
                    identify(replay, folder)

    def test_joint_deletion_requires_a_chain_of_proofs(self):
        eye = exact_matrix(np.eye(3))
        b = exact_matrix([[1, 0, 0], [0, 1, 0], [1, 1, 1]])
        c = exact_matrix([[.5, .25, -1], [0, 1, 0], [0, 0, 1]])
        pruned = c.copy()
        pruned[0, :2] = 0
        counts = np.ones((3, 3), dtype=int)
        counts[0, :2] = 0
        found = (eye, b, pruned, eye)
        result = compare_factors(found, (eye, b, c, eye), counts)
        self.assertEqual(len(result["invisible"]), 2)
        c[0, 0] = 2
        with self.assertRaises(ValueError):
            compare_factors(found, (eye, b, c, eye), counts)

    def test_contrast_targets_stay_inside(self):
        b = np.array([[1., -.1], [.2, 1.]])
        targets = contrast_targets(b, .35)
        self.assertTrue(np.all(targets > 0))
        self.assertTrue(np.all(np.argmax(targets @ b.T, axis=1) == np.arange(2)))

    def test_boundary_stencil_rejected(self):
        for mode in ("exact", "float64"):
            eye = np.stack([np.eye(3)] * 4)
            q = Observations(mode, 3, api(eye, mode))
            x = np.zeros(3)
            with self.assertRaisesRegex(ArithmeticError, "linear neighborhood"):
                local_map(q, x, q(x))

    def test_impossible_opening(self):
        with self.assertRaises(ArithmeticError):
            push_open(np.ones((1, 2)), -np.eye(2), [0])

    def test_single_signature_does_not_identify_a_layer(self):
        group = Recurring(True)
        event = (None, np.array([3, -1]))
        group.add((1, 2), np.array([0., 1.]), 0, event)
        group.add((1, 2), np.array([0., -1.]), 1, event)
        self.assertFalse(group.hits())
        group.add((1, 2), np.array([1., 0.]), 2, event)
        self.assertEqual(len(group.hits()), 1)


if __name__ == "__main__":
    unittest.main()
