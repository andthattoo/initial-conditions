"""Exercise adaptive probes, early-stopping reconstruction and isolated replay."""
from contextlib import redirect_stdout
from fractions import Fraction
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptive_ablation import compare, early_program
from adaptive_discover import Rays, concentrated, discover
from adaptive_identify import identify, maximize, observe
from deep_relu_identify import Observations
from evaluate_adaptive import compare_factors, exact_matrix
from recursive_relu_lattice import ExactProgram
from recursive_relu_teacher import api


class AdaptiveTests(unittest.TestCase):
    def test_exact_transcript_round_trip(self):
        n = 6
        rng = np.random.default_rng(5)
        w = rng.integers(-16, 17, (4, n, n)).astype(float) / 16
        q = Observations("exact", n, api(w, "exact"))
        with tempfile.TemporaryDirectory() as work, redirect_stdout(io.StringIO()):
            folder = Path(work)
            observe(q)
            path = folder / "observations.json.gz"
            q.save(path)
            replay = Observations.load(path)
            self.assertIsNone(replay.oracle)
            identify(replay, folder)
            saved = json.loads((folder / "scan.json").read_text())
            self.assertEqual(saved["queries"], q.count)
            self.assertEqual(saved["output_directions"], n)
            self.assertEqual(saved["unseen"], [])
            ring = ExactProgram.load(folder / "exact_ring.json")
            audit = compare_factors(ring.maps(), [exact_matrix(v) for v in w], saved["coverage"])
            self.assertEqual(audit["third_coefficients"], n*n)
            replay = Observations.load(path)
            replay.rows[1][0][0] += 1
            with self.assertRaisesRegex(ValueError, "Unmatched query"):
                identify(replay, folder)

    def test_requires_exact_observations(self):
        with self.assertRaisesRegex(ValueError, "exact"):
            discover(Observations("float64", 32))

    def test_residual_finds_only_new_directions(self):
        rays = Rays(np.eye(3))
        x = np.ones(3)
        f = np.array([3, -2, 1], dtype=object)
        self.assertFalse(rays.add((x, -x, None, None, f)))
        self.assertTrue(rays.add((x, x, None, None, f)))
        self.assertFalse(rays.add((x, x, None, None, 2*f)))
        self.assertLess(rays.residual(f), 1e-12)
        other = np.array([2, 3, 0], dtype=object)
        self.assertAlmostEqual(rays.residual(other), 1.)
        self.assertTrue(rays.add((x, x, None, None, other)))
        self.assertLess(rays.residual(f + other), 1e-12)

    def test_concentrated_probes_select_every_axis(self):
        h = np.stack(list(concentrated(np.eye(4), np.random.default_rng(23), 1)))
        self.assertGreater(h.min(), 0.)
        np.testing.assert_array_equal(np.sort(np.argmax(h, axis=1)), np.arange(4))

    def test_frontier_slice_and_relu_bounds(self):
        b = np.array([[1., 0., 0.], [0., 1., -1.], [0., -1., 1.]])
        h = maximize(b, np.array([0., 1., -2.]), 0, .1)
        self.assertAlmostEqual(h.sum(), 1.)
        self.assertAlmostEqual(h[0], .1)
        self.assertGreater(h[1], .899)
        self.assertIsNone(maximize(b, np.zeros(3), 0, 1.5))

    def test_early_ring_preserves_scales_and_correct_indices(self):
        eye = np.eye(3, dtype=int)
        c = np.array([[1, 7, 0], [0, 1, 0], [0, 0, 1]])
        p = ExactProgram.from_maps(eye, eye, c, eye)
        scan = dict(rounds=[{}, {}, dict(covered=3, patches=3)],
                    selected_patches=[dict(m2=m, m3=m) for m in eye.tolist()])
        early = early_program(p, scan)
        np.testing.assert_array_equal(early.maps()[2], eye)
        result = compare(early, p, [[1, 0, 0], [0, Fraction(1, 7), 0]])
        self.assertEqual(result["differing_vectors"], 1)
        self.assertEqual(result["max_abs"], 1.)


if __name__ == "__main__":
    unittest.main()
