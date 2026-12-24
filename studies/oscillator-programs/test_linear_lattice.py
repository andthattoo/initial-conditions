"""CPU tests for the finite-time linear lattice compiler and both executors."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from linear_lattice import (Program, best_circulant, compile_map, extract, half_period,
                            conservative, from_observations, local_step, mesh, run,
                            stationary_grid, tick)


class LinearLatticeTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(15231)

    def test_extract_from_one_batch_of_basis_probes(self):
        weights = self.rng.normal(size=(8, 32, 32)) / np.sqrt(32)
        original = weights.copy()
        calls = []

        def teacher(batch):
            calls.append(batch.copy())
            for w in weights:
                batch = batch @ w.T
            return batch

        p = extract(teacher, 32)
        weights.fill(np.nan)  # Teacher is unavailable after extraction.
        operator = np.linalg.multi_dot(list(original[::-1]))
        self.assertEqual((p.scalars, p.period), (1024, 123))
        np.testing.assert_allclose(run(p, np.eye(32)).T, operator, atol=1e-13)
        x = self.rng.normal(size=(13, 32))
        np.testing.assert_allclose(run(p, x), x @ operator.T, atol=1e-12)
        y = run(p, x, dtype=np.float32)
        self.assertEqual(y.dtype, np.float32)
        np.testing.assert_allclose(y, x @ operator.T, atol=1e-5, rtol=1e-5)
        self.assertEqual(len(calls), 1)
        np.testing.assert_array_equal(calls[0], np.eye(32))

    def test_signed_singular_and_zero_operators(self):
        for n in (1, 2, 3, 5, 6, 12):
            diag = np.eye(n)
            diag[0, 0] = -1
            r = self.rng.normal(size=(n, n))
            for a in (np.zeros_like(r), diag, np.outer(r[:, 0], r[0]), r):
                with self.subTest(width=n, rank=np.linalg.matrix_rank(a)):
                    p = compile_map(a)
                    self.assertEqual(p.scalars, n*n)
                    np.testing.assert_allclose(run(p, np.eye(n)).T, a, atol=1e-13)
                    x = self.rng.normal(size=n)
                    np.testing.assert_allclose(stationary_grid(p, x), a @ x, atol=1e-13)

    def test_pair_orientation_and_no_wraparound(self):
        x = np.array([3., 4., 5., 6., 7.])
        angles = np.array([np.pi / 2, 0., -np.pi / 2, 0.])
        y = local_step(x, angles, np.ones(5))
        np.testing.assert_allclose(y, [-4., 3., 6., -5., 7.], atol=1e-14)
        np.testing.assert_array_equal(x, [3., 4., 5., 6., 7.])

    def test_disjoint_edges_and_light_cone(self):
        for n in (5, 8, 32):
            busy = set()
            for t, i in mesh(n):
                self.assertTrue(0 <= t < half_period(n) and 0 <= i < n - 1)
                self.assertTrue(busy.isdisjoint(((t, i), (t, i+1))))
                busy.update(((t, i), (t, i+1)))
            self.assertEqual(len(busy), n * (n - 1))
            p = compile_map(self.rng.normal(size=(n, n)))
            paths = run(p, np.eye(n), trace=True)
            distance = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
            for t in range(n - 1):
                np.testing.assert_array_equal(paths[t][distance > t], 0.)

    def test_norm_preservation_and_signed_gain(self):
        p = compile_map(self.rng.normal(size=(7, 7)))
        path = run(p, self.rng.normal(size=(4, 7)), trace=True)
        mid = half_period(7)
        np.testing.assert_array_equal(path[mid + 1], path[mid] * p.gain[0])
        delta = np.diff(np.linalg.norm(path, axis=-1), axis=0)
        np.testing.assert_allclose(np.delete(delta, mid, axis=0), 0., atol=1e-13)

    def test_composition_round_trip_grid_and_tape_reset(self):
        a, b = self.rng.normal(size=(2, 6, 6))
        p = Program.chain([compile_map(a), compile_map(b)])
        with tempfile.TemporaryDirectory() as folder:
            filename = Path(folder) / "packed.npz"
            p.save(filename)
            loaded = Program.load(filename)
        self.assertEqual(loaded.scalars, 72)
        x = self.rng.normal(size=(5, 6))
        expected = x @ (b @ a).T
        tape = loaded.tape()
        y = x.copy()
        for _ in range(loaded.period):
            y, tape = tick(y, tape)
        for actual, initial in zip(tape, loaded.tape()):
            np.testing.assert_array_equal(actual, initial)
        for out in (y, run(loaded, x), stationary_grid(loaded, x)):
            np.testing.assert_allclose(out, expected, atol=1e-12)

    def test_circulant_is_orthogonal_projection(self):
        a = self.rng.normal(size=(7, 7))
        c = best_circulant(a)
        shift = np.roll(np.eye(7), 1, axis=0)
        np.testing.assert_allclose(c @ shift, shift @ c, atol=1e-14)
        for k in range(7):
            self.assertAlmostEqual(np.vdot(a - c, np.roll(np.eye(7), k, axis=0)), 0.)
        np.testing.assert_allclose(best_circulant(c), c, atol=1e-14)

    def test_conservative_pure_rotations(self):
        for a in (np.zeros((4, 4)), self.rng.normal(size=(5, 5)), np.diag([2., 0., -3.])):
            x = self.rng.normal(size=(16, len(a)))
            x[0] = 0.
            result, aux, scale, drift = conservative(compile_map(a), x)
            np.testing.assert_allclose(result, x @ a.T, atol=1e-13)
            np.testing.assert_allclose(((result / scale)**2 + aux**2).sum(-1),
                                       (x**2).sum(-1), atol=1e-13)
            self.assertLess(drift, 1e-13)

    def test_observations_recover_only_excited_directions(self):
        a = self.rng.normal(size=(5, 5))
        x = self.rng.normal(size=(20, 5))
        p, rank, _ = from_observations(x, x @ a.T)
        self.assertEqual(rank, 5)
        np.testing.assert_allclose(run(p, np.eye(5)), a.T, atol=1e-13)
        x[:, -1] = 0.
        p, rank, _ = from_observations(x, x @ a.T)
        self.assertEqual(rank, 4)
        np.testing.assert_allclose(run(p, x), x @ a.T, atol=1e-13)
        np.testing.assert_allclose(run(p, np.eye(5)[-1]), np.zeros(5), atol=1e-13)
        self.assertGreater(np.linalg.norm(a[:, -1]), .1)

    def test_bad_programs_fail_early(self):
        for bad in (np.zeros((2, 3)), np.empty((0, 0)), np.eye(3) * 1j, [[np.nan]]):
            with self.assertRaises(ValueError):
                compile_map(bad)
        with self.assertRaises(ValueError):
            extract(lambda x: x[:, :1], 2)
        with self.assertRaises(ValueError):
            Program.chain([compile_map(np.eye(2)), compile_map(np.eye(3))])


if __name__ == "__main__":
    unittest.main()
