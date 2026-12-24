"""Synthetic tests for the active identification steps. No MNIST files required."""
from fractions import Fraction as F
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evaluate_recursive_relu import exact_matrix
from mnist_jumps import fragments
from mnist_queries import AXES, GRID, Queries
from mnist_residual import Residual
from mnist_tail import estimate_masks, orient, solve_missing
from mnist_teacher import loss_grad
from observe_mnist import make_oracle
from recursive_relu_teacher import forward


class TestProbing(unittest.TestCase):
    def test_loss_grad(self):
        rng = np.random.default_rng(21018)
        weights = [rng.normal(size=s) for s in ((4, 6), (4, 4), (4, 4), (4, 4), (3, 4))]
        x, labels = rng.normal(size=(11, 6)), rng.integers(3, size=11)
        _, gradients = loss_grad(weights, x, labels)
        for w, g in zip(weights, gradients):
            h = rng.normal(size=w.shape)*1.e-6
            w += h
            pos, _ = loss_grad(weights, x, labels)
            w -= 2*h
            neg, _ = loss_grad(weights, x, labels)
            w += h
            self.assertAlmostEqual(pos-neg, 2*np.sum(g*h), delta=1.e-11)

    def test_sparse_exact_and_replay(self):
        rng = np.random.default_rng(21019)
        weights = [rng.integers(-2, 3, size=s).astype(float)
                   for s in ((5, 784), (5, 5), (5, 5), (5, 5), (10, 5))]
        q = Queries(oracle=make_oracle(weights))
        pixel = next(j for j in range(784) if j not in AXES)
        x = rng.normal(size=32)
        result = q(x, pixel, -101)
        full = np.zeros(784, dtype=object)
        full[AXES] = np.rint(x * GRID).astype(int).astype(object)
        full[pixel] = -101
        ref = forward([exact_matrix(w) for w in weights], full)
        np.testing.assert_array_equal(result*F(1, q.scale), ref*F(1, GRID))
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "obs.json.gz"
            q.save(path)
            replay = Queries.load(path)
            with self.assertRaises(ValueError):
                replay(x, pixel, -100)
            np.testing.assert_array_equal(replay(x, pixel, -101), result)
            with self.assertRaises(ValueError):
                replay(x, pixel, -101)

    def test_jump_scaling(self):
        eye = exact_matrix(np.eye(3))
        d = np.array([1, 1, -2], dtype=object) * F(1, 2)
        e = np.array([F(-1), F(1, 4)], dtype=object)

        def score(x):
            r = np.rint(x*GRID).astype(int).astype(object)
            return np.array([int(t) for t in (8*e)*max(d @ r, 0)], dtype=object)

        score.scale = GRID*8
        u, v = np.array([1., 1., 1.25]), np.array([1., 1., .75])
        ev = u, v, score(u), score(v), score(u)+score(v)-2*score((u+v)/2)
        result, rays, known = fragments(score, eye, eye, {tuple(e): [ev]})
        self.assertTrue(known.all())
        np.testing.assert_array_equal(result[0], d)
        np.testing.assert_array_equal(rays[:, 0], e)

    def test_underdetermined_readout(self):
        eye = exact_matrix(np.eye(3))
        e = exact_matrix(np.array([[1., .5, -1.], [.25, 1., 1.]]))
        d = exact_matrix(np.array([[1., -.5, .25], [-.25, 1., .5], [.5, -1., 1.]]))
        rng = np.random.default_rng(21020)
        x = rng.integers(1, 256, size=(128, 3)) / 256.
        df, ef = d.astype(float), e.astype(float)
        y = np.maximum(x @ df.T, 0) @ ef.T
        signs, _ = orient(x, y, df * np.array([1, -1, 1])[:, None], ef)
        np.testing.assert_array_equal(signs, [1, -1, 1])
        known = np.ones_like(d, dtype=bool)
        known[0, 2] = known[1, 0] = known[2, 0] = False
        partial = d * known
        estimate, _ = estimate_masks(x, y, partial.astype(float), ef, known)
        scores = np.rint(y*GRID).astype(int).astype(object)
        actual = solve_missing(eye, eye, partial, e, known, estimate, x, x, scores, GRID)
        np.testing.assert_array_equal(actual, d)
        with self.assertRaises(ArithmeticError):
            solve_missing(eye, eye, partial, e, known, estimate, x, x*0, scores, GRID)

    def test_residual_requires_one_ray(self):
        eye = exact_matrix(np.eye(3))
        e = exact_matrix(np.array([[1., 0., -1.], [.25, 1., .5]]))

        def score(x):
            return e @ np.rint(x * GRID).astype(int).astype(object)

        score.scale = GRID
        r = Residual(score, eye, eye, eye[:2], e[:, :2])
        self.assertEqual(r(np.array([1., 2., 3.]))[0], 3*GRID)
        np.testing.assert_array_equal(r.ray, e[:, 2])
        ambiguous = Residual(score, eye, eye, eye[:1], e[:, :1])
        ambiguous(np.array([1., 2., 3.]))
        with self.assertRaises(ArithmeticError):
            ambiguous(np.array([1., 2., 4.]))


if __name__ == "__main__":
    unittest.main()
