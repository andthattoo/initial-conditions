"""Controlled two-ReLU identification and transcript replay checks."""
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from deep_relu_identify import (GRID, Observations, factor, identify, independent_rows,
                                infer_masks, linear_patches)
from deep_relu_scan import normalize, signature


def fractions(values, denominator):
    return np.array([[Fraction(int(v), denominator) for v in row] for row in values],
                    dtype=object)


class DeepReluIdentifyTests(unittest.TestCase):
    def setUp(self):
        # Denominators are 2, 4 and 8 respectively. The chosen directional
        # derivative has both signs, forcing orientation of the output rays.
        self.a = np.array([[2, -1, 0], [1, 1, -1], [0, 1, 1]])
        self.b = np.array([[4, -1, -1], [-1, 4, -1], [-1, -1, 4]])
        self.c = np.array([[2, -3, 1], [1, 2, -1], [-1, 1, 4]])

    def query(self, mode):
        def oracle(key, grid):
            x = np.asarray(key, dtype=object)
            h = np.maximum(self.a @ x, 0)
            y = self.c @ np.maximum(self.b @ h, 0)
            if mode == "exact":
                return y.tolist(), 64 * grid
            return (y.astype(float) / (64 * grid)).tolist(), 1
        return Observations(mode, 3, oracle=oracle)

    def test_mask_inference_and_factor_reconstruction(self):
        # Deliberately include a duplicate and unequal gate counts.
        h = np.array([[1, 1, 12], [12, 1, 1], [1, 12, 1], [4, 4, 1],
                      [1, 4, 4], [4, 1, 4], [5, 4, 3], [8, 1, 1]], dtype=float)
        points = np.linalg.solve(self.a / 2, h.T).T
        active = (h @ self.b.T > 0).astype(int)
        order = sorted(range(3), key=lambda j: tuple(active[:, j]))
        matrices = np.stack([(self.c * row) @ self.b @ self.a for row in active])
        jac = matrices.astype(float) / 64
        masks, residual = infer_masks(jac)
        np.testing.assert_array_equal(masks, active[:, order])
        self.assertLess(residual, 1e-10)
        keep = independent_rows(masks)
        self.assertEqual(len(keep), 3)
        self.assertEqual(np.linalg.matrix_rank(masks[keep]), 3)

        scales = np.max(abs(self.c), axis=0)
        expected_b = fractions(self.b * scales[:, None], 32)[order]
        expected_c = np.stack([fractions(self.c[:, j:j+1].T, int(scales[j]))[0]
                               for j in order], axis=1)
        for exact in (True, False):
            with self.subTest(exact=exact):
                first = fractions(self.a, 2) if exact else self.a / 2
                raw = matrices.astype(object) if exact else jac
                b, c = factor(first, points, raw, masks, 64 if exact else 1, exact)
                if exact:
                    np.testing.assert_array_equal(b, expected_b)
                    np.testing.assert_array_equal(c, expected_c)
                else:
                    np.testing.assert_allclose(b, expected_b.astype(float), atol=1e-12)
                    np.testing.assert_allclose(c, expected_c.astype(float), atol=1e-12)
                for i, mask in enumerate(masks):
                    recovered = (c * mask) @ b @ first
                    if exact:
                        np.testing.assert_array_equal(recovered * 64, matrices[i])
                    else:
                        np.testing.assert_allclose(recovered, jac[i], atol=1e-12)

    def test_positive_stencils_match_known_maps(self):
        for mode in ("exact", "float64"):
            query = self.query(mode)
            first = fractions(self.a, 2) if query.exact else self.a / 2
            points, raw, _ = linear_patches(query, first)
            h = points @ self.a.T / 2
            self.assertTrue(np.all(h > 0))
            masks = (h @ self.b.T > 0).astype(int)
            expected = np.stack([(self.c * row) @ self.b @ self.a for row in masks])
            if query.exact:
                np.testing.assert_array_equal(raw, expected * GRID)
            else:
                np.testing.assert_allclose(raw, expected / 64, atol=1e-10)

    def test_replay_after_first_layer_is_known(self):
        # This fixture tests everything downstream of the heuristic first scan.
        for mode in ("exact", "float64"):
            query = self.query(mode)
            first = fractions(self.a, 2) if query.exact else self.a / 2
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as work, \
                    patch("deep_relu_identify.find_first", side_effect=lambda q, n: (first, {})):
                maps, info = identify(query)
                path = Path(work) / "trace.json.gz"
                query.save(path)
                replay = Observations.load(path)
                self.assertIsNone(replay.oracle)
                recovered, report = identify(replay)
                self.assertEqual(info["queries"], len(query.rows))
                self.assertEqual(info["masks"], report["masks"])
                self.assertEqual(report["mask_rank"], 3)
                for a, b in zip(maps, recovered):
                    np.testing.assert_array_equal(a, b)
                for bad in (query.rows[:-1], list(reversed(query.rows)),
                            query.rows + query.rows[:1]):
                    with self.assertRaises(ValueError):
                        identify(Observations(mode, 3, rows=bad, scale=query.scale))

    def test_signature_rejects_mixed_switches(self):
        l = np.array([-1., -1., 0.])
        r = -l
        for mode in ("exact", "float64"):
            for isolated in (True, False):
                def oracle(key, grid):
                    y = max(key[0], 0)
                    vec = [2*y, -3*y, 0] if isolated else [max(z, 0) for z in key]
                    return (vec, grid) if mode == "exact" else ([z / grid for z in vec], 1)
                q = Observations(mode, 3, oracle=oracle)
                a, b = q(l), q(r)
                event = l, r, a, b, a + b - 2 * q((l+r) / 2)
                result = signature(q, event, np.eye(3))
                if isolated:
                    key, direction, row = result
                    self.assertEqual(row, 1)
                    np.testing.assert_allclose(abs(np.asarray(key)), [1, 0, 0])
                    np.testing.assert_allclose(direction, np.array([2, -3, 0]) / np.sqrt(13))
                else:
                    self.assertIsNone(result)

    def test_invalid_queries_and_rank_deficiencies(self):
        query = self.query("exact")
        for v in (np.nan, np.inf, 2**21):
            with self.assertRaises(ValueError):
                query(np.full(3, v))
        self.assertEqual(query.count, 0)
        with self.assertRaises(ValueError):
            Observations("exact", 3, rows=[([0, 0, 0], [0, 0])], scale=1)(np.zeros(3))
        with self.assertRaises(ValueError):
            Observations("exact", 3, oracle=lambda k, g: (k, 2), scale=1)(np.zeros(3))
        with self.assertRaises(ValueError):
            independent_rows(np.array([[1, 1, 0], [0, 0, 1], [1, 1, 1]]))
        with self.assertRaises(ArithmeticError):
            normalize(np.zeros(3), False)


if __name__ == "__main__":
    unittest.main()
