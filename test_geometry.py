"""NumPy-only geometry checks. Run with python -m unittest test_geometry."""
import json
import unittest

import numpy as np

from geometry import analyze, fit_sites


def planted(dim, seed=111):
    """Three spheres hidden by affine mixing with five nuisance directions."""
    rng = np.random.default_rng(seed)
    n = 2200
    sites = rng.normal(size=(n, 3, dim))
    sites /= np.linalg.norm(sites, axis=-1, keepdims=True)
    truth = sites.reshape(n, -1)
    raw = np.column_stack((truth, rng.normal(size=(n, 5))))
    features = raw @ rng.normal(size=(raw.shape[1], 28)) + rng.normal(size=28)
    targets = truth @ rng.normal(size=(truth.shape[1], 20))
    return features, targets, sites


def split(x, f):
    return x[:1500], x[1500:1850], x[1850:], f[:1500], f[1500:1850], f[1850:]


class GeometryTest(unittest.TestCase):
    def test_planted_blocks_recovered_up_to_frame(self):
        for d in (2, 3, 4):
            with self.subTest(dimension=d):
                rank = 3*d
                x, f, truth = planted(d)
                row = next(r for r in analyze(*split(x,f), ranks=(rank,)) if r["dim"] == d)
                self.assertEqual(row["status"], "ok")
                self.assertEqual(row["input_rank"], rank+5)
                self.assertEqual(row["predictive_rank"], rank)
                self.assertGreater(row["test_r2"], 0.99999)
                self.assertGreater(row["null_gap"], 1e4)
                self.assertLess(row["eig_spread"], 1e-8)
                self.assertLess(row["test_radius"], 1e-8)
                self.assertGreater(row["min_coverage"], .7)
                mapper = fit_sites(x[:1500], f[:1500], rank, d)
                recovered = mapper(x[-30:]).transpose(1, 0, 2)
                actual = truth[-30:].transpose(1, 0, 2)
                # Compare sitewise Gram matrices after matching permutations.
                g = recovered @ recovered.transpose(0, 2, 1)
                h = actual @ actual.transpose(0, 2, 1)
                cost = np.linalg.norm(g[:, None] - h, axis=(2, 3))
                self.assertEqual(len(set(cost.argmin(axis=1))), 3)
                self.assertLess(cost.min(axis=1).max(), 1e-6)

    def test_distorted_test_radius_is_visible(self):
        x, f, _ = planted(3)
        row = analyze(*split(x,f), ranks=(9,))[0]
        x[1850:] = 2*x[1850:] - x[:1500].mean(axis=0)
        f[1850:] = -f[1850:]
        distorted = analyze(*split(x,f), ranks=(9,))[0]
        for key in ("val_r2", "val_radius", "val_null", "null_gap", "eig_gap"):
            self.assertEqual(row[key], distorted[key])
        self.assertGreater(distorted["test_radius"], .7)
        self.assertGreater(distorted["test_null"], 1.)
        self.assertLess(distorted["test_r2"], 0.)

    def test_gaussian_and_insufficient_support(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(2200, 17))
        f = x @ rng.normal(size=(17, 15))
        row = analyze(*split(x,f), ranks=(9,))[0]
        self.assertGreater(row["test_null"], .6)
        self.assertLess(row["null_gap"], 1.5)
        self.assertTrue(row["spd_excluded"])
        self.assertEqual(row["status"], "no_spd")
        self.assertIsNone(row["test_radius"])
        short = analyze(x[:24],x[24:30],x[30:],f[:24],f[24:30],f[30:],ranks=(9,))[0]
        self.assertEqual(short["status"], "under_sampled")
        flat = analyze(*split(x, np.ones_like(f)), ranks=(9,))[0]
        self.assertEqual(flat["status"], "rank_deficient")
        json.dumps([row, short, flat], allow_nan=False)
        with self.assertRaisesRegex(ValueError, "no_candidate"):
            fit_sites(x, f, 8, 3)

    def test_geometry_is_order_blind_for_paired_shuffles(self):
        x, f, _ = planted(3)
        rng = np.random.default_rng(92)
        x += .015 * rng.normal(size=x.shape)
        parts = split(x,f)
        idx = rng.permutation(len(parts[0]))
        permuted = (parts[0][idx], *parts[1:3], parts[3][idx], *parts[4:])
        a = analyze(*parts, ranks=(9,))[0]
        b = analyze(*permuted, ranks=(9,))[0]
        for key in ("null_gap", "val_r2", "test_null", "test_radius", "eig_gap"):
            self.assertAlmostEqual(a[key], b[key], places=7)


if __name__ == "__main__":
    unittest.main()
