"""Synthetic controls with known start directions and task components."""
import json
import unittest

import numpy as np

import gain_geometry as geometry


def fixture():
    # Each seed uses a different axis. The three task signals are orthogonal
    # to every start and to each other, and are identical across seed repeats.
    initial = np.zeros((3, 10, 96))
    for seed in range(3):
        initial[seed, :, seed] = 1
    trained = np.stack([2 * initial for _ in range(3)])
    for task in range(3):
        trained[task, :, :, task + 3] = 1
    return trained[:, 0], trained[1:, 1:], initial


class GainGeometryTests(unittest.TestCase):
    def test_seed_confound_removed_but_task_signal_retained(self):
        result = geometry.analyze_matrices(*fixture(), permutations=16)
        json.dumps(result, allow_nan=False)
        raw = result["seed_control"]["raw"]["fashion_kmnist"]
        self.assertEqual((raw["matched_pairs"], raw["mismatched_pairs"]), (3, 6))
        for key in ("cosine", "row_normalized_cosine"):
            self.assertAlmostEqual(raw[key]["matched_mean"], 4/5)
            self.assertEqual(raw[key]["mismatched_mean"], 0)
            np.testing.assert_allclose(result["primary"]["residual"][key], np.eye(3))
        residual = result["seed_control"]["residual"]
        self.assertAlmostEqual(residual["fashion_repeats"]["mean_cosine"], 1.)
        self.assertAlmostEqual(residual["kmnist_repeats"]["mean_cosine"], 1.)
        self.assertEqual(residual["mnist_fashion"]["matched_pairs"], 1)
        self.assertEqual(residual["mnist_kmnist"]["mismatched_pairs"], 2)
        report = result["initialization"]["fashion"]["25001"]
        np.testing.assert_allclose(report["coefficients"], np.full(10, 2))
        self.assertAlmostEqual(report["projected_energy_fraction"], 4/5)

    def test_projection_is_separate_for_each_row(self):
        start = fixture()[2]
        alpha = np.linspace(-2, 2, 10)
        g = start * alpha[None, :, None]
        g[:, :, 8] = 1.
        residual, coeff = geometry._residual(g, start)
        np.testing.assert_allclose(coeff, np.tile(alpha, (3, 1)))
        np.testing.assert_allclose((residual * start).sum(-1), 0)
        np.testing.assert_allclose(residual[:, :, 8], 1)

    def test_high_energy_row_does_not_dominate_mean_row_direction(self):
        x = np.zeros((1, 10, 96))
        x[..., 0] = 1.
        x[0, 0, 0] = 100
        y = x.copy()
        y[0, 0, 0] *= -1
        raw, normalized, rows = geometry._similarity(x, y)
        self.assertAlmostEqual(raw[0, 0], (9 - 10000)/(9 + 10000))
        self.assertAlmostEqual(normalized[0, 0], 0.8)
        np.testing.assert_array_equal(rows[:, 0, 0], [-1] + [1]*9)

    def test_singular_energy_ranks_and_centering(self):
        result = geometry.analyze_matrices(*fixture(), permutations=8)
        energy = result["primary"]["residual"]["energy"]
        np.testing.assert_allclose(energy["task_stack"]["energy_fractions"], [1/3]*3)
        self.assertEqual(energy["task_stack"]["energy_ranks"]["95"], 3)
        self.assertEqual(energy["centered_task_stack"]["energy_ranks"]["99"], 2)
        self.assertEqual(energy["by_task"]["mnist"]["energy_ranks"]["90"], 1)

    def test_shuffle_preserves_each_row_and_is_reproducible(self):
        x = np.repeat(np.arange(1., 11.)[:, None], 96, axis=1)
        result = geometry._permutation(x, x, np.random.default_rng(42), 17)
        for key in ["cosine", "row_normalized_cosine"]:
            self.assertAlmostEqual(result[key]["mean"], 1.)
            self.assertAlmostEqual(result[key]["q025"], 1.)
        rng = np.random.default_rng(13)
        x = rng.normal(size=(10, 96))
        a = geometry._permutation(x, x, np.random.default_rng(1), 257)
        b = geometry._permutation(x, x, np.random.default_rng(1), 257)
        self.assertEqual(a, b)
        self.assertAlmostEqual(a["cosine"]["observed"], 1)
        self.assertLess(a["cosine"]["q975"], 0.15)

    def test_zero_residual_cosine_is_undefined(self):
        _, _, initial = fixture()
        primary = np.repeat(initial[:1], 3, axis=0)
        extras = np.stack([initial[1:], initial[1:]])
        result = geometry.analyze_matrices(primary, extras, initial, permutations=8)
        json.dumps(result, allow_nan=False)
        residual = result["primary"]["residual"]
        self.assertIsNone(residual["cosine"][0][1])
        self.assertIsNone(residual["row_normalized_cosine"][0][1])
        self.assertEqual(residual["energy"]["task_stack"]["energy_ranks"]["99"], 0)

    def test_invalid_inputs(self):
        p, e, i = fixture()
        for bad in [(p[:2], e, i), (p, e, i*0), (p, e + np.nan, i)]:
            with self.assertRaises(ValueError):
                geometry.analyze_matrices(*bad)


if __name__ == "__main__":
    unittest.main()
