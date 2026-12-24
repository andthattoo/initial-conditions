"""Synthetic checks of the flat fixed-basis experiment."""
from hashlib import sha256
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.fft import dctn

import fixed_basis as fixed
from frequency_law import pack


class FixedBasisTests(unittest.TestCase):
    def test_random_reproducibility_and_draw_order(self):
        for rank in [80, 96]:
            rng = np.random.default_rng(24001)
            for value in fixed.basis("random", rank):
                expected = rng.standard_normal((32, rank)).astype(np.float32)
                self.assertEqual(value.dtype, np.float32)
                np.testing.assert_array_equal(value, expected)

    def test_analytic_dense_orthogonal_outer_products(self):
        for rank in [80, 96]:
            u, v = fixed.basis("analytic", rank)
            for value in (u, v):
                self.assertEqual(value.shape, (32, rank))
                self.assertEqual(value.dtype, np.float32)
                self.assertTrue(np.all(value != 0))
                np.testing.assert_allclose(np.mean(value.astype(float)**2, axis=0),
                                           1, atol=1e-7)
            atoms = np.einsum("ir,jr->ijr", u.astype(float), v.astype(float))
            atoms = atoms.reshape(1024, rank)
            np.testing.assert_allclose(atoms.T @ atoms / 1024, np.eye(rank), atol=1e-7)

    def test_learned_factors_reproduce_mock_fp16_artifacts(self):
        rng = np.random.default_rng(24002)
        for rank, name in [(80, "law_43.flw"), (96, "law_51.flw")]:
            factors = tuple(rng.normal(size=(n, rank)) for n in (10, 32, 32))
            raw = pack(*factors, 16)
            with patch.object(Path, "read_bytes", autospec=True, return_value=raw) as read:
                actual = fixed.start_g(rank), *fixed.basis("learned", rank)
                self.assertEqual([call.args[0].name for call in read.call_args_list],
                                 [name, name])
            for a, b in zip(actual, factors):
                self.assertEqual(a.dtype, np.float32)
                np.testing.assert_array_equal(a, b.astype(np.float16))
            with patch.object(Path, "read_bytes", return_value=pack(*factors, 32)):
                with self.assertRaises(ValueError):
                    fixed.start_g(rank)

    def test_digest_independent_of_layout_and_endianness(self):
        u, v = fixed.basis("analytic", 96)
        data = np.vstack((u, v)).astype("<f4").tobytes()
        expected = sha256(data).hexdigest()
        self.assertEqual(fixed.digest(np.asfortranarray(u), v.astype(">f4")), expected)
        self.assertNotEqual(fixed.digest(v, u), expected)

    def test_predict_radial_order_preserves_supplied_precision(self):
        rng = np.random.default_rng(24003)
        x = rng.integers(0, 256, (1025, 784)) / 256
        g = rng.normal(scale=0.02, size=(10, 80))
        u, v = fixed.basis("random", 80)
        saved = [a.copy() for a in (x, g, u, v)]
        blocks = [(u * gains) @ v.T for gains in g]
        order = sorted(range(784), key=lambda i: (i // 28)**2 + (i % 28)**2)
        coeff = dctn(x.reshape(-1, 28, 28), axes=(-2, -1), norm="ortho")
        y = coeff.reshape(-1, 784)[:, order[:192]]
        for w in [np.hstack(blocks[:6]), *blocks[6:9]]:
            y = np.maximum(y @ w.T, 0)
        expected = y @ blocks[9][:10].T
        with patch("frequency_law.pack", side_effect=AssertionError):
            batch = fixed.predict(x, g, u, v)
            single = fixed.predict(x[0], g, u, v)
        self.assertEqual(batch.shape, (1025, 10))
        self.assertEqual(single.shape, (10,))
        np.testing.assert_allclose(batch, expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(single, expected[0], rtol=1e-12, atol=1e-12)
        for original, after in zip(saved, (x, g, u, v)):
            np.testing.assert_array_equal(after, original)

    def test_invalid_basis_requests(self):
        for kind, rank in [("analytic", 0), ("analytic", 1025),
                           ("other", 80), ("learned", 79)]:
            with self.assertRaises(ValueError):
                fixed.basis(kind, rank)


if __name__ == "__main__":
    unittest.main()
