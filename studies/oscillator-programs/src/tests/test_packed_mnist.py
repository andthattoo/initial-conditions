"""Exercise Experiment 22 using synthetic maps and inputs only."""
import unittest

import numpy as np
from scipy.fft import dctn

from compress_mnist import allocate, choose, fitted, statistics
from packed_mnist import DIMS, pack_ring, predict, unpack_ring
from recursive_relu_teacher import forward


class TestPackedRing(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(22011)
        self.x = rng.standard_normal((17, 784))
        self.maps = [rng.normal(size=(n, d)) / d**.5 for d, n in zip(DIMS, DIMS[1:])]
        self.maps[2][4] = 0

    def test_packed_matches_dense_rounding(self):
        for dct in (False, True):
            widths = np.zeros(784, dtype=int)
            widths[::5] = np.arange(len(widths[::5])) % 23 + 2
            active = widths > 0
            matrices = [self.maps[0][:, active], *self.maps[1:]]
            fp = []
            for k, m in enumerate(matrices):
                step = np.max(abs(m), axis=1, keepdims=True)
                step[step == 0] = 1.
                lim = 2.**((widths[active] if k == 0 else 11)-1) - 1
                fp.append(np.rint(m / step * lim) * step / lim)
            x = self.x
            if dct:
                x = np.stack([dctn(row.reshape(28, 28), norm="ortho").ravel() for row in x])
            expected = forward(fp, x[:, active])
            payload = pack_ring(matrices, widths, 11, dct)
            np.testing.assert_allclose(predict(payload, self.x), expected, atol=1e-14)
            np.testing.assert_allclose(predict(payload, self.x[0]), expected[0], atol=1e-14)
            self.assertEqual(len(payload), 6 + 784 + 138*8 + 4*widths.sum() + 3392*11//8)

    def test_width_budget_and_validation_only(self):
        np.testing.assert_array_equal(allocate(np.array([1., .25, .0625, 0.]), 3), [3, 2, 0, 0])
        rows = [dict(name="A", bytes=40, val_disagreements=0, disagreements=7),
                dict(name="B", bytes=30, val_disagreements=1, disagreements=0)]
        self.assertEqual(choose(rows, 0), "A")
        self.assertEqual(choose(rows, 2), "B")

    def test_invalid_layout(self):
        widths = np.full(784, 9)
        raw = pack_ring(self.maps, widths, 9)
        for payload in (raw[:-1], raw+b"x", b"XXXX"+raw[4:], b""):
            with self.assertRaises(ValueError):
                unpack_ring(payload)
        for width in (0, 1, 25):
            with self.assertRaises(ValueError):
                pack_ring(self.maps, widths*0+width, 8)

    def test_calibration(self):
        raw = np.rint(abs(self.x)*60).clip(0, 255).astype(np.uint8)
        x = raw / 256.
        gram, target = statistics(raw, self.maps[0])
        mask = np.arange(784) < 9
        result = fitted(gram, target, mask)
        z = x[:, mask]
        ridge = 1.e-8 * np.trace(z.T @ z) / 9
        np.testing.assert_allclose((z.T @ z + ridge*np.eye(9)) @ result.T,
                                   z.T @ (x @ self.maps[0].T), atol=1.e-12)


if __name__ == "__main__":
    unittest.main()
