"""Tests for the coefficient fit, spectral ordering, optimizer and model selection."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fit_frequency_law import augmented, blocks, fit, forward_torch, solve_modes
from frequency_law import maps
from frequency_targets import baseline, frequency_blocks, targets, ORDER
from packed_mnist import Ring, _clocks, cosine
from train_frequency_law import select


class FitTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(23040)
        self.factors = [self.rng.normal(size=(n, 4))*.4 for n in (10, 32, 32)]
        self.layers = maps(*self.factors)

    def test_positive_rescaling(self):
        from replicate_frequency_law import balance
        g, u, v = self.factors
        g[6] *= .001
        g[7] *= 100
        x = self.rng.normal(size=(11, 192))
        original = targets(x, maps(g, u, v))[:, -10:]
        other = targets(x, maps(*balance(g, u, v)))[:, -10:]
        np.testing.assert_allclose(original, other, atol=1e-12)

    def test_padded_readout_and_training(self):
        w = blocks(*self.factors)
        goal = frequency_blocks(self.layers)
        np.testing.assert_allclose(w[:9], goal[:9], atol=1e-14)
        np.testing.assert_allclose(w[9, :10], goal[9, :10], atol=1e-14)
        self.assertFalse(goal[9, 10:].any())
        x = self.rng.normal(size=(19, 192))
        pred = forward_torch(torch.from_numpy(x), torch.from_numpy(w)).numpy()
        np.testing.assert_allclose(pred, targets(x, self.layers), atol=1e-13)
        result = fit(self.factors, x, pred, 1, steps=4, batch=8, device="cpu")
        self.assertTrue(all(np.isfinite(f).all() for f in result))

    def test_als_and_padding(self):
        f = [x[:, :1] for x in self.factors]
        w = frequency_blocks(maps(*f))
        first = solve_modes(w, 1, 23)
        w[9, 10:] = 9999.
        second = solve_modes(w, 1, 23)
        np.testing.assert_allclose(frequency_blocks(maps(*first)), frequency_blocks(maps(*f)), atol=1e-5)
        np.testing.assert_allclose(blocks(*first), blocks(*second))

    def test_reorder_from_spatial_to_radial(self):
        a = self.layers[0][:, np.argsort(ORDER)]
        dummy = Ring(np.sort(ORDER), True, [_clocks(m) for m in (a, *self.layers[1:])])
        with patch("frequency_targets.REFERENCE") as source, patch("frequency_targets.unpack_ring", return_value=dummy):
            source.read_bytes.return_value = b""
            np.testing.assert_array_equal(baseline(), frequency_blocks(self.layers))
        x = self.rng.normal(size=(3, 784))
        np.testing.assert_allclose(dummy.execute(x), targets(cosine(x)[:, ORDER], self.layers)[:, -10:],
                                   atol=1e-12)

    def test_augmented_groups(self):
        x = self.rng.normal(size=(6, 784)).astype(np.float32)
        z = cosine(x)[:, ORDER]
        m = [self.rng.normal(size=(32, 784))*.02, *self.layers[1:]]
        y = targets(x, m).astype(np.float32)
        ax, ay = augmented(x, z, y, m, ORDER, "cpu", copies=1)
        self.assertEqual(ax.shape, (18, 192))
        self.assertEqual(ay.shape, (18, 138))
        np.testing.assert_array_equal(ax[6:12], z)
        np.testing.assert_array_equal(ay[6:12], y)
        self.assertFalse(np.array_equal(ax[12:], z))

    def test_selection_has_no_test_dependency(self):
        candidates = [dict(name=name, stage=stage, val_disagreements=n, val_relative=.1, bytes=size)
                      for name, stage, n, size in (("x", "Distilled", 3, 9), ("y", "Augmented", 201, 5),
                                                  ("z", "Augmented", 190, 11), ("a", "Augmented", 168, 12))]
        self.assertEqual(select(candidates), {"selected.flw": "z", "faithful.flw": "x", "augmented.flw": "a"})


if __name__ == "__main__":
    unittest.main()
