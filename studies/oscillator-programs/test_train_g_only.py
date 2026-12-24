"""Protocol checks with synthetic data, independent of the MNIST download."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import evaluate_g_only as evaluate
import fixed_basis
import spatial_g
import predict_digit_g
import train_g_only as training


class GainTests(unittest.TestCase):
    def test_strict_seeds_change_g_only(self):
        for kind, arch in (("random", "flat"), ("analytic", "flat"), ("sign", "deskew_shift")):
            g1, sc1, u1, v1 = training.setup(kind, 96, "fresh", 24010, arch)
            g2, sc2, u2, v2 = training.setup(kind, 96, "fresh", 24011, arch)
            self.assertFalse(np.array_equal(g1, g2))
            np.testing.assert_array_equal(sc1, sc2)
            np.testing.assert_array_equal(u1, u2)
            np.testing.assert_array_equal(v1, v2)
            self.assertEqual(g1.size, 960)
            if kind == "sign":
                np.testing.assert_array_equal(u1[:, :32] @ v1[:, :32].T, 32*np.eye(32))
                self.assertEqual(set(np.unique(u1)), {-1, 1})
        with self.assertRaises(ValueError):
            training.setup("learned", 80, "fresh", 24011, "shift")

    def test_flat_route_agrees_with_ring(self):
        x = torch.linspace(0, .99, 3*784).reshape(3, 1, 28, 28)
        z, scale, u, v = training.setup("analytic", 96, "fresh", 24, "flat")
        args = z*scale, u, v
        expected = fixed_basis.predict(x.flatten(1), *args)
        actual = training.flat_forward("cpu")(x, training.make_maps(*map(torch.tensor, args)))
        np.testing.assert_allclose(actual.numpy(), expected, rtol=2e-4, atol=1e-5)

    def test_all_rows_receive_gradient(self):
        z, scale, u, v = training.setup("sign", 96, "fresh", 8, "deskew_shift")
        g = torch.tensor(z*scale, requires_grad=True)
        generator = torch.Generator().manual_seed(7)
        x = torch.rand(3, 1, 28, 28, generator=generator)
        pred = spatial_g.forward_fn("deskew_shift", "cpu")(
            spatial_g.deskew(x), training.make_maps(g, torch.tensor(u), torch.tensor(v)))
        pred.square().sum().backward()
        self.assertTrue(torch.isfinite(g.grad).all())
        self.assertEqual(g.grad.count_nonzero().item(), 960)

    def test_preprocessing_is_independent_and_zero_safe(self):
        x = torch.zeros(3, 1, 28, 28)
        x[0, 0, 3:25, 16:20] = .8
        x[1, 0, 0, 0] = 1.
        y = spatial_g.deskew(x)
        torch.testing.assert_close(y, torch.cat([spatial_g.deskew(t) for t in x.split(1)]))
        self.assertEqual(float(y[2].sum()), 0.)
        self.assertAlmostEqual(float(y[0, 0, 10, 13]), .8, places=5)
        self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(float(evaluate.translated(x, 1, 1)[1].sum()), 0.)
        torch.testing.assert_close(evaluate.translated(x, 0, 0), x)

    def test_cpu_optimization_reloads_only_g(self):
        rng = torch.Generator().manual_seed(24)
        x = torch.rand(17, 1, 28, 28, generator=rng)
        y = torch.arange(17) % 10
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            data = (x[:11], y[:11], x[11:], y[11:])
            run = training.train(data, "flat", "analytic", 80, "fresh", 42, 4,
                                 6, .01, .5, .25, folder=Path(tmp))
            path = Path(tmp) / run["name"]
            self.assertEqual({p.name for p in path.iterdir()}, {"run.json", "g.bin"})
            self.assertEqual((path / "g.bin").stat().st_size, 3200)
            rows = evaluate.validate([path], data[2:], "cpu")
            self.assertEqual(rows[0]["validation"]["correct"], run["validation_correct"])
            (path / "g.bin").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                evaluate.restore(path, "cpu")

    def test_standalone_regenerates_factors_and_scores_raw_digits(self):
        for kind in ("random", "sign", "analytic"):
            for rank in (80, 96):
                actual = predict_digit_g.regenerate(kind, rank)
                expected = spatial_g.basis(kind, rank, "deskew_shift")
                for a, b in zip(actual, expected):
                    np.testing.assert_array_equal(a, b)
        p = np.random.default_rng(42).integers(0, 256, (5, 28, 28), dtype=np.uint8)
        arch = "deskew_smooth_shift"
        z, scale, u, v = training.setup("sign", 96, "fresh", 9, arch)
        arrays = list(map(torch.tensor, (z*scale, u, v)))
        images = spatial_g.deskew(torch.tensor(p)[:, None]/256.)
        for policy, count in (("single", 1), ("nine", 9)):
            expected = evaluate.views(images, arrays, arch, policy)
            actual = predict_digit_g.predict(p, (z*scale).astype("<f4").tobytes(),
                                              arch=arch, kind="sign", views=count)
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
            self.assertTrue(torch.equal(actual.argmax(1), expected.argmax(1)))

    def test_selection_excludes_inherited_data_and_ignores_test(self):
        def row(policy, val, test, inherited=0):
            return dict(policy=policy, inherited=inherited,
                        validation=dict(correct=val, loss=.5), test=dict(correct=test))
        single = row("single", 6, 2)
        nine = row("nine", 8, 1)
        candidates = [row("single", 4, 9), single, nine, row("single", 10, 10, 5120)]
        self.assertIs(evaluate.select(candidates), nine)
        self.assertIs(evaluate.select(candidates, single=True), single)


if __name__ == "__main__":
    unittest.main()
