"""Independent local implementation and structural tests for the MNIST experiment."""
import unittest

import numpy as np
import torch

from lattice import Config, Lattice


def independent_scores(images, state, cfg):
    """NumPy reference with explicit toroidal shifts, no torch or convolution calls."""
    b, side, c = cfg.patch, cfg.side, cfg.channels
    kernel = (np.random.default_rng(cfg.rule_seed).standard_normal((c, c, 3, 3))
              * (cfg.gain/np.sqrt(9*c))).astype(np.float32).astype(np.float64)
    h = np.zeros((len(images), side, side, c), dtype=np.float64)
    for i in range(b):
        for j in range(b):
            h[..., b*i + j] = images[:, 0, i::b, j::b]*2.
    h[..., -cfg.learned:] = state.transpose(1, 2, 0)
    for _ in range(cfg.ticks):
        acc = np.zeros_like(h)
        for i in range(3):
            for j in range(3):
                neighbor = np.roll(h, (1-i, 1-j), axis=(1, 2))
                acc += neighbor @ kernel[:, :, i, j].T.copy()
        h = np.tanh(acc)
    m = side//2
    return h[:, m, m, :10]*5.


class Structure(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(189)
        self.net = Lattice(Config(patch=2, channels=16, learned=4, ticks=5))
        self.images = torch.rand(3, 1, 28, 28)
        self.state = torch.randn(self.net.shape)
        self.h = self.net.initial(self.images, self.state)

    def test_only_the_initial_state_can_train(self):
        self.assertEqual(list(self.net.parameters()), [])
        self.assertEqual(list(dict(self.net.named_buffers())), ['kernel'])
        old = self.net.kernel.clone()
        state = self.state.clone().requires_grad_()
        optimizer = torch.optim.Adam([state])
        self.net(self.images, state).square().sum().backward()
        self.assertTrue(torch.isfinite(state.grad).all())
        self.assertGreater(state.grad.abs().max().item(), 0.)
        optimizer.step()
        self.assertTrue(torch.equal(old, self.net.kernel))
        self.assertFalse(torch.equal(state, self.state))

    def test_translation_of_the_entire_field(self):
        # The program itself is spatially patterned, so it must move too.
        shift = (2, -3)
        rolled = self.net.initial(self.images.roll((4, -6), (-2, -1)),
                                  self.state.roll(shift, (-2, -1)))
        h = self.h
        for _ in range(4):
            torch.testing.assert_close(h.roll(shift, (-2, -1)), rolled)
            h, rolled = self.net.step(h), self.net.step(rolled)

    def test_light_cone_and_wraparound(self):
        n = self.net.cfg.side
        d = torch.minimum(torch.arange(n), n - torch.arange(n))
        radius = torch.maximum(d[:, None], d[None])
        a = self.h[:1].clone()
        b = a.clone()
        b[0, 0, 0, 0] += 1
        for tick in range(5):
            delta = (a-b).abs()[0].amax(0)
            self.assertTrue((delta[radius > tick] == 0).all())
            self.assertGreater(delta[-tick, -tick].item(), 0.)
            a, b = self.net.step(a), self.net.step(b)

    def test_feedback_and_interaction(self):
        h0 = self.net.initial(torch.zeros_like(self.images), self.state)
        diff = self.net.step(self.h) - self.net.step(h0)
        self.assertGreater(float(diff[:, -self.net.cfg.learned:].abs().max()), .01)
        z = torch.zeros_like(self.state)
        logits = self.net(self.images, self.state)
        cross = logits - self.net(self.images, z) - self.net(torch.zeros_like(self.images), self.state)
        self.assertGreater(float(cross.std()), .01)

    def test_restart_and_batch_independence(self):
        h = self.net.step(self.net.step(self.h))
        # Only the current field crosses this boundary.
        other = Lattice(self.net.cfg)
        for _ in range(3):
            h = other.step(h)
        actual = other.read(h)
        expected = self.net(self.images, self.state)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual[:1], self.net(self.images[:1], self.state),
                                   atol=1e-5, rtol=1e-5)

    def test_independent_implementation(self):
        for cfg in [self.net.cfg, Config(), Config(patch=1, channels=16, learned=15, ticks=14)]:
            net = Lattice(cfg)
            state = torch.randn(net.shape)
            got = net(self.images, state).numpy()
            expected = independent_scores(self.images.numpy(), state.numpy(), cfg)
            np.testing.assert_allclose(got, expected, rtol=1.e-4, atol=1.e-4)


if __name__ == '__main__':
    unittest.main()
