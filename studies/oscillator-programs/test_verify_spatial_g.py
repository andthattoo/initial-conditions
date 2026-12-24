"""Synthetic CPU parity and boundary checks for the spatial verifier."""
from contextlib import ExitStack
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

import spatial_g
from verify_spatial_g import _shift, logits


def fixture(rank, height=28, width=28):
    rng = torch.Generator(device="cpu").manual_seed(24000 + rank)
    x = torch.randint(0, 256, (5, 1, height, width), generator=rng).float() / 256
    x[0].zero_()
    x[1].zero_()
    x[1, 0, 0, -1] = 255 / 256
    g, u, v = [torch.randn((n, rank), generator=rng) for n in (10, 32, 32)]
    return x, g * (2 / (rank*32))**0.5, u, v


class SpatialVerifierTests(unittest.TestCase):
    def test_channel_routes_zero_pad_instead_of_wrapping(self):
        x = torch.arange(1, 1 + 32*3*4, dtype=torch.float32).reshape(1, 32, 3, 4)
        expected = torch.zeros_like(x)
        for channel in range(32):
            slot = (channel - 8) // 3
            k = 4 if channel < 8 else slot + int(slot >= 4)
            for i in range(3):
                for j in range(4):
                    row, col = i + k//3 - 1, j + k%3 - 1
                    if 0 <= row < 3 and 0 <= col < 4:
                        expected[0, channel, i, j] = x[0, channel, row, col]
        torch.testing.assert_close(_shift(x), expected, atol=0, rtol=0)

    def test_cpu_parity_no_convolutions_or_builtin_norms(self):
        for arch in ("shift", "local", "smooth_shift"):
            for rank, h, w in [(80, 28, 28), (96, 25, 31)]:
                with self.subTest(arch=arch, rank=rank):
                    x, g, u, v = fixture(rank, h, w)
                    original = [a.clone() for a in (x, g, u, v)]
                    blocks = (g[:, None, :] * u[None, :, :]) @ v.T
                    expected = spatial_g.forward_fn(arch, "cpu")(x, blocks)
                    with ExitStack() as context:
                        for op in ("conv2d", "group_norm", "layer_norm", "silu"):
                            context.enter_context(patch.object(F, op, side_effect=AssertionError))
                        actual = logits(x, g, u, v, arch)
                    self.assertEqual(actual.shape, (len(x), 10))
                    self.assertEqual(actual.dtype, torch.float32)
                    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
                    torch.testing.assert_close(actual.argmax(1), expected.argmax(1))
                    torch.testing.assert_close(actual[0], torch.zeros(10), atol=0, rtol=0)
                    for before, after in zip(original, (x, g, u, v)):
                        torch.testing.assert_close(before, after, atol=0, rtol=0)

    def test_normalization_is_per_sample_and_stable_at_zero(self):
        x, g, u, v = fixture(80)
        for arch in ("shift", "local", "smooth_shift"):
            batch = logits(x, g, u, v, arch)
            preprocessed = logits(x, g, u, v, "deskew_" + arch)
            torch.testing.assert_close(batch, preprocessed, atol=0, rtol=0)
            single = logits(x[-1:], g, u, v, arch)
            torch.testing.assert_close(batch[-1:], single, atol=2e-5, rtol=2e-5)
            zero = logits(x, torch.zeros_like(g), u, v, arch)
            torch.testing.assert_close(zero, torch.zeros_like(zero), atol=0, rtol=0)

    def test_invalid_shapes_types_and_architecture(self):
        x, g, u, v = fixture(80)
        for args in [(x, g, u, v, "flat"), (x[:, 0], g, u, v, "shift"),
                     (x, g[:, :1], u, v, "local"), (x, g, u.double(), v, "local")]:
            with self.assertRaises(ValueError):
                logits(*args)


if __name__ == "__main__":
    unittest.main()
