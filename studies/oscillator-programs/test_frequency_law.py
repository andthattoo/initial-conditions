"""Synthetic factor-code tests without source networks or image datasets."""
from struct import pack_into
import unittest

import numpy as np
from scipy.fft import dctn

from frequency_law import maps, pack, predict, stream, unpack


def fixture(rank=7):
    rng = np.random.default_rng(23)
    return tuple(rng.normal(scale=0.25, size=(n, rank)) for n in (10, 32, 32))


def reference(g, u, v):
    blocks = [(u * row) @ v.T for row in g]
    return (np.concatenate(blocks[:6], axis=1), *blocks[6:9], blocks[9][:10])


class FrequencyLawTests(unittest.TestCase):
    def test_stream_without_dense_connections(self):
        from unittest.mock import patch
        x = np.random.default_rng(42).random((7, 784))
        for bits in (10, 12, 16, 32):
            raw = pack(*fixture(), bits)
            expected = predict(raw, x)
            with patch("frequency_law.maps", side_effect=AssertionError("Materialized maps")):
                np.testing.assert_allclose(stream(raw, x), expected, atol=1e-13)
                np.testing.assert_allclose(stream(raw, x[0]), expected[0], atol=1e-13)

    def test_map_order_orientation_and_readout(self):
        factors = fixture()
        generated = maps(*factors)
        self.assertEqual([w.shape for w in generated],
                         [(32, 192), (32, 32), (32, 32), (32, 32), (10, 32)])
        for w, expected in zip(generated, reference(*factors)):
            np.testing.assert_allclose(w, expected, atol=1e-15)

    def test_precision_byte_counts_and_independent_column_scales(self):
        factors = fixture(5)
        for i, a in enumerate(factors):
            a[:, i] = 0
            a[:, -1] *= 10**(i+1)
        for bits in (10, 12, 16, 32):
            raw = pack(*factors, bits)
            self.assertIsInstance(raw, bytes)
            self.assertEqual(len(raw), 12 + (60 if bits < 16 else 0)
                             + (74*5*bits + 7)//8)
            decoded = unpack(raw)
            for a, b in zip(factors, decoded):
                if bits >= 16:
                    expected = a.astype(np.float16 if bits == 16 else np.float32)
                else:
                    limit = (1 << (bits-1)) - 1
                    scale = abs(a).max(axis=0).astype(np.float32).astype(float)
                    step = scale / limit
                    expected = np.rint(a / np.where(step == 0, 1, step)) * step
                np.testing.assert_allclose(b, expected, rtol=1e-14, atol=0)
            self.assertEqual(pack(*decoded, bits), raw)

    def test_radial_dct_ring_against_independent_dense_prediction(self):
        x = np.random.default_rng(24).integers(0, 256, (1025, 784)) / 256
        coeff = dctn(x.reshape(-1, 28, 28), axes=(-2, -1), norm="ortho")
        indices = sorted(range(784), key=lambda i: (i//28)**2 + (i%28)**2)[:192]
        for bits in (10, 12, 16, 32):
            raw = pack(*fixture(), bits)
            weights = reference(*unpack(raw))
            y = coeff.reshape(-1, 784)[:, indices]
            for w in weights[:-1]:
                y = np.maximum(y @ w.T, 0)
            expected = y @ weights[-1].T
            self.assertGreater(np.linalg.norm(expected), 1e-6)
            actual = predict(raw, x)
            self.assertEqual(actual.shape, (1025, 10))
            np.testing.assert_allclose(actual, expected, atol=1e-12)
            np.testing.assert_allclose(predict(raw, x[0]), expected[0], atol=1e-12)

    def test_bad_factors_headers_scales_codes_and_padding(self):
        g, u, v = fixture(1)
        for args in [(g, u, v, 11), (g, u[:-1], v, 10), (g, u, v * np.nan, 12),
                     (g, u, np.hstack([v, v]), 32)]:
            with self.assertRaises(ValueError):
                pack(*args)
        raw = pack(g, u, v, 10)
        invalid = [b"", raw[:-1], raw + b"x", b"BAD1" + raw[4:]]
        for offset, fmt, value in [(4, "B", 8), (5, "B", 2), (8, "I", 0),
                                   (12, "f", -1), (12, "f", np.inf), (12, "f", 0),
                                   (24, "H", 1023), (-1, "B", 128)]:
            corrupted = bytearray(raw)
            pack_into("<" + fmt, corrupted, offset, value)
            invalid.append(corrupted)
        bad = bytearray(pack(g, u, v, 32))
        pack_into("<f", bad, 12, np.nan)
        invalid.append(bad)
        for data in invalid:
            with self.assertRaises(ValueError):
                unpack(data)
        with self.assertRaises(ValueError):
            predict(raw, np.zeros(192))


if __name__ == "__main__":
    unittest.main()
