"""Lossless literal ring storage checks using synthetic programs only."""
from fractions import Fraction
from hashlib import sha256
import unittest

import numpy as np

from lossless_ring import pack, unpack
from mnist_lattice import ExactProgram


class LosslessRingTests(unittest.TestCase):
    def assert_round_trip(self, p):
        payload = pack(p)
        self.assertIsInstance(payload, bytes)
        q = unpack(payload)
        self.assertEqual(p.dims, q.dims)
        self.assertEqual(p.tapes, q.tapes)
        self.assertEqual(p.scales, q.scales)
        self.assertEqual(payload, pack(q))
        x = tuple(Fraction(i-3, i+1) for i in range(p.dims[0]))
        self.assertEqual(p.run(x), q.run(x))
        return payload

    def test_literal_extremes_and_rational_scales(self):
        # Include zero rows, powers of two, odd values wider than FP64, and
        # more than 127 trailing zeros. No normalization of tapes allowed.
        tapes = (((0, 0, 0, 0, 0), (1, -1, 0, 2**510, -(2**129 + 7) << 300)),
                 ((-2**99, 2**342), (2**53-1, 1)),
                 ((0, -9),))
        scales = ((Fraction(1, 3), Fraction(2**521 + 17, 7)),
                  (Fraction(3, 5), Fraction(2, 2**1024 + 1)), (Fraction(5, 6),))
        self.assert_round_trip(ExactProgram(tapes, scales))

    def test_width_one(self):
        self.assert_round_trip(ExactProgram.from_maps([[1]], [[0]], [[-1]]))

    def test_dense_binary64(self):
        rng = np.random.default_rng(22021)
        p = ExactProgram.from_maps(*(rng.normal(size=s)
                                     for s in ((16, 177), (16, 16), (16, 16), (7, 16))))
        payload = self.assert_round_trip(p)
        self.assertLess(len(payload), 8 * sum(len(r) for t in p.tapes for r in t))

    def test_tampering_truncation_and_trailing_bytes(self):
        payload = pack(ExactProgram.from_maps([[2, 1], [1, 0]], [[3, -5]]))
        for i in (0, 12, len(payload)//2, len(payload)-33, len(payload)-1):
            bad = bytearray(payload)
            bad[i] ^= 1
            with self.assertRaises(ValueError):
                unpack(bytes(bad))
        for bad in (b"", payload[:24], payload[:-1], payload + b"\x00"):
            with self.assertRaises(ValueError):
                unpack(bad)
        raw = payload[:-32] + b"\x00"
        with self.assertRaisesRegex(ValueError, "Trailing"):
            unpack(raw + sha256(raw).digest())


if __name__ == "__main__":
    unittest.main()
