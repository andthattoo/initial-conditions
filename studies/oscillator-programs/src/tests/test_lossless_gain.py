"""Synthetic checks of gain compression. No datasets or training code required."""
from struct import pack_into
import unittest
from zlib import crc32

import numpy as np

from lossless_gain import pack, unpack


class GainCodecTests(unittest.TestCase):
    def assert_round_trip(self, raw):
        payload = pack(raw)
        self.assertIsInstance(payload, bytes)
        self.assertLessEqual(len(payload), len(raw) + 12)
        self.assertEqual(unpack(payload), raw)
        self.assertEqual(pack(unpack(payload)), payload)
        return payload

    def test_normal_gains_and_bundle(self):
        rng = np.random.default_rng(26001)
        gains = rng.normal(0, .04, size=(3, 10, 96)).astype("<f4")
        raw = gains.tobytes()
        payload = self.assert_round_trip(raw)
        self.assertEqual(payload[:4], b"GLA1")
        self.assertLess(len(payload), len(raw))
        self.assertEqual(int.from_bytes(payload[4:8], "little"), 2880)
        decoded = unpack(payload)
        for i, program in enumerate(gains):
            self.assertEqual(decoded[i*3840:(i+1)*3840], program.tobytes())

    def test_arbitrary_bits_specials_and_padding(self):
        # Positive and negative zeros, subnormals, infinities, finite extrema
        # and several signaling and quiet NaN bit patterns. Never cast to float.
        special = np.array([0, 0x80000000, 1, 0x807fffff, 0x7f800000,
                            0xff800000, 0x7f7fffff, 0x7f800001,
                            0xffc01234, 0xffffffff], dtype="<u4")
        for count in (300, 301, 302, 303):
            raw = np.resize(special, count).tobytes()
            self.assertEqual(self.assert_round_trip(raw)[:4], b"GLA1")
        rng = np.random.default_rng(26002)
        for count in (0, 1, 2, 3, 31, 98, 1024, 2880):
            self.assert_round_trip(rng.bytes(4*count))
        self.assertEqual(pack(b"")[:4], b"GLR1")
        with self.assertRaises(ValueError):
            pack(b"abc")

    def test_sign_history_and_bit_boundaries(self):
        rng = np.random.default_rng(26003)
        words = rng.integers(0, 1 << 23, size=960, dtype=np.uint32) | (121 << 23)
        words |= rng.integers(0, 2, size=960, dtype=np.uint32) << 31
        other = words ^ (1 << 31)
        for pattern in ((words, words, other), (words, other, words), (other, other, other)):
            self.assert_round_trip(np.concatenate(pattern).astype("<u4").tobytes())

    def test_corruption_and_lengths(self):
        valid = pack(bytes(4*301))
        for i in (0, 4, 10, len(valid)//2, len(valid)-5, len(valid)-1):
            damaged = bytearray(valid)
            damaged[i] ^= 1
            with self.assertRaises(ValueError):
                unpack(bytes(damaged))
        for bad in (b"", valid[:8], valid[:-1], valid + b"x"):
            with self.assertRaises(ValueError):
                unpack(bad)
        for i in (0, 4, -1):
            body = bytearray(valid[:-4])
            if i == 4:
                pack_into("<I", body, 4, 0xffffffff)
            else:
                body[i] ^= 128  # magic or nonzero unused padding bit
            with self.assertRaises(ValueError):
                unpack(bytes(body) + crc32(body).to_bytes(4, "little"))


if __name__ == "__main__":
    unittest.main()
