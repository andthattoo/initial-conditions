"""Synthetic OSC1 fixtures, including non-byte-aligned tapes."""
from struct import pack_into
import unittest

import numpy as np

from mnist_lattice import Program, compile_turns, run
from oscillator_pack import pack, unpack


class OscillatorPackTests(unittest.TestCase):
    def test_partial_blocks_all_quantized_widths(self):
        # 3x3, 3x2, 2x3. Each block has a different gain maximum.
        values = np.linspace(-np.pi, np.pi, 21)
        values[3:6] = [-10, 0, 4]
        values[10:12] = [0, 0]
        values[18:20] = [0.003, -0.005]
        p = Program((5, 3, 2), values.copy())
        units = np.full(21, np.pi)
        units[3:6], units[10:12], units[18:20] = 10, 1, 0.005
        for bits in range(4, 25):
            with self.subTest(bits=bits):
                payload = pack(p, bits)
                self.assertIsInstance(payload, bytes)
                self.assertEqual(len(payload), 9 + 12 + 24 + (21*bits + 7)//8)
                q = unpack(payload)
                self.assertEqual(q.dims, p.dims)
                limit = 2**(bits-1) - 1
                expected = np.rint(values / units * limit) / limit * units
                np.testing.assert_array_equal(q.values, expected)
                self.assertEqual(pack(q, bits), payload)
        np.testing.assert_array_equal(p.values, values)

    def test_ieee_order_signed_zero_and_executable_output(self):
        rng = np.random.default_rng(22)
        p = compile_turns(rng.normal(size=(4, 7)), rng.normal(size=(3, 4)))
        p.values[0] = -0.0
        x = rng.normal(size=(10, 7))
        for bits, dtype in ((32, "<f4"), (64, "<f8")):
            data = pack(p, bits)
            self.assertEqual(data[21:], p.values.astype(dtype).tobytes())
            q = unpack(data)
            self.assertTrue(np.signbit(q.values[0]))
            np.testing.assert_allclose(run(q, x), run(p, x), atol=1e-5)
        np.testing.assert_array_equal(run(unpack(pack(p, 64)), x), run(p, x))

    def test_full_size_byte_accounting(self):
        p = Program((784, 32, 32, 32, 32, 10), np.zeros(28480))
        for bits in [4, 7, 11, 24, 32, 64]:
            payload = pack(p, bits)
            self.assertEqual(len(payload), (265 if bits < 32 else 33) + 3560 * bits)
            np.testing.assert_array_equal(unpack(payload).values, p.values)

    def test_malformed_headers_streams_and_values(self):
        p = Program((1, 1, 1), np.array([1., 0.]))
        for bits in [3, 25, 30, 65, 4.5]:
            with self.assertRaises(ValueError):
                pack(p, bits)
        data = pack(p, 5)
        invalid = [b"", data[:-1], data + b"x", b"XYZ1" + data[4:]]
        for offset, fmt, value in [(4, "B", 25), (5, "I", 2**32-1), (9, "I", 0),
                                   (21, "d", -1), (21, "d", np.inf), (21, "d", 0),
                                   (37, "B", 31), (38, "B", 128)]:
            bad = bytearray(data)
            pack_into("<" + fmt, bad, offset, value)
            invalid.append(bad)
        bad = bytearray(pack(p, 32))
        pack_into("<f", bad, 21, np.nan)
        invalid.append(bad)
        for payload in invalid:
            with self.assertRaises(ValueError):
                unpack(payload)


if __name__ == "__main__":
    unittest.main()
