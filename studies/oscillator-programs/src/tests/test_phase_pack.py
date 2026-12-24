"""Synthetic tests of the PH27 state codebook."""
import unittest

import numpy as np
import torch

from pack_phase import pack_states
from phase_lattice import table_state


class StateTableTests(unittest.TestCase):
    def test_exactly_representable_states(self):
        levels = np.arange(256).astype(np.float32)/256.
        a = np.resize(levels, (3, 5, 2, 96))
        packed = pack_states(a)
        self.assertEqual(len(packed), 3404)
        for k in range(3):
            torch.testing.assert_close(table_state(packed, k), torch.tensor(a[k]).double(),
                                       atol=0, rtol=0)

    def test_roundtrip_independent_lookup(self):
        x = np.random.default_rng(27020).normal(0, .03, (3, 5, 2, 96)).astype(np.float32)
        blob = pack_states(x)
        lut = np.frombuffer(blob, "<f2", count=256, offset=8)
        idx = np.frombuffer(blob, np.uint8, count=2880, offset=520).reshape(x.shape)
        actual = np.stack([table_state(blob, k).numpy() for k in range(3)])
        np.testing.assert_array_equal(actual, lut[idx])
        self.assertLess(float(np.linalg.norm(actual-x)/np.linalg.norm(x)), .03)

    def test_invalid_states_headers_slots_and_corruption(self):
        x = np.zeros((3, 5, 2, 96))
        p = pack_states(x)
        for raw, slot in [(p, -1), (p, 3), (p[:-1], 0), (b"???"+p[3:], 0),
                          (p[:1000]+b"x"+p[1001:], 2)]:
            with self.assertRaises(ValueError):
                table_state(raw, slot)
        x[0, 0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            pack_states(x)


if __name__ == "__main__":
    unittest.main()
