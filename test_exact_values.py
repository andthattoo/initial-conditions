import unittest

import numpy as np

from exact_values import ExactSpectrum


class ExactValuesTest(unittest.TestCase):
    def test_roundtrip_full_and_requested_rows(self):
        rng = np.random.default_rng(441)
        values = rng.uniform(.007, 25., ExactSpectrum.shape).astype("f")
        values[::2] *= -1
        table = ExactSpectrum.fit(values)
        self.assertEqual(table.nbytes, 4+8*values.size)
        loaded = ExactSpectrum(table.packed.copy())
        for rows in (slice(None), 7, -1, np.array([[12,12],[0,191]]), np.array([],int)):
            self.assertEqual(loaded[rows].shape, values[rows].shape)
            self.assertEqual(loaded[rows].tobytes(), values[rows].tobytes())

    def test_invalid_payload(self):
        raw = np.zeros(4+8*np.prod(ExactSpectrum.shape), np.uint8)
        with self.assertRaises(ValueError):
            ExactSpectrum(raw)
        with self.assertRaises(ValueError):
            ExactSpectrum(raw[:-1])


if __name__ == "__main__":
    unittest.main()
