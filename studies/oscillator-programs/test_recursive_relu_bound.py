"""Tests for the post-extraction invariance certificate."""
from fractions import Fraction
import json
import unittest
from unittest.mock import patch

import numpy as np

from recursive_relu_bound import prove_invisible


class InvisibleCoefficientTests(unittest.TestCase):
    def test_requires_active_domain_and_negative_terms(self):
        # On v >= u the second term is off and v-u <= 2v.
        # Elsewhere the changed term is off, but the output can be positive.
        b = np.array([[-1, 1], [3, -4], [0, 1]], dtype=object)
        w = np.array([1, 1, -2], dtype=object) * Fraction(1, 3)
        proof = prove_invisible(b, w, np.int64(0))
        json.dumps(proof, allow_nan=False)
        self.assertTrue(proof["verified"])
        self.assertEqual(proof["subsets"], 2)
        self.assertEqual(proof["inequalities"], 4)
        self.assertGreater(proof["min_clearance"], 0)
        self.assertEqual(w[0], Fraction(1, 3))

    def test_non_strict_zero_bound(self):
        proof = prove_invisible([[1]], [-2], 0)
        self.assertEqual(proof["min_clearance"], 0)
        self.assertEqual(proof["subsets"], 1)

    def test_must_cover_zeroed_as_well_as_original(self):
        # The original row is always inactive. Zeroing w[0] activates it.
        with self.assertRaisesRegex(ValueError, "exact coefficient"):
            prove_invisible([[1], [1]], [-2, 1], 0)

    def test_cannot_drop_empty_positive_subset(self):
        # Treating the second positive-weight term as linear hides w[0].
        with self.assertRaisesRegex(ValueError, "exact coefficient"):
            prove_invisible([[1], [-1]], [1, 2], 0)

    def test_float_underflow_cannot_certify_visible_term(self):
        tiny = Fraction(1, 2**1200)
        self.assertEqual(float(tiny), 0.0)
        with self.assertRaisesRegex(ValueError, "exact coefficient"):
            prove_invisible([[1]], [tiny], 0)

    def test_reject_out_of_range_witnesses(self):
        for theta, scaled_mu in [(2., 0.), (-1., 0.), (0., -5.)]:
            with self.subTest(theta=theta, scaled_mu=scaled_mu):
                result = np.array([[theta, scaled_mu]]), 1
                with patch("recursive_relu_bound._search", return_value=result):
                    with self.assertRaisesRegex(ValueError, "multiplier bounds"):
                        prove_invisible([[1], [1]], [1, -1], 0)

    def test_bad_shape_index_or_subset_count(self):
        for args in [([[1]], [1, 2], 0), ([[1]], [1], -1),
                     (np.eye(14), np.ones(14), 0)]:
            with self.assertRaises(ValueError):
                prove_invisible(*args)


if __name__ == "__main__":
    unittest.main()
