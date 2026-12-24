"""Synthetic exact tests independent of all trained teachers."""
from fractions import Fraction as F
import json
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_bound import prove_dead, prove_row


class AdaptiveBoundsTests(unittest.TestCase):
    def test_only_active_source_cone_needs_to_be_silent(self):
        # With h=(u,v) and v>=u the second term is off and v-u <= 2v.
        # At h=(1,0) the output is 3, unaffected by the first coefficient.
        b = [[-1, 1], [3, -4], [0, 1]]
        w = [1, 1, -2]
        result = prove_row(b, w, [np.int64(0)])
        self.assertEqual(result["subsets"], 2)
        self.assertEqual(result["inequalities"], 4)
        self.assertEqual(result["cones"][0]["row"], "teacher")
        json.dumps(result, allow_nan=False)
        with self.assertRaises(ValueError):
            prove_dead(b, w)

    def test_tied_constraints_require_exact_non_dyadic_lp_vertex(self):
        # The positive row is 1/3 of the second plus 1/7 of the third.
        # All rows sum to zero, forcing every coordinate bound to be tight.
        b = [[F(1, 3), -F(4, 21), -F(1, 7)], [1, -1, 0], [0, 1, -1]]
        proof = prove_dead(b, [1, -1, -1])
        self.assertEqual(proof["min_clearance"], 0)
        self.assertGreater(proof["lp_calls"], 0)
        self.assertTrue(proof["verified"])

    def test_negative_source_zero_fill_fails_but_more_negative_works(self):
        b = [[1], [4]]
        w = [-5, 1]
        with self.assertRaises(ValueError):
            prove_row(b, w, [0])
        result = prove_row(b, w, [0], replacements=[-8])
        self.assertEqual(result["cones"][0]["row"], "teacher")
        result = prove_row(b, w, [0], replacements=[-4])
        self.assertEqual(result["cones"][0]["row"], "replacement")

    def test_joint_deletion_must_be_checked_together(self):
        b, w = [[1], [1], [1]], [-1, -1, 1]
        for j in [0, 1]:
            self.assertTrue(prove_row(b, w, [j])["verified"])
        with self.assertRaises(ValueError):
            prove_row(b, w, [0, 1])

    def test_incomparable_rows_and_index_order(self):
        b, w = [[1], [2], [1]], [-10, 1, 1]
        proof = prove_row(b, w, [2, 1], replacements=[13, -2])
        self.assertEqual(len(proof["cones"]), 4)
        self.assertEqual({c["row"] for c in proof["cones"]},
                         {"teacher", "replacement"})
        with self.assertRaises(ValueError):
            prove_row(b, w, [1, 2], replacements=[13, -2])

    def test_tiny_positive_residual_is_rejected(self):
        # Binary64 subtraction loses the residual, integer checking retains it.
        delta = F(1, 2**1200)
        self.assertEqual(float(-1 + delta), -1.0)
        with self.assertRaises(ValueError):
            prove_dead([[1], [1]], [1, -1 + delta])

    def test_numpy_numerators_cannot_overflow_in_rational_product(self):
        x = F(np.int64(2**40))
        with self.assertRaises(ValueError):
            prove_dead([[x]], [x])

    def test_structural_zeros_and_identical_rows(self):
        b = [[-1, 0], [1, 2]]
        proof = prove_row(b, [1, 2], [0, 1], replacements=[100, 2])
        self.assertEqual(proof["inactive_sources"], [0])
        self.assertEqual(proof["changed"], [0])
        self.assertEqual(prove_row(b, [1, 2], [])["cones"], [])
        self.assertEqual(prove_dead([[1]], [0])["min_clearance"], 0)

    def test_tail_envelope(self):
        with patch("adaptive_bound._MAX_BITS", 1):
            proof = prove_dead([[1], [1], [1]], [1, 1, -3])
            self.assertEqual(proof["cones"][0]["relaxed_positive_terms"], 1)
            self.assertEqual(proof["subsets"], 2)

    def test_input_validation(self):
        for missing in [[0, 0], [-1], [1]]:
            with self.assertRaises(ValueError):
                prove_row([[1]], [1], missing)
        with self.assertRaises(ValueError):
            prove_row([[1]], [1], [0], replacements=[])
        with self.assertRaises(ValueError):
            prove_dead([[1]], [1, 2])


if __name__ == "__main__":
    unittest.main()
