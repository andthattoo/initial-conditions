"""Synthetic, teacher-independent tests of the fourth hidden layer audit."""
from fractions import Fraction
import json
import unittest
from unittest.mock import patch

import numpy as np

import adaptive_bound
from fourth_bound import prove_deep_dead, prove_deep_row


class FourthBoundTests(unittest.TestCase):
    def test_unrestricted_first(self):
        proof = prove_deep_row([[1]], [[1], [1]], [1, -2], [0])
        self.assertEqual(proof["method"], "unrestricted")
        self.assertEqual(prove_deep_dead([[1]], [[1]], [-1])["method"],
                         "unrestricted")

    def test_both_gate_types_are_split_and_all_leaves_covered(self):
        # x1 = x2 = relu(h1-h2). Neither gate relaxation alone proves
        # relu(x1-x2) == 0 without enforcing the missing equalities.
        b, c, w = [[1, -1], [1, -1]], [[1, -1]], [1]
        with self.assertRaises(ValueError):
            adaptive_bound.prove_dead(c, w)
        proof = prove_deep_dead(b, c, w)
        json.dumps(proof, allow_nan=False)
        self.assertTrue(proof["verified"])
        cone = proof["cones"][0]
        self.assertGreater(cone["b_splits"], 0)
        self.assertGreater(cone["c_splits"], 0)
        self.assertEqual(cone["subsets"], 1 + cone["b_splits"] + cone["c_splits"])
        self.assertEqual(cone["lp_calls"], 2 * cone["subsets"] - 1)

    def test_conditional_silence_with_live_source_and_live_target(self):
        # x=(u,u,v). The two C gates are opposite, so changing the first
        # weight from negative to zero cannot affect y=relu(v-u).
        b = [[1, 0], [1, 0], [0, 1]]
        c, w = [[1, 0, -1], [0, -1, 1]], [-1, 1]
        with self.assertRaises(ValueError):
            adaptive_bound.prove_row(c, w, [0])
        proof = prove_deep_row(b, c, w, [np.int64(0)])
        self.assertEqual(proof["method"], "deep")
        self.assertEqual(proof["cones"][0]["row"], "replacement")
        with self.assertRaises(ValueError):
            prove_deep_dead(b, c, w)
        with self.assertRaises(ValueError):
            prove_deep_row(b, c, w, [0], [1])

    def test_dead_source_is_safe_even_with_active_output(self):
        b = [[1], [1]]
        c = [[1, -1], [1, 0]]
        proof = prove_deep_row(b, c, [1, 1], [0])
        self.assertEqual(proof["inactive_sources"], [0])
        self.assertEqual(proof["cones"][0]["method"], "source_dead")

    def test_zero_margin_and_non_dyadic_multiplier(self):
        b = [[1, 0], [0, 1], [1, 0]]
        c = [[1, -1, 0], [0, -3, 3]]
        proof = prove_deep_dead(b, c, [1, -1])
        self.assertEqual(proof["method"], "deep")
        self.assertEqual(proof["min_clearance"], 0)

    def test_rounding_cannot_conceal_positive_residual(self):
        delta = Fraction(1, 2**1200)
        b, c = [[1], [1]], np.eye(2)
        self.assertTrue(prove_deep_dead(b, c, [1, -1])["verified"])
        with self.assertRaises(ValueError):
            prove_deep_dead(b, c, [1, -1 + delta])

    def test_missing_entries_checked_jointly(self):
        b, c = [[1], [1], [1]], np.eye(3)
        w = [-1, -1, 1]
        for j in [0, 1]:
            self.assertTrue(prove_deep_row(b, c, w, [j])["verified"])
        with self.assertRaises(ValueError):
            prove_deep_row(b, c, w, [0, 1])
        proof = prove_deep_row(b, c, w, [1, 0], [1, -2])
        self.assertEqual({q["row"] for q in proof["cones"]},
                         {"teacher", "replacement"})

    def test_unfinished_search_cannot_report_success(self):
        with patch("fourth_bound._MAX_NODES", 2):
            with self.assertRaisesRegex(ValueError, "budget"):
                prove_deep_dead([[1, -1], [1, -1]], [[1, -1]], [1])

    def test_validation(self):
        with self.assertRaises(ValueError):
            prove_deep_dead([[1]], [[1, 1]], [1])
        for missing in [[0, 0], [-1], [1]]:
            with self.assertRaises(ValueError):
                prove_deep_row([[1]], [[1]], [1], missing)
        with self.assertRaises(ValueError):
            prove_deep_row([[1]], [[1]], [1], [0], [])


if __name__ == "__main__":
    unittest.main()
