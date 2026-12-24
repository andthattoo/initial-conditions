"""Exact contracts for Experiment 15's autonomous multiply-accumulate ring."""
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

from exact_ring import EXAMPLES, Ring, certify, extract, replay, tick


class ExactRingTests(unittest.TestCase):
    def test_one_tick_accesses_local_head_and_left_neighbor(self):
        tape = ((1, 2, 3), (10, 20, 30), (100, 200, 300))
        state = tick((5, 6, 7), (0, -1, 1), tape)
        self.assertEqual(state, ((7, 5, 6), (5, 59, 701),
                                 ((2, 3, 1), (20, 30, 10), (200, 300, 100))))
        state = tick(*tick(*state))
        self.assertEqual(state[0], (5, 6, 7))
        self.assertEqual(state[2], tape)

    def test_tape_layout_and_multiplication_order(self):
        first = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        ring = extract([first])
        self.assertEqual(ring.tape, ((1, 3, 2), (5, 4, 6), (9, 8, 7)))
        second = [[0, 0, 1], [1, 0, 0], [0, -1, 0]]
        self.assertEqual(extract([first, second]).run([1, 2, -1]), (14, 2, -8))

    def test_real_arithmetic_differs_from_rounded_intermediates(self):
        tiny = 2.0**-54
        w = np.array([[[1., 0.], [tiny, 1.]], [[1., 1.], [0., 1.]]])
        self.assertEqual((w[1] @ w[0])[0, 0], 1.)
        self.assertEqual(extract(w).run([1, 0])[0], 1 + Fraction(1, 2**54))

    def test_signed_inputs_fractional_inputs_and_repeated_calls(self):
        ring = extract([[[-.5, 1.25], [2., .5]]])
        self.assertEqual(ring.denominator_exponent, 2)
        self.assertEqual(ring.run([Fraction(1, 3), -1]), (Fraction(-17, 12), Fraction(1, 6)))
        self.assertEqual(ring.run(np.array([2**61, 4], dtype=np.int64)), (5 - 2**60, 2**62 + 2))
        self.assertEqual(ring.run([0.5, 1.]), (1, Fraction(3, 2)))

    def test_canonical_reduction_zero_and_scalar(self):
        self.assertEqual(extract([[[.25]], [[6.]]]), Ring(((3,),), 1))
        self.assertEqual(extract([[[0.]], [[.5]]]), Ring(((0,),), 0))
        self.assertEqual(extract([[[.5]], [[8.]]]).run([-3]), (-12,))

    def test_reloaded_program_and_independent_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            layers = np.random.default_rng(42).standard_normal((4, 5, 5))
            result = certify(layers, Path(tmp))
            path = Path(tmp) / "exact_ring.json"
            self.assertTrue(result["verified"])
            self.assertEqual(result["basis_coefficients"], 25)
            self.assertEqual(result["basis_mismatches"], 0)
            self.assertEqual(result["example_values"], EXAMPLES * 5)
            self.assertEqual(result["example_mismatches"], 0)
            self.assertEqual(result["file_bytes"], path.stat().st_size)
            self.assertGreater(result["max_numerator_bits"], 64)
            self.assertIsInstance(json.loads(path.read_text())["tape_hex"][0][0], str)
            x = [1, 2, 3, 4, 5]
            expected = extract(layers).run(x)
            layers[:] = 0
            self.assertEqual(replay(path, x), expected)

    def test_reject_invalid_coefficients_shapes_and_input(self):
        for bad in ([], np.eye(2), np.ones((3, 1, 2)), [[[float("nan")]]], [[[np.inf]]]):
            with self.assertRaises(ValueError):
                extract(bad)
        with self.assertRaises(ValueError):
            Ring(((1,), (2,)), 0)
        with self.assertRaises(ValueError):
            Ring(((1,),), -1)
        with self.assertRaises(ValueError):
            extract([np.eye(3)]).run([1, 2])


if __name__ == "__main__":
    unittest.main()
