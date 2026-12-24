"""Locality, arithmetic and export contracts for the exact ReLU ring."""
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

from exact_relu_ring import ExactProgram


class ExactReLURingTests(unittest.TestCase):
    def test_tape_layout_and_neighbor_shift(self):
        a = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        p = ExactProgram.from_maps(a, np.eye(3))
        self.assertEqual(p.first, ((1, 3, 2), (5, 4, 6), (9, 8, 7)))
        s = p.tick(p.start([3, -2, 7]))
        self.assertEqual(s.travel, (7, 3, -2))
        self.assertEqual(s.accumulator, (3, -10, 63))
        s = p.tick(s)
        self.assertEqual(s.travel, (-2, 7, 3))
        self.assertEqual(s.accumulator, (24, 2, 47))

    def test_causal_light_cone_and_stage_boundary(self):
        n = 7
        p = ExactProgram.from_maps(np.ones((n, n)), -np.eye(n))
        s = p.start([0, 0, 0, 0, 0, 0, 1])
        for t in range(n):
            self.assertEqual(s.phase, t)
            self.assertEqual(s.travel, tuple(int(i == (n - 1 + t) % n) for i in range(n)))
            self.assertEqual(s.accumulator, tuple(int((i + 1) % n < t) for i in range(n)))
            s = p.tick(s)
        self.assertEqual(s.travel, (1,) * n)
        self.assertEqual(s.accumulator, (0,) * n)
        self.assertEqual(s.phase, n)
        for _ in range(n):
            s = p.tick(s)
        self.assertEqual(s, p.start([-1] * n))

    def test_exact_fractions_stage_signs_and_multiple_periods(self):
        f = Fraction
        p = ExactProgram.from_maps([[f(1, 7), -2], [f(2, 3), 1]],
                                   [[3, -f(2, 9)], [f(1, 5), f(3, 2)]])
        s = p.start([f(1, 2), f(2, 3)])
        at_gate = p.tick(p.tick(s))
        self.assertEqual(at_gate.travel, (0, 1))
        self.assertEqual(at_gate.accumulator, (0, 0))
        self.assertEqual(p.ticks, 4)
        after = p.tick(p.tick(at_gate))
        self.assertEqual(after, p.start([f(-2, 9), f(3, 2)]))
        for _ in range(p.ticks):
            after = p.tick(after)
        self.assertEqual(after.travel, p.run([f(-2, 9), f(3, 2)]))

    def test_roundtrip_no_teacher_or_dense_matrix_required(self):
        rng = np.random.default_rng(16016)
        def matrix():
            return np.array([[Fraction(int(rng.integers(-20, 20)), int(rng.integers(1, 14)))
                              for _ in range(5)] for _ in range(5)], dtype=object)
        first, second = matrix(), matrix()
        first[2, 3] = Fraction(-2**361 + 1, 2**377 + 7)
        p = ExactProgram.from_maps(first, second)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ring.json"
            p.save(path)
            loaded = ExactProgram.load(path)
        self.assertEqual(p, loaded)
        a, b = loaded.maps()
        np.testing.assert_array_equal(a, first)
        np.testing.assert_array_equal(b, second)
        x = rng.integers(-20, 21, size=(24, 5))
        ref = np.maximum(x.astype(object) @ first.T, 0) @ second.T
        first.fill(None)
        second.fill(None)
        a.fill(None)
        b.fill(None)
        actual = np.array([loaded.run(row) for row in x], dtype=object)
        np.testing.assert_array_equal(actual, ref)
        self.assertTrue(all(isinstance(v, Fraction) for v in actual.flat))

    def test_one_site_and_zero_boundary(self):
        p = ExactProgram.from_maps([[-3]], [[-2]])
        self.assertEqual(p.run([-2]), (-12,))
        self.assertEqual(p.run([0]), (0,))
        self.assertEqual(p.run([1]), (0,))
        self.assertEqual(p.run(np.array([-0.5])), (-3,))

    def test_bad_shapes(self):
        for a, b in (([], []), (np.eye(3), np.eye(2)), ([[1, 2]], [[3, 4]])):
            with self.assertRaises(ValueError):
                ExactProgram.from_maps(a, b)
        with self.assertRaises(ValueError):
            ExactProgram.from_maps(np.eye(2), np.eye(2)).run([1])


if __name__ == "__main__":
    unittest.main()
