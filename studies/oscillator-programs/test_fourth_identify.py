"""Independent checks for the four-layer probe policy and integer solver."""
from fractions import Fraction
import unittest

import numpy as np

from deep_relu_identify import GRID, Observations
from fourth_complete import Data, deep_slice
from fourth_exact import reconstruct, solve_column
from fourth_identify import observe
from fourth_scan import Fragments, bits
from fourth_masked import impossible, select_mask, orient_masked
from fourth_teacher import api
from recursive_relu_lattice import ExactProgram


def rational(m):
    return np.array([[Fraction(int(v)) for v in row] for row in m], dtype=object)


class FourthTests(unittest.TestCase):
    def test_projective_complexity_ignores_common_factors(self):
        v = np.array([3, -5, 0], dtype=object)
        self.assertEqual(bits(v * (7 << 200)), 3)

    def test_bridge_joins_two_fragments(self):
        bank = Fragments(rational(np.eye(6)))
        f = lambda xs: np.array([Fraction(x) for x in xs], dtype=object)
        bank.merge(f([1, 2, 3, 0, 0, 0]), "a")
        bank.merge(f([0, 0, 0, -8, -10, -12]), "b")
        self.assertEqual(len(bank.rows), 2)
        bank.merge(f([0, -6, -9, -12, -15, 0]), "c")
        self.assertEqual(len(bank.rows), 1)
        np.testing.assert_array_equal(bank.rows[0], -f(range(1, 7))/6)
        self.assertEqual(set(bank.evidence[0]), {"a", "b", "c"})

    def test_one_shared_index_does_not_identify_a_plane(self):
        bank = Fragments(rational(np.eye(3)))
        bank.merge(rational([[1, 2, 0]])[0], "a")
        bank.merge(rational([[0, 2, 3]])[0], "b")
        self.assertEqual(len(bank.rows), 2)

    def test_fraction_free_solve_with_pivot(self):
        m = np.array([[0, 3], [2, 5]], dtype=object)
        y = np.array([1, 0], dtype=object)
        np.testing.assert_array_equal(solve_column(m, y), [Fraction(-5, 6), Fraction(1, 3)])
        with self.assertRaises(ArithmeticError):
            solve_column(np.ones_like(m), y)

    def test_exact_equations_with_positive_rescaling(self):
        weights = np.array([[[1, 0], [1, 1]], [[2, -1], [1, 2]], [[1, 1], [0, 2]],
                            [[1, 3], [3, -1]], [[2, -1], [-1, 1]]], dtype=float)
        q = Observations("exact", 2, api(weights, "exact"))
        a, b, c, d, e = (rational(w) for w in weights)
        # Recovered G is normalized differently from B @ A.
        u = rational([[2, 0], [0, 3]])
        g = u @ b @ a
        c = c / np.array([2, 3], dtype=object)
        samples = []
        for x in np.array([[3., 1.], [4., 1.], [3., 2.], [2., 1.]]):
            samples.append((x, q(x)))
        data = Data(q, a, g, c, e, samples)
        data.measure("test")
        recovered = reconstruct(a, g, c, e, data)
        np.testing.assert_array_equal(recovered[1], u @ b)
        np.testing.assert_array_equal(recovered[3], d)
        ring = ExactProgram.from_maps(*recovered)
        for x in [[-2, 3], [1, -3], [0, 0], [13, 7]]:
            y = q(np.array(x, dtype=float))
            self.assertEqual(ring.run(x), tuple(Fraction(t, q.scale) for t in y))

    def test_mixed_integer_slice(self):
        b = np.eye(3)
        c = np.array([[1., 0., 0.], [0., 1., -1.], [0., -1., 1.]])
        h = deep_slice(b, c, np.array([0., 1., -1.]), 0, .1)
        self.assertAlmostEqual(h.sum(), 1.)
        self.assertAlmostEqual((c @ np.maximum(b @ h, 0))[0], .1)
        self.assertGreater(h[1], .899)

    def test_contradictory_gates_have_a_strict_obstruction(self):
        eye = rational(np.eye(2))
        g = rational([[1, -3], [-3, 1]])
        certificate = impossible(eye, g)
        self.assertGreater(certificate["clearance"], 0)
        self.assertEqual(int(select_mask(g.astype(float)).sum()), 1)
        self.assertIsNone(impossible(eye, eye))

    def test_masked_orientation(self):
        a = np.eye(4)
        g = np.diag([1., 1., 1., -1.])
        c = np.array([[1., 1., 2., 3.], [-1., -2., -1., 4.],
                      [-2., -1., -3., 1.], [1., -1., -1., 2.]])
        q = Observations("exact", 4, api(np.stack([a, g, c, a, a]), "exact"))
        bank = Fragments(rational(g))
        signs = np.array([1, -1, 1, -1])
        bank.rows = signs[:, None] * c
        np.testing.assert_array_equal(orient_masked(q, bank, g, np.ones(4)), signs)

    def test_rounded_oracle_refused(self):
        with self.assertRaisesRegex(ValueError, "exact"):
            observe(Observations("float64", 32))


if __name__ == "__main__":
    unittest.main()
