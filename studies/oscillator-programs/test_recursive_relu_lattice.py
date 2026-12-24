"""Experiment 18 runtime tests independent of the teacher and identification code."""
from fractions import Fraction as F
from itertools import product
from math import gcd
from pathlib import Path
import tempfile
import unittest

import numpy as np

from linear_lattice import Program
from recursive_relu_lattice import ExactProgram, compile_turns, run


def reference(maps, x, gates=None):
    if gates is None:
        gates = (True,) * (len(maps)-1)
    for k, w in enumerate(maps):
        x = x @ w.T
        if k < len(gates) and gates[k]:
            x = np.maximum(0, x)
    return x


class RecursiveLatticeTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(18021)

    def test_exact_many_depths_and_denominators(self):
        for depth in (1, 2, 3, 4, 7):
            with self.subTest(depth=depth):
                n = 5
                maps = self.rng.integers(-12, 12, size=(depth, n, n)).astype(object)
                maps = maps * F(1, 13)
                maps[0][2, 0] = F(2**400 + 1, 2**413 - 1)
                maps[-1][1] = 0
                p = ExactProgram.from_maps(*maps)
                self.assertEqual(p.ticks, depth * n)
                np.testing.assert_array_equal(p.maps(), maps)
                for tape in p.tapes:
                    self.assertTrue(all(gcd(*row) in (0, 1) for row in tape))
                for x in self.rng.integers(-6, 6, size=(5, n)).astype(object) * F(1, 7):
                    y = p.run(x)
                    self.assertTrue(all(isinstance(v, F) for v in y))
                    np.testing.assert_array_equal(y, reference(maps, x))

    def test_each_gate_and_signed_output(self):
        maps = [np.diag([-1, 2, 3, 4]), np.diag([1, -3, 4, 5]),
                np.diag([1, 2, -1, 5]), -np.eye(4)]
        p = ExactProgram.from_maps(*maps)
        s = p.start([1, 1, 1, 1])
        for stage, expected in enumerate(((0, 2, 3, 4), (0, 0, 12, 20),
                                           (0, 0, 0, 100), (0, 0, 0, -100))):
            for _ in range(p.width):
                s = p.tick(s)
            self.assertEqual(s.signal, expected)
            self.assertEqual(s.accumulator, (0,) * 4)
            self.assertEqual(s.phase, ((stage + 1) * 4) % p.ticks)

    def test_cyclic_neighbor_motion_with_unequal_row_factors(self):
        n = 4
        diag = np.diag([F(1, 3), F(4, 7), F(1, 13), F(2, 5)])
        p = ExactProgram.from_maps(diag, -np.ones((n, n)))
        s = p.start([1, 2, 3, 4])
        for _ in range(n):
            s = p.tick(s)
        signal = (F(1, 3), F(8, 7), F(3, 13), F(8, 5))
        for t in range(n):
            self.assertEqual(s.signal, signal[-t:] + signal[:-t])
            s = p.tick(s)
        self.assertEqual(s.signal, (-sum(signal),) * n)

    def test_saved_tapes_reload_and_multiple_periods(self):
        maps = [self.rng.integers(-8, 9, size=(4, 4)).astype(object) * F(1, d)
                for d in (3, 7, 11, 13)]
        p = ExactProgram.from_maps(*maps)
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "p.json"
            p.save(f)
            q = ExactProgram.load(f)
        self.assertEqual(p, q)
        x = np.array([F(7, 8), F(1, 3), F(-1, 7), F(1, 29)], dtype=object)
        state = q.start(x)
        for _ in range(2):
            x = reference(maps, x)
            for _ in range(q.ticks):
                state = q.tick(state)
            np.testing.assert_array_equal(state.signal, x)

    def test_single_site_depth_one_and_four(self):
        for entries in [(-2,), (1, 2, 3, -5)]:
            maps = np.array(entries)[:, None, None]
            x = np.array([[-3.], [1.]])
            np.testing.assert_array_equal(run(compile_turns(*maps), x), reference(maps, x))
            p = ExactProgram.from_maps(*maps)
            for row, expected in zip(x, reference(maps, x)):
                np.testing.assert_array_equal(p.run(row), expected)

    def test_turn_mesh_gate_ablations_export_and_precision(self):
        maps = self.rng.standard_normal((4, 7, 7))
        x = self.rng.standard_normal((2, 10, 7))
        saved = x.copy()
        p = compile_turns(*maps)
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "p.npz"
            p.save(f)
            q = Program.load(f)
        self.assertEqual(q.scalars, maps.size)
        np.testing.assert_allclose(run(q, x), reference(maps, x), atol=1e-12)
        for gates in product((False, True), repeat=3):
            expected = reference(maps, x, gates)
            np.testing.assert_allclose(run(q, x, gates=gates), expected, atol=1e-12)
            y = run(q, x, np.float32, gates)
            self.assertEqual(y.dtype, np.float32)
            np.testing.assert_allclose(y, expected, atol=4e-5, rtol=2e-5)
        np.testing.assert_array_equal(x, saved)

    def test_invalid_shapes(self):
        a = np.eye(2)
        for maps in [(), (a, np.eye(3)), (np.zeros((2, 3)),)]:
            with self.assertRaises(ValueError):
                ExactProgram.from_maps(*maps)
            with self.assertRaises(ValueError):
                compile_turns(*maps)
        with self.assertRaises(ValueError):
            ExactProgram.from_maps(a, a).run([1])
        for x, gates in [([1], (True,)), ([1, 2], (True, True))]:
            with self.assertRaises(ValueError):
                run(compile_turns(a, a), x, gates=gates)


if __name__ == "__main__":
    unittest.main()
