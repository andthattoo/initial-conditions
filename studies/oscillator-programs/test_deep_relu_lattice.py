"""Execution tests for Experiment 17, independent of teacher observations."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import tempfile
import unittest

import numpy as np

from deep_relu_lattice import ExactProgram, compile_turns, run
from linear_lattice import Program


def reference(maps, x, gates=(True, True)):
    for i, m in enumerate(maps):
        x = x @ m.T
        if i < 2 and gates[i]:
            x = np.maximum(0, x)
    return x


class DeepLatticeTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(17047)

    def test_exact_arbitrary_rationals_and_export(self):
        n = 5
        raw = self.rng.integers(-20, 20, size=(3, n, n)).astype(object)
        maps = [m * F(1, k) for m, k in zip(raw, (7, 11, 3))]
        maps[1][2, 1] = F(2**400 + 1, 2**413 - 1)
        p = ExactProgram.from_maps(*maps)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "program.json"
            p.save(file)
            loaded = ExactProgram.load(file)
        self.assertEqual(p, loaded)
        self.assertEqual(loaded.ticks, 3*n)
        np.testing.assert_array_equal(loaded.maps(), maps)
        for x in self.rng.integers(-14, 14, size=(9, n)).astype(object) * F(1, 13):
            expected = reference(maps, x)
            y = loaded.run(x)
            self.assertTrue(all(isinstance(v, F) for v in y))
            np.testing.assert_array_equal(y, expected)

    def test_neighbor_shift_both_gates_and_wrap(self):
        n = 4
        a = np.arange(-8, 8).reshape(n, n)
        b = np.diag([1, 0, -2, 3])
        c = -np.eye(n)
        p = ExactProgram.from_maps(a, b, c)
        s = p.start([0, 0, 0, 1])
        for t in range(n):
            self.assertEqual(s.signal, tuple(int(i == (3+t) % n) for i in range(n)))
            self.assertEqual(s.accumulator, tuple(int(a[i, 3]) if (i-3) % n < t else 0
                                                  for i in range(n)))
            s = p.tick(s)
        self.assertEqual(s.signal, (0, 0, 3, 7))
        self.assertEqual(s.accumulator, (0,) * n)
        for _ in range(n):
            s = p.tick(s)
        self.assertEqual(s.signal, (0, 0, 0, 21))
        for _ in range(n):
            s = p.tick(s)
        self.assertEqual(s.signal, (0, 0, 0, -21))
        self.assertEqual(s.phase, 0)

    def test_fraction_registers_at_boundaries(self):
        maps = [np.array([[F(1, 3), F(1, 4)], [F(2, 5), F(-1, 7)]], dtype=object)] * 3
        p = ExactProgram.from_maps(*maps)
        y = np.array([F(3, 8), F(1, 17)], dtype=object)
        state = p.start(y)
        for i in range(3):
            y = maps[i] @ y
            if i < 2:
                y = np.maximum(y, 0)
            state = p.tick(p.tick(state))
            np.testing.assert_array_equal(state.signal, y)

    def test_single_site(self):
        maps = ([[2]], [[3]], [[-7]])
        p = ExactProgram.from_maps(*maps)
        self.assertEqual(p.run([F(1, 2)]), (-21,))
        self.assertEqual(p.run([-1]), (0,))
        q = compile_turns(*maps)
        np.testing.assert_allclose(run(q, [[.5], [-1.]]), [[-21], [0]])

    def test_turn_mesh_gate_ablations_export_and_precision(self):
        maps = self.rng.standard_normal((3, 7, 7))
        x = self.rng.standard_normal((20, 7))
        saved = x.copy()
        p = compile_turns(*maps)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "p.npz"
            p.save(file)
            p = Program.load(file)
        self.assertEqual(p.scalars, maps.size)
        for gates in product((False, True), repeat=2):
            expected = reference(maps, x, gates)
            np.testing.assert_allclose(run(p, x, gates=gates), expected, atol=1e-12)
            y = run(p, x, np.float32, gates)
            self.assertEqual(y.dtype, np.float32)
            np.testing.assert_allclose(y, expected, atol=4e-5, rtol=2e-5)
        np.testing.assert_array_equal(x, saved)

    def test_invalid_shapes(self):
        a = np.eye(2)
        with self.assertRaises(ValueError):
            ExactProgram.from_maps(a, a, np.eye(3))
        with self.assertRaises(ValueError):
            ExactProgram.from_maps(a, np.zeros((2, 3)), a)
        with self.assertRaises(ValueError):
            ExactProgram.from_maps(a, a, a).run([1])
        for x, gates in [([1], (True, True)), ([1, 2], (True,))]:
            with self.assertRaises(ValueError):
                run(compile_turns(a, a, a), x, gates=gates)


if __name__ == "__main__":
    unittest.main()
