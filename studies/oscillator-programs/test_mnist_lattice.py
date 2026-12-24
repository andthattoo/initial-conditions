"""Synthetic ring tests. Use --benchmark for 10,000 full-size random inputs."""
from fractions import Fraction as F
from pathlib import Path
import sys
import tempfile
from time import perf_counter
import unittest

import numpy as np

from mnist_lattice import ExactProgram, Program, compile_turns, run


def reference(maps, x):
    for matrix in maps[:-1]:
        x = np.maximum(x @ matrix.T, 0)
    return x @ maps[-1].T


def fixture(count):
    rng = np.random.default_rng(21021)
    dims = [784, 32, 32, 32, 32, 10]
    weights = [rng.standard_normal((m, d)) / np.sqrt(d)
               for d, m in zip(dims, dims[1:])]
    pixels = rng.integers(0, 256, (count, dims[0]), dtype=np.uint8)
    return weights, pixels


class StreamedRingTests(unittest.TestCase):
    def test_partial_block_and_gate_order(self):
        # Positive contributions in the first block cancel against a
        # negative contribution in the last. Only then may the gate act.
        maps = [np.array([[1, 0, -1], [0, 2, 0]]), np.array([[1, -2]])]
        p = ExactProgram.from_maps(*maps)
        x = np.array([2, 1, 5])
        self.assertEqual(p.ticks, 6)
        self.assertEqual(p.run(x), (F(-4),))
        np.testing.assert_allclose(run(compile_turns(*maps), x), [-4])

    def test_rational_roundtrip_signed_limbs_and_tile_boundaries(self):
        rng = np.random.default_rng(21022)
        dims = [10, 4, 4, 4, 4, 3]
        maps = [rng.integers(-15, 16, (m, d)).astype(object) * F(1, p)
                for d, m, p in zip(dims, dims[1:], [3, 5, 7, 11, 13])]
        maps[0][0, 0] = F(2**210 + 1, 2**145 + 3)
        maps[0][1, 9] = F(-2**180 + 1, 19)
        maps[-1][-1] = 0
        p = ExactProgram.from_maps(*maps)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ring.json"
            p.save(path)
            q = ExactProgram.load(path)
        self.assertEqual(p, q)
        for expected, recovered in zip(maps, q.maps(), strict=True):
            np.testing.assert_array_equal(expected, recovered)
        x = rng.integers(-255, 256, (2051, 10), dtype=np.int16)
        saved = x.copy()
        scores, den = q.test_batch(x)
        self.assertIsInstance(den, int)
        self.assertGreater(den, 0)
        self.assertTrue(all(type(v) is int for v in scores.flat))
        np.testing.assert_array_equal(scores, reference(maps, x.astype(object)) * den)
        for i in [0, 1023, 1024, 2048, 2050]:
            self.assertEqual(q.run(x[i]), tuple(F(v, den) for v in scores[i]))
        np.testing.assert_array_equal(saved, x)

    def test_largest_integer_pixels_and_non_dyadic_inputs(self):
        maps = [np.array([[1, -1], [-1, 1]]), np.array([[-2, 3]])]
        p = ExactProgram.from_maps(*maps)
        for x in [np.array([[2**64 - 1, 1]], dtype=np.uint64),
                  np.array([[-2**63, 2**63 - 1]], dtype=np.int64)]:
            raw, den = p.test_batch(x)
            self.assertEqual(p.run(x[0]), tuple(F(v, den) for v in raw[0]))
        self.assertEqual(p.run([F(1, 3), F(6, 7)]), (3 * (F(6, 7) - F(1, 3)),))

    def test_oscillator_rectangles_singular_maps_and_reloads(self):
        rng = np.random.default_rng(21023)
        for d, n, m in [(1, 1, 1), (10, 4, 3), (3, 7, 2), (13, 6, 1), (8, 4, 4)]:
            with self.subTest(d=d, n=n, m=m):
                maps = [rng.normal(size=(n, d)), rng.normal(size=(n, n)),
                        rng.normal(size=(m, n))]
                maps[0][-1] = maps[0][0]
                maps[-1][:, -1] = 0
                p = compile_turns(*maps)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "turns.npz"
                    p.save(path)
                    q = Program.load(path)
                self.assertEqual(q.scalars, sum(a.size for a in maps))
                x = rng.normal(size=(3, 350, d))
                saved = x.copy()
                y = reference(maps, x)
                np.testing.assert_allclose(run(q, x), y, atol=1e-12)
                fp32 = run(q, x, np.float32)
                self.assertEqual(fp32.dtype, np.float32)
                np.testing.assert_allclose(fp32, y, atol=4e-5, rtol=2e-5)
                np.testing.assert_array_equal(saved, x)

    def test_full_size_ticks_storage_and_raw_pixel_scaling(self):
        maps, pixels = fixture(4)
        exact = ExactProgram.from_maps(*maps)
        oscillator = compile_turns(*maps)
        self.assertEqual((exact.width, exact.ticks), (32, 928))
        self.assertEqual((oscillator.width, oscillator.period), (32, 3455))
        stored = sum(len(row) for tape in exact.tapes for row in tape)
        self.assertEqual(stored, 28480)
        self.assertEqual(oscillator.scalars, stored)
        raw, den = exact.test_batch(pixels)
        for x, y in zip(pixels, raw):
            self.assertEqual(exact.run(x / 256), tuple(F(v, den * 256) for v in y))
        np.testing.assert_allclose(run(oscillator, pixels / 256),
                                   reference(maps, pixels / 256), atol=1e-13)

    def test_invalid_shapes_and_dtypes(self):
        a = np.eye(3)
        for maps in [(), (a,), (a, np.eye(2)), (a, np.zeros((4, 3))),
                     (a, np.zeros((2, 3)), np.zeros((1, 2)))]:
            for compile_program in (ExactProgram.from_maps, compile_turns):
                with self.assertRaises(ValueError):
                    compile_program(*maps)
        with self.assertRaises(ValueError):
            ExactProgram.from_maps(a, a).test_batch(a)
        with self.assertRaises(ValueError):
            ExactProgram.from_maps(a, a).run([1])
        with self.assertRaises(TypeError):
            run(compile_turns(a, a), a, np.float16)


def benchmark():
    maps, x = fixture(10_000)
    p = ExactProgram.from_maps(*maps)
    q = compile_turns(*maps)
    dense = reference(maps, x)
    start = perf_counter()
    raw, den = p.test_batch(x)
    elapsed = perf_counter() - start
    for i in [0, 1023, 1024, 9999]:
        if p.run(x[i]) != tuple(F(v, den) for v in raw[i]):
            raise AssertionError("Batch and scalar ring disagree")
    print("Synthetic integer ring", elapsed, "seconds",
          "max difference vs dense float64", abs((raw / den).astype(float) - dense).max())
    for dtype in (np.float64, np.float32):
        start = perf_counter()
        measured = run(q, x, dtype)
        elapsed = perf_counter() - start
        print("Synthetic oscillator", dtype.__name__, elapsed, "seconds",
              "relative error", np.linalg.norm(dense - measured) / np.linalg.norm(dense),
              "argmax differences", np.count_nonzero(dense.argmax(1) != measured.argmax(1)))


if __name__ == "__main__":
    if sys.argv[1:] == ["--benchmark"]:
        benchmark()
    else:
        unittest.main()
