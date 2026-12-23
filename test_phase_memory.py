"""Tests for the deployed recurrence, its interventions and controls."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from bindings import make_bindings
from memory_load import load_cases
from phase_memory import (Law, Memory, apply_readout, codes, decode, dictionary,
                          direct, fit_readout, stream, terminal, tokenize)
from test_bindings import FakeWords


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.table = self.rng.normal(size=(20,4,8)).astype(np.float32)
        self.code = codes(self.table, 32, 123)
        self.law = Law(16, 2*np.pi/160, .0015, .999)

    def test_explicit_matches_kernel_all_sequence_lengths(self):
        for size in (3, 6, 32, 128):
            x = self.rng.integers(20, size=(5,size))
            np.testing.assert_allclose(stream(x, self.code, self.law),
                                       terminal(x, self.code, self.law), atol=1e-5)
        with self.assertRaises(ValueError):
            Law(8, .2, .55)

    def test_one_site_phase_and_edit(self):
        x = np.array([[1, 2, 3, 4, 5, 6, 1, 2]])
        original = x.copy()
        law = Law(32, .04, 0., .999)
        z = stream(x, self.code, law)
        r = decode(x, z, self.code, law)
        self.assertEqual(r["first"][0], 3)
        self.assertAlmostEqual(r["age"][0], 5., places=4)
        ze = stream(x, self.code, law, edit=(np.array([2]), np.array([14])))
        re = decode(x, ze, self.code, law)
        self.assertEqual(re["first"][0], 14)
        np.testing.assert_array_equal(original, x)
        # Replacing a different impulse must have zero effect without coupling.
        zo = stream(x, self.code, law, edit=(np.array([4]), np.array([14])))
        np.testing.assert_array_equal(z, zo)

    def test_singular_static_readout_and_serialization(self):
        x = self.rng.integers(20, size=(1536,12))
        law = Law(16, 0, 0)
        read = decode(x, terminal(x, self.code, law), self.code, law)
        y = 2*self.table[read["first"]] + 1.5*self.table[x[:,0]] - .7
        g,b = fit_readout(x, read, self.table, y)
        self.assertLess(float(np.max(abs(b))), 5.)
        out = apply_readout(x, read, self.table, g, b)
        np.testing.assert_allclose(out, y, atol=1e-5)
        mem = Memory(np.arange(20)*2, self.code[:,:,:16], law, self.table, g, b)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"test.npz"
            mem.save(p)
            mem2 = Memory.load(p)
            ids, writes, _ = mem2.predict(2*x[:16])
            np.testing.assert_array_equal(ids, 2*read["first"][:16])
            np.testing.assert_allclose(writes, y[:16], atol=1e-5)
            with self.assertRaises(ValueError):
                mem2.predict(2*x[:16]+1)

    def test_dictionary_pooling(self):
        x = self.rng.integers(20, size=(130, 16))
        v = self.rng.normal(size=(130, 4, 16, 8)).astype(np.float16)
        pooled = dictionary(x, v, 20)
        ref = np.stack([v[:,:,1:].transpose(0,2,1,3)[x[:,1:]==k].astype(float).mean(0)
                        for k in range(20)])
        np.testing.assert_allclose(pooled, ref-ref.mean(0), atol=1e-6)

    def test_extra_competitors_keep_both_queries_exact(self):
        data = make_bindings(FakeWords(), counts=(8, 8, 24))
        for count in (0, 2, 4, 8):
            subset = load_cases(data, count, 10)
            x = tokenize(subset["ids"], data["alphabet"])
            r = direct(x)
            np.testing.assert_array_equal(data["alphabet"][r["first"]], subset["target"])
            np.testing.assert_array_equal((x[:, :-1]==x[:, -1:]).sum(1), count+2)
            self.assertTrue(((x[::2]!=x[1::2]).sum(1)==1).all())


if __name__ == "__main__":
    unittest.main()
