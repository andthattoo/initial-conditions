"""Offline tests for the independent, paired comparison."""
import unittest

import numpy as np

from bindings import make_bindings
from fresh_bindings import fresh_bindings
from test_bindings import FakeWords


class FreshBindingsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = make_bindings(FakeWords(), counts=(12, 8, 24))

    def test_novel_addresses_and_matches(self):
        d = fresh_bindings(self.original, groups=24)
        old = self.original["ids"]
        novel = set(map(tuple, d["ids"][::2, -2:]))
        self.assertEqual(len(novel), 48)
        self.assertTrue(novel.isdisjoint(zip(old[:, :-1].ravel(), old[:, 1:].ravel())))
        reserved = novel | set(map(tuple, old[:, -2:]))
        np.testing.assert_array_equal(d["alphabet"], self.original["alphabet"])
        self.assertTrue(np.isin(d["ids"], d["alphabet"]).all())
        self.assertTrue((d["split"] == "test").all())
        for x, (a, b) in zip(d["ids"], d["positions"]):
            hits = [i for i, p in enumerate(zip(x, x[1:])) if p in reserved]
            self.assertEqual(hits, sorted([a-2, b-2, 126]))
        self.assertEqual(d["hard"].mean(), .5)
        self.assertEqual(set((128-d["positions"]).ravel()), {28,40,52,76,88,100})
        for i in range(0, len(d["ids"]), 4):
            x = d["ids"][i:i+4]
            a, b = d["positions"][i]
            np.testing.assert_array_equal(np.flatnonzero(x[0]!=x[1]), [a])
            np.testing.assert_array_equal(np.flatnonzero(x[2]!=x[3]), [a])
            self.assertEqual(d["target"][i:i+4].tolist(),
                             [x[0,a], x[1,a], x[2,b], x[3,b]])

    def test_deterministic(self):
        x = fresh_bindings(self.original, groups=4)
        y = fresh_bindings(self.original, groups=4)
        for k in x:
            np.testing.assert_array_equal(x[k], y[k])
        with self.assertRaises(ValueError):
            fresh_bindings(self.original, groups=0)


if __name__ == "__main__":
    unittest.main()
