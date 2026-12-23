"""Experiment 04 holdout and paired edit checks."""
import unittest

import numpy as np

from bindings import make_bindings
from fresh_bindings import fresh_bindings
from law_probes import new_probes
from test_bindings import FakeWords


class LawProbesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = make_bindings(FakeWords(), counts=(8, 8, 16))
        cls.fresh = fresh_bindings(cls.original, groups=16)

    def test_isolation_and_schedule(self):
        d = new_probes(self.original, self.fresh, groups=24)
        prior = {tuple(x[-2:]) for old in (self.original, self.fresh) for x in old["ids"]}
        cues = set(map(tuple, d["ids"][:, -2:]))
        self.assertEqual(len(cues), 48)
        self.assertTrue(cues.isdisjoint(prior))
        reserved = prior | cues
        self.assertEqual(d["ids"].shape, (96,128))
        self.assertEqual(set(d), set(self.fresh))
        self.assertEqual(d["hard"].mean(), .5)
        self.assertEqual(set((128-d["positions"]).ravel()), {28,40,52,76,88,100})
        for x, (a,b) in zip(d["ids"], d["positions"]):
            hits = [i for i, pair in enumerate(zip(x, x[1:])) if pair in reserved]
            self.assertEqual(hits, sorted([a-2, b-2, 126]))
        for i in range(0,len(d["ids"]),4):
            x = d["ids"][i:i+4]
            a,b = d["positions"][i]
            np.testing.assert_array_equal(np.flatnonzero(x[0]!=x[1]), [a])
            np.testing.assert_array_equal(np.flatnonzero(x[2]!=x[3]), [a])
            np.testing.assert_array_equal(d["target"][i:i+4], [x[0,a],x[1,a],x[2,b],x[3,b]])

    def test_repeatable_and_same_alphabet(self):
        a = new_probes(self.original, self.fresh, 4)
        b = new_probes(self.original, self.fresh, 4)
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])
        different = dict(self.fresh, alphabet=self.fresh["alphabet"][::-1])
        with self.assertRaises(ValueError):
            new_probes(self.original, different, 4)


if __name__ == "__main__":
    unittest.main()
