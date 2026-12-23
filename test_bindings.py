"""Offline checks for the paired copying experiment."""
import itertools
import unittest

import numpy as np

from bindings import make_bindings


class FakeWords:
    def get_vocab(self):
        return {"Ġ" + "".join(chars): i for i, chars in enumerate(
            itertools.product("abcdefgh", repeat=3), start=1000)}


class BindingsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_bindings(FakeWords())

    def test_exact_intervention_and_query(self):
        d = self.data
        self.assertEqual(d["ids"].shape, (4*(384+96+192), 128))
        self.assertEqual(len(set(d["alphabet"])), 192)
        self.assertTrue(np.isin(d["ids"], d["alphabet"]).all())
        for i in range(0, len(d["ids"]), 4):
            rows = slice(i, i+4)
            x = d["ids"][rows]
            self.assertTrue((d["group"][rows] == i//4).all())
            self.assertEqual(d["query"][rows].tolist(), [0, 0, 1, 1])
            self.assertEqual(d["swap"][rows].tolist(), [0, 1, 0, 1])
            self.assertTrue((d["split"][rows] == d["split"][i]).all())
            self.assertTrue((d["positions"][rows] == d["positions"][i]).all())
            a, b = d["positions"][i]
            self.assertEqual(np.flatnonzero(x[0] != x[1]).tolist(), [a])
            self.assertEqual(np.flatnonzero(x[2] != x[3]).tolist(), [a])
            self.assertTrue((x[:2, :-2] == x[2:, :-2]).all())
            self.assertTrue((x[:2, -2:] == x[:2, a-2:a]).all())
            self.assertTrue((x[2:, -2:] == x[2:, b-2:b]).all())
            self.assertNotEqual(x[0, -2], x[2, -2])
            self.assertEqual(x[0, -1] == x[2, -1], d["hard"][i])
            self.assertEqual(d["target"][rows].tolist(),
                             [x[0, a], x[1, a], x[2, b], x[3, b]])
            self.assertEqual(len(np.unique(x)), 127 - int(d["hard"][i]))

    def test_disjoint_delays_and_addresses(self):
        d = self.data
        addresses = set(map(tuple, d["ids"][::2, -2:]))
        self.assertEqual(len(addresses), len(d["ids"]) // 2)
        for seq, (a, b) in zip(d["ids"], d["positions"]):
            matches = [i for i, pair in enumerate(zip(seq, seq[1:])) if pair in addresses]
            self.assertEqual(matches, sorted([a-2, b-2, 126]))
        gaps = set()
        for split, count in zip(("train", "val", "test"), (384, 96, 192)):
            subset = d["split"] == split
            self.assertEqual(subset.sum(), 4*count)
            self.assertEqual(d["hard"][subset].mean(), .5)
            a, b = d["positions"][subset].T
            self.assertEqual((a < b).mean(), .5)
            current = set((128 - d["positions"][subset]).ravel())
            self.assertEqual(len(current), 6)
            self.assertTrue(gaps.isdisjoint(current))
            gaps.update(current)

    def test_determinism(self):
        a, b, c = [make_bindings(FakeWords(), seed, (4, 2, 2)) for seed in (2, 2, 3)]
        for field in a:
            np.testing.assert_array_equal(a[field], b[field])
        self.assertFalse(np.array_equal(a["ids"], c["ids"]))


if __name__ == "__main__":
    unittest.main()
