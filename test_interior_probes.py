import unittest

import numpy as np

from interior_probes import make_interior


class InteriorTest(unittest.TestCase):
    def test_interior_and_edited_rows(self):
        alphabet = np.arange(192)
        excluded = {(x, y) for x in range(192) for y in range(192) if (x+y) % 4 == 0}
        d = make_interior(alphabet, iter(excluded), groups=32)
        ids, at, target, storage = (d[k] for k in ("ids", "at", "target", "storage"))
        np.testing.assert_array_equal(d["group"], np.repeat(np.arange(32), 2))
        np.testing.assert_array_equal(d["alphabet"], alphabet)
        self.assertEqual(ids.shape, (64, 128))
        self.assertEqual(at.shape, (64, 4))
        np.testing.assert_array_equal(at // 32, np.tile(np.arange(4), (64, 1)))
        self.assertTrue(np.all((storage >= 2) & (storage < at - 1) & (at <= 126)))
        self.assertTrue(np.all(storage[:, :1] < storage[:, 1:]))
        centers = np.sort(np.column_stack((at, storage-1)), axis=1)
        self.assertTrue(np.all(np.diff(centers, axis=1) >= 4))
        self.assertGreater(len(np.unique(at - storage)), 10)
        np.testing.assert_array_equal(target, np.take_along_axis(ids, at+1, 1))
        np.testing.assert_array_equal(target, np.take_along_axis(ids, storage, 1))
        for i in range(0, len(ids), 2):
            np.testing.assert_array_equal(at[i], at[i+1])
            np.testing.assert_array_equal(storage[i], storage[i+1])
            np.testing.assert_array_equal(np.flatnonzero(ids[i] != ids[i+1]),
                                          [storage[i, 0], at[i, 0]+1])
        addresses = {tuple(row[t-1:t+1]) for row, q in zip(ids, at) for t in q}
        self.assertEqual(len(addresses), 4*32)
        for row, q, s in zip(ids, at, storage):
            self.assertEqual(len(set(row)), 116)  # 4 triples recur, 104 singletons
            bigrams = list(zip(row[:-1], row[1:]))
            self.assertTrue(excluded.isdisjoint(bigrams))
            self.assertEqual(sum(pair in addresses for pair in bigrams), 8)
            for t, p in zip(q, s):
                # Before prediction, there is exactly one completed matching triple.
                self.assertEqual([j+2 for j in range(t-1) if bigrams[j] == bigrams[t-1]], [p])

    def test_reproducibility_and_invalid_inputs(self):
        alphabet = np.arange(192)
        a = make_interior(alphabet, [], 4, 6128)
        b = make_interior(alphabet, [], 4, 6128)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
        with self.assertRaises(ValueError):
            make_interior(alphabet, [], 0)
        with self.assertRaises(ValueError):
            make_interior(alphabet[:110], [])
        with self.assertRaises(ValueError):
            make_interior(np.zeros(192), [])


if __name__ == "__main__":
    unittest.main()
