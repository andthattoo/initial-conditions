"""Tests for causal input construction. No checkpoint, PyTorch or network required."""

import itertools
import unittest

import numpy as np

from stimuli import FAMILIES, SPLITS, make_data


class TinyTokenizer:
    """Only the alphabet shape and prompt encode API are used."""

    def encode(self, text, add_special_tokens=False):
        if add_special_tokens:
            raise AssertionError("prompt encoding should not insert BOS, EOS or chat tokens")
        return list(text.encode())

    def get_vocab(self):
        return {"Ġ" + "".join(key): i for i, key in
                enumerate(itertools.product("abcdefgh", repeat=3), start=256)}


class StimuliTest(unittest.TestCase):
    def test_splits_and_causal_placeholders(self):
        for n, length in [(10, 64), (160, 128)]:
            data = make_data(TinyTokenizer(), n, length)
            ids = data["ids"]
            self.assertEqual(ids.shape, (n * 5, length))
            self.assertEqual(ids.dtype, np.int64)
            self.assertEqual(data["prefix_len"], length // 4)
            self.assertTrue(np.all(ids[:, :length // 4] >= 0))
            self.assertTrue(np.all(ids[data["generate"], length // 4:] == -1))
            self.assertTrue(np.all(ids[~data["generate"]] >= 0))
            for family in FAMILIES:
                rows = data["family"] == family
                counts = [np.sum(data["split"][rows] == split) for split in SPLITS]
                self.assertEqual(counts, [3 * n // 5, n // 5, n // 5])
                self.assertTrue(np.all(data["generate"][rows] ==
                                       (family in {"prose", "code", "math"})))
                if family != "induction":
                    for key in ["gap", "cue", "cue_len", "target"]:
                        self.assertTrue(np.all(data[key][rows] == -1))

    def test_held_out_pairs_and_contexts(self):
        data = make_data(TinyTokenizer())
        gaps = {s: set() for s in SPLITS}
        pairs = set()
        for row in np.flatnonzero(data["family"] == "induction"):
            seq = data["ids"][row]
            k = data["cue_len"][row]
            gap = data["gap"][row]
            cue, target = data["cue"][row], data["target"][row]
            gaps[data["split"][row]].add(gap)
            self.assertEqual(seq[-1], cue)
            self.assertEqual(seq[-gap-1], cue)
            self.assertEqual(seq[-gap], target)
            np.testing.assert_array_equal(seq[-k:], seq[-gap-k:-gap])
            self.assertEqual(len(set(seq)), len(seq) - k)
            self.assertNotIn((cue, target), pairs)
            pairs.add((cue, target))
        self.assertEqual(len(pairs), 160)
        self.assertEqual(len(set.union(*gaps.values())), 9)
        for row in data["ids"][data["family"] == "random"]:
            self.assertEqual(len(set(row)), len(row))

    def test_deterministic(self):
        tok = TinyTokenizer()
        a, b = [make_data(tok, 10, 64, 77) for _ in range(2)]
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        self.assertFalse(np.array_equal(a["ids"], make_data(tok, 10, 64, 78)["ids"]))


if __name__ == "__main__":
    unittest.main()
