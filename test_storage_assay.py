import unittest

import numpy as np

from storage_assay import interventions


class StorageTest(unittest.TestCase):
    def test_interventions_against_full_attention(self):
        rng = np.random.default_rng(42)
        n, h, t, d = 8, 4, 9, 8
        q = rng.normal(size=(n, h, d))
        k = rng.normal(size=(n, h, t, d))
        v = rng.normal(size=k.shape).astype(np.float16)
        positions = np.repeat([[3, 5], [6, 2]], 4, axis=0)
        site = (np.arange(n)[:, None], np.arange(h), positions[:, :1])
        # A softmax rounded to one still has a nonzero tail. Replacing this
        # key with its partner should restore substantial mass to other sites.
        q[4, 0] = 1.
        k[4, 0, 6] = 11.

        def replay(keys, values):
            scores = (keys * q[:, :, None]).sum(-1) / np.sqrt(d)
            a = np.exp(scores - scores.max(-1, keepdims=True))
            a /= a.sum(-1, keepdims=True)
            return a.astype(np.float32), (a[..., None] * values).sum(2)

        prob, base = replay(k, v)
        self.assertEqual(prob[4, 0, 6], 1.)
        offset = rng.normal(size=base.shape) * .01
        trace = dict(query=q, keys=k[np.arange(n)[:, None, None],
                                    np.arange(h)[:, None], positions[:, None]],
                     attention=prob, replay=base, write=base+offset)
        ix = np.arange(4, 8)
        patches = interventions(dict(positions=positions), trace, v, ix)
        for name in ("key_swap", "value_swap", "kv_swap"):
            keys, vals = k.copy(), v.copy()
            if name != "value_swap":
                keys[site] = k[site][np.arange(n) ^ 1]
            if name != "key_swap":
                vals[site] = v[site][np.arange(n) ^ 1]
            expect = replay(keys, vals)[1] + offset
            self.assertEqual(patches[name].dtype, np.float32)
            np.testing.assert_allclose(patches[name], expect[ix], atol=1e-6)
        np.testing.assert_allclose(patches["teacher_swap"], trace["write"][ix ^ 1])


if __name__ == "__main__":
    unittest.main()
