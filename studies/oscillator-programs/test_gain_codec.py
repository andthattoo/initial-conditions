"""Synthetic tests for the deployment formats and validation protocol."""
import unittest

import numpy as np

import compress_gains as sweep
import gain_codec as gc
import lossless_gain
from run_compressed_g import expand
from tie_gains import mask_for, project


class CodecTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(26)
        self.g = self.rng.normal(0, .06, gc.SHAPE).astype("<f4")

    def test_packed_bits_arbitrary_alignments(self):
        for n in range(1, 11):
            for b in range(1, 23):
                a = self.rng.integers(0, 1 << b, n, dtype=np.uint32)
                a[-1] = (1 << b)-1
                raw = gc.bits_write(a, b)
                self.assertEqual(len(raw), (n*b+7)//8)
                np.testing.assert_array_equal(gc.bits_read(raw, n, b), a)
        with self.assertRaises(ValueError):
            gc.bits_read(bytes([255]), 1, 7)
        with self.assertRaises(ValueError):
            gc.bits_write([256], 8)

    def test_raw_and_half_precision(self):
        g = self.g
        self.assertEqual(expand(gc.encode(g, gc.FLOAT, 32)), g.tobytes())
        self.assertEqual(expand(gc.encode(g, gc.FLOAT, 16)), g.astype("<f2").astype("<f4").tobytes())
        self.assertEqual(expand(lossless_gain.pack(g.tobytes())), g.tobytes())

    def test_projection_and_reconstruction(self):
        for n in (0, 1, 60, 120, 240, 480, 720, 959, 960):
            mask = mask_for(self.g, n)
            packed, idx = project(self.g, mask)
            self.assertEqual(len(packed), 2880-2*n)
            self.assertEqual(len(np.unique(idx)), len(packed))
            arr = packed[idx]
            np.testing.assert_array_equal(arr[:, ~mask], self.g[:, ~mask])
            for task in range(3):
                np.testing.assert_allclose(arr[task, mask], self.g[:, mask].mean(axis=0))
            b = gc.encode(arr, gc.FLOAT, 32, mask)
            self.assertEqual(len(b), 12+120*bool(n)+4*len(packed))
            self.assertEqual(gc.decode(b), arr.tobytes())
            linear = np.frombuffer(gc.decode(gc.encode(arr, gc.LINEAR, 9, mask)), "<f4").reshape(gc.SHAPE)
            self.assertTrue(np.all(linear[:, mask] == linear[0, mask]))
            self.assertLess(float(abs(arr-linear).max()), .001)

    def test_svd_on_exact_rank_two_tensor(self):
        g = self.g
        g[2] = .25*g[0]+.5*g[1]
        recovered = np.frombuffer(gc.decode(gc.encode(g, gc.RANK, 32, rank=2)), "<f4")
        np.testing.assert_allclose(recovered, g.ravel(), atol=1e-7)

    def test_quantizers_and_zero_rows(self):
        self.g[:, 0] = 0
        for mode, overhead in [(gc.LINEAR, 132), (gc.PREDICT, 256)]:
            for bits in (4, 9, 13, 16, 20):
                blob = gc.encode(self.g, mode, bits)
                self.assertEqual(len(blob), overhead+360*bits)
                a = np.frombuffer(expand(blob), "<f4").reshape(gc.SHAPE)
                self.assertTrue(np.all(a[:, 0] == 0))
                self.assertLess(abs(a-self.g).max(), .4/(2**bits-2))

    def test_codebook_and_index_bytes_are_all_counted(self):
        for mode, books in [(gc.BOOK, 1), (gc.SEPARATE, 3)]:
            blob = gc.encode(self.g, mode, 8)
            self.assertEqual(len(blob), 12+2880+books*512)
            x = np.frombuffer(expand(blob), "<f4").reshape(gc.SHAPE)
            self.assertLess(len(np.unique(x)), books*256+1)
            self.assertLess(np.linalg.norm(x-self.g)/np.linalg.norm(self.g), .02)
            if mode == gc.BOOK:
                table = np.frombuffer(blob, "<f2", 256, offset=8)
                plain_codes = np.frombuffer(blob, np.uint8, 2880, offset=520)
                np.testing.assert_array_equal(x.ravel(), table[plain_codes])
        self.assertEqual(expand(gc.encode(np.zeros_like(self.g), gc.BOOK, 4)), bytes(11520))

    def test_malformed_data_and_invalid_sharing(self):
        with self.assertRaises(ValueError):
            gc.encode(self.g, gc.LINEAR, 9, mask_for(self.g, 60))
        bad = self.g.copy()
        bad[2, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            gc.encode(bad)
        blob = gc.encode(self.g)
        for data in [b"", blob[:-2], blob[:10]+bytes([blob[10]^1])+blob[11:],
                     lossless_gain.pack(self.g[0].tobytes()), gc.finish(blob[:-5])]:
            with self.assertRaises(ValueError):
                expand(data)

    def test_validation_selection_never_offsets_losses_or_uses_test(self):
        def row(name, size, vals, changes, **extra):
            return dict(name=name, family="row", bytes=size,
                        validation=dict(correct=vals, changes=changes), **extra)
        rows = [row("cheap", 10, [5, 6, 9], [1, 1, 1], test=dict(correct=[9, 9, 9])),
                row("preserve", 20, [6, 6, 6], [1, 3, 0]),
                row("match", 30, [6, 6, 6], [0, 0, 0])]
        self.assertEqual(sweep.select(rows, [6, 6, 6]),
                         dict(decision="match", accuracy="preserve", direct="preserve"))


if __name__ == "__main__":
    unittest.main()
