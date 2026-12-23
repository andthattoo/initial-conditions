"""Bit-level and deployment invariants for the Experiment 03 compression sweep."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from compress_values import compare, select
from packed_values import (PackedTable, exact_pack, load_packed, pack, pack_rows,
                           rescale, save_packed, unpack_rows)
from phase_memory import Memory, Law, codes


class CodecTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.t = self.rng.normal(size=(37,4,32)).astype(np.float32)
        self.t[2,0]=0.

    def test_all_bit_widths_and_offsets(self):
        for b in range(1,9):
            original = self.rng.integers(1<<b, size=(39,128), dtype=np.uint8)
            original[0] = (1<<b)-1
            by = pack_rows(original,b)
            self.assertEqual(by.nbytes, 39*128*b//8)
            np.testing.assert_array_equal(original, unpack_rows(by,b,128))
            np.testing.assert_array_equal(original[3], unpack_rows(by[3],b,128))
        with self.assertRaises(ValueError):
            pack_rows(np.full((4,128), 8),3)

    def test_byte_exact_block_boundaries(self):
        # Last block is short and repeated indices cross block boundaries.
        self.t[5,0,2]=-0.
        table = exact_pack(self.t,chunk=8)
        self.assertEqual(table[:].tobytes(), self.t.tobytes())
        for ix in [5, -1, np.array([[8,32],[8,7]]), np.array([],int)]:
            self.assertEqual(table[ix].tobytes(), self.t[ix].tobytes())

    def test_lazy_rows_and_real_size(self):
        bits=(4,5,3,2)
        t=pack(self.t,bits)
        expected=12+sum(2*(2**b)+2*37+37*32*b//8 for b in bits)
        self.assertEqual(t.nbytes,expected)
        self.assertTrue(np.isfinite(t[:]).all())
        self.assertTrue((t[2][0]==0).all())
        for ix in (1,[5,6,9,6],np.arange(12).reshape(3,4)):
            np.testing.assert_array_equal(t[ix],t[:][ix])
        with self.assertRaises(ValueError):
            PackedTable(np.append(t.packed,np.uint8(0)))
        self.assertFalse(t.packed.flags.writeable)
        floats=pack(self.t,(0,16,32,8))
        np.testing.assert_array_equal(floats[:][:,0],0.)
        np.testing.assert_array_equal(floats[:][:,1],self.t[:,1].astype(np.float16))
        np.testing.assert_array_equal(floats[:][:,2],self.t[:,2])

    def test_scale_corrections(self):
        table = pack(self.t,(4,5,3,2))
        ref = (self.t**2).sum(-1)
        for mode in ("norm","projection"):
            t=rescale(self.t,table,mode)
            self.assertEqual(t.nbytes,table.nbytes)
            a=t[:]
            check=(a*a).sum(-1) if mode=="norm" else (self.t*a).sum(-1)
            np.testing.assert_allclose(check,ref,rtol=.0011,atol=1e-6)

    def test_no_original_table_needed(self):
        m=Memory(np.arange(37),codes(self.t,8,121),Law(8,.04,.001),self.t,
                 self.rng.normal(size=(9,4)).astype("f"), self.rng.normal(size=(4,4,32)).astype("f"))
        ids=self.rng.integers(37,size=(16,25))
        ans,write,_=m.predict(ids)
        with tempfile.TemporaryDirectory() as d:
            for table in (pack(self.t,(5,)*4), exact_pack(self.t)):
                file=Path(d)/"packed.npz"
                save_packed(m,table,file)
                small=load_packed(file)
                small.save(file)
                small=Memory.load(file)
                np.testing.assert_array_equal(small.table.packed,table.packed)
                got,y,_=small.predict(ids)
                np.testing.assert_array_equal(ans,got)
                self.assertEqual(table.nbytes,small.table.nbytes)
                if isinstance(table,PackedTable):
                    self.assertLess(float(np.linalg.norm(y-write)/np.linalg.norm(write)),.09)
                else:
                    self.assertEqual(write.tobytes(),y.tobytes())

    def test_paired_counts_and_selection(self):
        base=dict(top=np.array([1,1,1,2]), logp=np.zeros((4,3)))
        new=dict(top=np.array([2,1,1,1]), logp=np.zeros((4,3)))
        stats=compare(base,new,dict(target=np.ones(4,int),hard=np.array([1,1,0,0],bool)),
                      np.arange(4),np.zeros((20,1),int))
        self.assertEqual((stats["changed"],stats["lost"],stats["gained"]),(2,1,1))
        rows={"same":dict(stats,table_bytes=50,changed=0),
              "diff":dict(stats,table_bytes=10),
              "bad":dict(stats,table_bytes=5,changed=1,n=100,delta=-.01,delta_logp=-.03)}
        self.assertEqual(select(rows)["compact"],"same")


if __name__=="__main__":
    unittest.main()
