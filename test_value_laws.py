"""Protocol and arithmetic tests for generated value vectors. No Qwen required."""
from pathlib import Path
from dataclasses import replace
import tempfile
import unittest
import numpy as np

from calibrate_values import map_weights, direction_fit
from experiment_values import independent, pick
from phase_memory import Law, Memory, apply_readout
from phase_rules import PhaseRule
from value_laws import ValueLaw, basis, fit
from packed_values import pack
from task_values import ascent_basis, generate, normalize_heads, pick_task
from bindings import make_bindings
from fresh_bindings import fresh_bindings
from law_probes import new_probes
from test_bindings import FakeWords


class ValueLawTest(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(42)
        self.t=self.rng.normal(size=(192,4,128)).astype("f")

    def test_spectral_coordinates(self):
        for kind,n in [("low",8),("spread",48),("low",95),("full",95)]:
            p=basis(np.arange(192),kind,n)
            np.testing.assert_allclose(p.T@p,np.eye(p.shape[1]),atol=1e-12)
        full=fit(self.t,"full",95,bits=32,restore=False)
        np.testing.assert_allclose(full[:],self.t,atol=5e-7)
        # Full-rank recoding cannot be counted as parameter reduction.
        self.assertGreater(full.nbytes,self.t.nbytes)
        with self.assertRaises(ValueError):
            basis(np.arange(192),"low",96)

    def test_smooth_and_permuted_words(self):
        phi=basis(np.arange(192),"low",4)
        vals=(phi@self.rng.normal(size=(8,512))).reshape(self.t.shape)
        exact=fit(vals,"low",4,bits=32,restore=False)
        np.testing.assert_allclose(exact[:],vals,atol=1e-7)
        shuffled=vals[self.rng.permutation(192)]
        wrong=fit(shuffled,"low",4,bits=32,restore=False)
        self.assertGreater(np.linalg.norm(wrong[:]-shuffled)/np.linalg.norm(shuffled),.9)

    def test_serialized_footprint_and_batch_indexing(self):
        for kind,n in [("energy",16),("spread",88),("phase",32),
                       ("direct_phase",0),("zero",0)]:
            t=fit(self.t,kind,n)
            expected=24 + (n if kind=="energy" else 0)
            if n:
                expected+=12+4*(2*n*128*4//8+2*n*2+32)
            self.assertEqual(t.nbytes,expected)
            encoded=ValueLaw(t.packed.copy())
            rows=np.array([[7,2,7],[37,28,12]])
            np.testing.assert_array_equal(encoded[rows],t[:][rows])
            np.testing.assert_array_equal(encoded[8],t[:][8])
            with self.assertRaises(ValueError):
                ValueLaw(t.packed[:-1])
            self.assertTrue(np.isfinite(t[:]).all())

    def test_saved_model_without_original(self):
        rng=self.rng
        original=Memory(np.arange(192),PhaseRule("poly31"),Law(32,.039,.0015,.999),
                        pack(self.t,(5,)*4),rng.normal(size=(9,4)).astype("f"),
                        rng.normal(size=(4,4,128)).astype("f"))
        x=rng.integers(192,size=(8,128))
        x[:,-2:]=x[:,47:49]
        ref,_,_=original.predict(x)
        law=fit(self.t,"spread",48,3)
        m=replace(original,table=law)
        with tempfile.TemporaryDirectory() as tmp:
            filename=Path(tmp)/"m.npz"
            m.save(filename)
            got=Memory.load(filename)
            y,w,_=got.predict(x)
            np.testing.assert_array_equal(y,ref)
            np.testing.assert_allclose(w,m.predict(x)[1],rtol=0,atol=1e-6)
            self.assertEqual(got.table.packed.tobytes(),law.packed.tobytes())
            self.assertEqual(got.code.packed.nbytes,8)

    def test_value_to_write_jacobian(self):
        rng=self.rng
        x=rng.integers(192,size=(20,128))
        r=dict(first=x[:,0],second=x[:,1],age=np.arange(20),
               age2=np.arange(20)*2,dual=np.arange(20)%2==0)
        gains=rng.normal(size=(9,4)).astype("f")
        w=apply_readout(x,r,self.t,gains,np.zeros((4,4,128)))
        L=map_weights(x,r,gains,192)
        np.testing.assert_allclose(w,np.einsum("bht,thd->bhd",L,self.t),atol=2e-6)

    def test_implicit_solve_matches_explicit_jacobian(self):
        rng=self.rng
        n,h,d,r,b=10,3,7,5,14
        phi=np.linalg.qr(rng.normal(size=(n,r)))[0]
        t=rng.normal(size=(n,h,d))
        L=rng.normal(size=(b,h,n))
        g=rng.normal(size=(b,h,d))
        actual=direction_fit(t,phi,L,g,penalty=.08)
        scale=np.sqrt(np.mean(t**2,axis=(0,2)))
        q=t/scale[None,:,None]
        raw=(phi.T@q.reshape(n,-1)).reshape(r,h,d)
        u=g*scale[None,:,None]
        A=np.einsum("bhr,bhd->brhd",L@phi,u).reshape(b,-1)
        rhs=np.einsum("bht,thd,bhd->b",L,q,u)-A@raw.ravel()
        norms=np.linalg.norm(A,axis=1)
        A/=norms[:,None]
        rhs/=norms
        delta=np.linalg.solve(A.T@A+.08*np.eye(r*h*d),A.T@rhs)
        want=(raw+delta.reshape(r,h,d))*scale[None,:,None]
        np.testing.assert_allclose(actual,want,atol=1e-9)

    def test_novel_addresses(self):
        d=make_bindings(FakeWords(),counts=(16,8,16))
        old=fresh_bindings(d,groups=12)
        new=new_probes(d,old,groups=10)
        newer=independent(d,old,new,5110,12)
        earlier={tuple(k) for e in [d,old,new] for k in e["ids"][:,-2:]}
        self.assertTrue(earlier.isdisjoint(map(tuple,newer["ids"][:,-2:])))

    def test_ascent_and_head_norms(self):
        rng=self.rng
        L=rng.normal(size=(11,4,192))
        g=rng.normal(size=(11,4,128))
        phi=basis(np.arange(192),"spread",24)
        parts=ascent_basis(self.t,phi,L,g)
        unit_g=g/np.linalg.norm(g,axis=2,keepdims=True)
        expected=np.einsum("iht,tk,ihd->khd",L,phi,unit_g)
        np.testing.assert_allclose(parts[1],expected,atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(normalize_heads(parts[1]),axis=(0,2)),1)
        law=generate(self.t,phi,parts,1.,1.5,3)
        self.assertEqual(law.nbytes,24+12+4*(48*128*3//8+48*2+16))
        self.assertTrue((np.einsum("iht,thd,ihd->h",L,law[:],unit_g)>0).all())

    def test_task_selection_requires_improvement(self):
        row=dict(delta=.02,delta_logp=.04,table_bytes=800)
        candidates=dict(stored={},small=row,best=dict(row,table_bytes=1200,delta_logp=.1),
                        too_weak=dict(row,table_bytes=600,delta=.005),
                        lower_logp=dict(row,table_bytes=300,delta_logp=-.001))
        self.assertEqual(pick_task(candidates),dict(compact="small",best_logp="best"))

    def test_size_alone_does_not_win(self):
        row=dict(n=100,delta=0,delta_logp=0,changed=1,table_bytes=800,
                 mean_abs_logp_diff=.05,hits=55,features=12)
        candidates=dict(stored=dict(row,table_bytes=1000),proper=row,
                        smaller=dict(row,table_bytes=600,delta=-.01),
                        least=dict(row,table_bytes=200,changed=30))
        self.assertEqual(pick(candidates)["compact"],"proper")


if __name__=="__main__":
    unittest.main()
