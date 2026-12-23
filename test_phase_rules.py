"""Arithmetic, deployment and recurrence checks for Experiment 04."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiment_phases import select
from phase_memory import (Memory, Law, banks, codes, decode, match_scores,
                          stream, terminal)
from phase_rules import ANALYTIC, MODULI, RULES, PhaseRule, phase_indices
from packed_values import pack, save_packed


class RuleTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.x = self.rng.integers(192,size=(8,128))
        self.law = Law(32,2*np.pi/160,.0015,.999)

    def test_all_ordered_products(self):
        words = np.arange(192)
        for rule in ANALYTIC:
            v,c = [phase_indices(rule,words,i) for i in [0,1]]
            p = MODULI[RULES.index(rule)]
            exponents = ((v[:,None,:]+c[None,:,:])%p).astype("u1")
            signatures = exponents.reshape(-1,32).view("V32")
            self.assertEqual(len(np.unique(signatures)), 192 if rule=="fourier" else 192**2)
            np.testing.assert_array_equal(exponents[:,:,0],0)

    def test_reference_scalar_formula(self):
        for rule in ANALYTIC:
            v,c = PhaseRule(rule).banks(32)
            t = np.array([0,31,87,191])
            np.testing.assert_allclose(abs(v[t]),1,atol=2e-7)
            np.testing.assert_allclose(abs(c[t]),1,atol=2e-7)
            if rule=="poly31":
                for word in t:
                    a,b = int(word%31),int(word//31)
                    for k in (0,1,7,24,31):
                        for bank,exponent in [(v,a*k+b*k**2),(c,a*k**3+b*k**4)]:
                            expected=np.exp(2j*np.pi*(exponent%31)/31)
                            self.assertLess(abs(bank[word][k]-expected),1e-6)

    def test_ondemand_and_dense_agree(self):
        for rule in ANALYTIC:
            obj=PhaseRule(rule)
            v,c=banks(obj,32)
            dense=np.stack([v[:],c[:]])
            z=stream(self.x,obj,self.law)
            np.testing.assert_array_equal(z,stream(self.x,dense,self.law))
            np.testing.assert_allclose(z,terminal(self.x,obj,self.law),atol=1e-5)
            np.testing.assert_allclose(match_scores(z[:,0],v),match_scores(z[:,0],dense[0]),atol=2e-5)
            r=decode(self.x,z,obj,self.law)
            ref=decode(self.x,z,dense,self.law)
            for k in r:
                np.testing.assert_allclose(r[k],ref[k],atol=2e-5)

    def test_roundtrip_packed_model(self):
        table=self.rng.normal(size=(192,4,8)).astype("f")
        table=pack(table,(5,)*4)
        m=Memory(np.arange(192), PhaseRule("poly31"), self.law, table,
                 self.rng.normal(size=(9,4)).astype("f"), self.rng.normal(size=(4,4,8)).astype("f"))
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"m.npz"
            m.save(f)
            with np.load(f, allow_pickle=False) as a:
                self.assertEqual(a["code"].nbytes,8)
                self.assertEqual(a["table"].nbytes,table.nbytes)
            new=Memory.load(f)
            self.assertEqual(new.code, m.code)
            save_packed(new,table,f)
            self.assertEqual(Memory.load(f).code,m.code)
            expected=m.predict(self.x)
            result=new.predict(self.x)
            for i in (0,1):
                np.testing.assert_array_equal(result[i],expected[i])
        seeded=PhaseRule("seeded",2046)
        np.testing.assert_array_equal(seeded.resolve(table,32),codes(table[:],32,2046))

    def test_input_validation(self):
        for name in RULES:
            rule=PhaseRule(name)
            self.assertEqual(PhaseRule.unpack(rule.packed),rule)
        with self.assertRaises(ValueError):
            PhaseRule.unpack(np.zeros(8,np.uint8))
        with self.assertRaises(IndexError):
            PhaseRule("poly31").banks(32)[0][192]
        with self.assertRaises(ValueError):
            PhaseRule("poly31",1)
        with self.assertRaises(ValueError):
            PhaseRule("cubic37").banks(16)

    def test_selection_rejects_recall_or_accuracy_loss(self):
        row=dict(standalone=383,hits=213,changed=8,delta_logp=0.)
        rows={k:dict(row) for k in ("stored",*ANALYTIC)}
        rows["fourier"].update(standalone=382,hits=240)
        rows["cubic37"].update(standalone=384,hits=212)
        rows["perm31"].update(standalone=384)
        self.assertEqual(select(rows),"perm31")


if __name__=="__main__":
    unittest.main()
