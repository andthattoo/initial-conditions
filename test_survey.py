"""Protocol tests. None of these require a checkpoint."""
import unittest
import numpy as np
from survey import views, passes, gaussian
from geometry import analyze


class SurveyTest(unittest.TestCase):
    def test_windows_stay_within_sequence(self):
        y = np.arange(3*12*32).reshape(3,12,32)
        f = views(y, start=2)
        self.assertEqual(f.shape, (3,6,32))
        np.testing.assert_array_equal(f[:,0,:16],y[:,2,:16])
        np.testing.assert_array_equal(f[:,-1,16:24],y[:,-4,16:24])
        np.testing.assert_array_equal(f[:,-1,24:],y[:,-1,24:])
        order = np.tile(np.arange(9,-1,-1),(3,1))
        np.testing.assert_array_equal(views(y,2,order),views(y[:,2:][:,::-1],0))

    def test_gaussian_reference_uses_only_train_moments(self):
        rng=np.random.default_rng(42)
        xs=[rng.normal(size=(500,8)) for _ in range(3)]
        fs=[rng.normal(size=(500,4)) for _ in range(3)]
        a=gaussian(xs,fs,np.random.default_rng(21))
        xs[1][:]=100.
        fs[2][:]=500.
        b=gaussian(xs,fs,np.random.default_rng(21))
        for output,expected in zip(a,b):
            np.testing.assert_array_equal(output,expected)

    def test_positive_control_reaches_gate(self):
        # Nine informative components in a 48-channel sketch with nuisance.
        rng=np.random.default_rng(456)
        m=rng.normal(size=(6000,3,3))
        m/=np.linalg.norm(m,axis=-1,keepdims=True)
        s=m.reshape(6000,-1)
        x=np.column_stack([s,rng.normal(size=(len(s),39))]) @ np.linalg.qr(rng.normal(size=(48,48)))[0]
        f=s@rng.normal(size=(9,32))
        xs=np.split(x,[4000,5000])
        fs=np.split(f,[4000,5000])
        row=analyze(*xs,*fs,ranks=(9,))[0]
        self.assertTrue(passes(row,"val",[1.,1.]))
        self.assertTrue(passes(row,"test",[1.,1.]))
        self.assertFalse(passes(dict(row,val_radius=.2),"val",[1.,1.]))
        self.assertFalse(passes(dict(row,min_coverage=.001),"val",[1.,1.]))
        for k in ("now","next","four"):
            self.assertAlmostEqual(row[f"test_{k}_r2"],1.)

    def test_paired_cue_changes_only_suffix(self):
        from heads import paired_cues
        from stimuli import make_data
        from test_stimuli import TinyTokenizer
        data=make_data(TinyTokenizer(), n=10,length=64)
        rows=np.flatnonzero(data["target"]>=0)
        pairs=paired_cues(data,rows,0).reshape(len(rows),6,-1)
        for group,row in zip(pairs,rows):
            for k,case in enumerate(group,1):
                p=len(case)-1-data["gap"][row]
                self.assertEqual(case[p+1],data["target"][row])
                np.testing.assert_array_equal(case[:-6],data["ids"][row,:-6])
                np.testing.assert_array_equal(case[-k:],case[p-k+1:p+1])
                self.assertEqual(len(set(case)),len(case)-k)


if __name__=="__main__":
    unittest.main()
