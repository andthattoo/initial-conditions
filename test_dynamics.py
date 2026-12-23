"""NumPy-only tests for the conditional Gilbert replay experiment."""
import json
import unittest

import numpy as np

from dynamics import compare_rollouts


def synthetic():
    # Build the reference equation independently, including an explicit C.
    rng = np.random.default_rng(16)
    n, steps, batch, p = 3, 42, 12, 8
    d = 3*n
    j = np.kron([[0,.1,0],[.1,0,.2],[0,.2,0]], np.eye(3))
    a = np.kron([[.15,-.02,0],[-.02,.16,-.02],[0,-.02,.15]], np.eye(3))
    k = np.eye(d)*.07
    b = .13*rng.normal(size=(d,p))
    u = rng.normal(size=(batch,steps,p))
    m = np.empty((batch,steps,n,3))
    m[:,0] = rng.normal(size=(batch,n,3))
    m[:,0] /= np.linalg.norm(m[:,0], axis=-1, keepdims=True)
    for seq in range(batch):
        v = np.zeros(d)
        for t in range(steps-1):
            now = m[seq,t]
            C = np.zeros((d,d))
            for i, (x,y,z) in enumerate(now):
                C[3*i:3*i+3,3*i:3*i+3] = [[0,-z,y],[z,0,-x],[-y,x,0]]
            rhs = C @ (-j @ now.ravel() - b @ u[seq,t+1] + k @ v)
            v = np.linalg.solve(np.eye(d)-C@a, rhs)
            ds = v.reshape(n,3)
            q = np.sum(ds**2,axis=1,keepdims=True)/4
            m[seq,t+1] = ((1-q)*now+ds)/(1+q)
    # Allowed radial observation noise, stripped only after the geometry test.
    m *= rng.uniform(.98,1.02,size=(batch,steps,n,1))
    return m, u, ["train"]*8 + ["val"]*2 + ["test"]*2


class ReplayTest(unittest.TestCase):
    def test_planted_lag_and_couplings(self):
        result = compare_rollouts(*synthetic())
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["train_transitions"], 8*40)
        models = result["models"]
        self.assertEqual(set(models), {"gilbert","gilbert_lag1","linear","tanh","persistence"})
        row = models["gilbert_lag1"]
        self.assertEqual(row["parameters"], 9*(6+9+9+8))
        diag = row["interaction_norms"]
        np.testing.assert_allclose(diag["exchange"],
                                   [[0,.1,0],[.1,0,.2],[0,.2,0]], atol=1e-10)
        np.testing.assert_allclose(diag["memory_lag1"], np.eye(3)*.07, atol=1e-10)
        self.assertAlmostEqual(sum(diag["velocity_norm_fraction"].values()), 1.)
        for split in ("val","test"):
            for name, family in models.items():
                self.assertEqual(family["status"],"ok")
                self.assertEqual(family[split]["128"]["status"],"unreachable")
                self.assertEqual(family[split]["512"]["status"],"unreachable")
                rms = family[split]["32"]["rms"]
                if name == "gilbert_lag1":
                    self.assertLess(rms,1e-9)
                else:
                    self.assertGreater(rms,1e-4)

    def test_no_intermediate_state_leakage(self):
        m, u, splits = synthetic()
        reference = compare_rollouts(m,u,splits,[32])
        # Perturb every intermediate test label while leaving warm starts,
        # driving inputs at t>=2 and the scored endpoint unchanged.
        m[-2:,2:33] *= -1.
        u[:,:2] *= 100.
        updated = compare_rollouts(m,u,splits,[32])
        self.assertEqual(reference,updated)

    def test_constant_states_rejected_and_empty_splits(self):
        m = np.ones((3,12,2,3))
        u = np.zeros((3,12,8))
        result = compare_rollouts(m,u,["train","train","test"])
        self.assertEqual(result["models"]["gilbert"]["status"],"rank_deficient")
        self.assertEqual(result["models"]["persistence"]["val"]["8"]["status"],"empty_split")
        self.assertAlmostEqual(result["models"]["persistence"]["test"]["8"]["rms"],0.)
        m[:,1] = -1.
        result = compare_rollouts(m,u,["train","val","test"])
        self.assertEqual(result["models"]["gilbert"]["status"],"antipodal_step")
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
