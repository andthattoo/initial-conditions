"""Identify the fourth map from a combination of local and targeted probes."""
import numpy as np
from scipy.linalg import qr

from deep_relu_identify import GRID


def features(b, c, h):
    return np.maximum(np.maximum(h @ b.T, 0) @ c.T, 0)


def rankrows(v, u):
    """Select independent linear equations for each active response."""
    known = np.zeros((u.shape[1], v.shape[1]), dtype=bool)
    d = np.zeros(known.shape)
    residual = np.zeros(len(d))
    ranks = np.zeros(len(d), dtype=int)
    indices = []
    for i, mask in enumerate(u.T > 1e-10):
        ids = np.flatnonzero(mask)
        if not len(ids):
            indices.append([])
            continue
        z = v[ids]
        _, r, order = qr(z.T, pivoting=True, mode="economic")
        cutoff = 1e-10 * np.max(abs(r))
        rank = int(np.sum(np.abs(r.diagonal()) > cutoff))
        known[i] = np.max(abs(z), axis=0) > cutoff
        rows = ids[order[:rank]]
        sol = np.linalg.lstsq(v[rows], u[rows, i], rcond=1e-11)[0]
        d[i, known[i]] = sol[known[i]]
        residual[i] = np.max(abs(z @ d[i] - u[ids, i]))
        ranks[i] = rank
        indices.append(rows.tolist())
    return known, d, ranks, indices, residual


class Data:
    def __init__(self, query, a, g, c, e, samples):
        self.query = query
        self.a = a.astype(float)
        self.ia = np.linalg.inv(self.a)
        self.b = g.astype(float) @ self.ia
        self.c = c.astype(float)
        self.ie = np.linalg.inv(e.astype(float))
        self.samples = list(samples)
        self.seen = set(tuple(x) for x, _ in self.samples)
        self.rng = np.random.default_rng(20006)
        self.history = []

    def add(self, h):
        x = np.rint(64 * (self.ia @ h) * GRID) / GRID
        if tuple(x) in self.seen or np.min(self.a @ x) <= 0:
            return
        self.seen.add(tuple(x))
        self.samples.append((x, self.query(x)))

    def measure(self, label):
        x, y = map(np.stack, zip(*self.samples))
        self.h = x @ self.a.T
        self.v = features(self.b, self.c, self.h)
        self.u = (y.astype(float) / float(self.query.scale)) @ self.ie.T
        if self.u.min() < -1e-8:
            raise ArithmeticError("Inconsistent output directions")
        self.known, self.d, self.ranks, self.indices, errors = rankrows(self.v, self.u)
        self.history.append(dict(stage=label, samples=len(x), queries=self.query.count,
                                 coverage=int(self.known.sum()), rank=int(self.ranks.sum()),
                                 residual=float(max(errors))))
        print(self.history[-1], flush=True)
        self.history[-1]["counts"] = ((self.u > 1e-10).astype(int).T @ (self.v > 1e-10)).tolist()

    def enrich(self, repeat=2):
        """Probe local perturbations wherever activation counts exceed rank."""
        for _ in range(repeat):
            deficit = self.known.sum(1) - self.ranks
            if not np.any(deficit):
                return
            for i in np.flatnonzero(deficit):
                ids = np.flatnonzero(self.u[:, i] > 1e-10)
                scores = self.u[ids, i] / np.linalg.norm(self.h[ids], axis=1)
                for k in range(32 + 3*deficit[i]):
                    idx = ids[np.argmax(scores)] if k % 3 == 0 else self.rng.choice(ids)
                    base = self.h[idx] / self.h[idx].max()
                    delta = self.rng.normal(size=len(base)) * 10**self.rng.uniform(-6, -1.7)
                    self.add(np.maximum(base + delta, 1e-6))
            self.measure("local")


def steer(b, c, w, j, h, steps=220):
    """Seek a positive destination while bringing its source just above zero."""
    ix = np.arange(len(j)), j
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    w = w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-14)
    best = np.full(len(h), -np.inf)
    out = h.copy()
    for k in range(steps):
        z = h @ b.T
        t = np.maximum(z, 0) @ c.T
        value = (np.maximum(t, 0) * w).sum(1)
        valid = (t[ix] > .0001) & (value > best)
        best[valid] = value[valid]
        out[valid] = h[valid]
        dt = (t > 0) * w
        dt[ix] = np.where(t[ix] < .00025, 2., -.5)
        grad = ((dt @ c) * (z > 0)) @ b
        grad -= np.sum(grad * h, axis=1, keepdims=True) * h
        h = np.maximum(h + (.12 / (1 + k*.15)) * grad /
                       np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-12), .00001)
        h /= np.linalg.norm(h, axis=1, keepdims=True)
    return out, best


def target(data, stage=1, starts=32):
    i, j = np.where(~data.known)
    n = len(data.d)
    if not len(j):
        return
    weights = np.where(data.known, data.d, -np.max(abs(data.d), axis=1, keepdims=True))
    X = []
    for a, b in zip(i, j):
        up = np.flatnonzero(data.u[:, a] > 1e-9)
        vp = np.flatnonzero(data.v[:, b] > 1e-9)
        ids = np.r_[data.rng.choice(up, starts//2), data.rng.choice(vp, starts//2)]
        X.append(data.h[ids])
    w = np.repeat(weights[i], starts, axis=0)
    jj = np.repeat(j, starts)
    w[np.arange(len(w)), jj] = -.1
    poses, scores = steer(data.b, data.c, w, jj, np.vstack(X))
    for k in range(len(j)):
        order = np.argsort(-scores[k*starts:(k+1)*starts])
        for pick in order[:5]:
            if np.isfinite(scores[k*starts+pick]):
                data.add(poses[k*starts+pick])
    data.measure(f"target-{stage}")
    data.enrich()


def deep_slice(b, c, w, j, margin=.00002, nodes=1000):
    """Reward an estimated destination while a selected source is barely on."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    n = len(w)
    # Variables are h, x=relu(Bh), z=relu(Cx), then binary indicators.
    pos = np.flatnonzero(w > 0)
    k = len(pos)
    eye = np.eye(n)
    upper = np.maximum(b, 0)
    lower = b.min(axis=1)
    ub = upper.max(axis=1)
    uc = (np.maximum(c, 0) @ upper).max(axis=1)
    lc = (np.minimum(c, 0) @ upper).min(axis=1)
    eq = np.zeros((2, 4*n+k))
    eq[0, :n] = 1
    eq[1, n:2*n] = c[j]
    z = np.zeros_like(eye)
    zk = np.zeros((n, k))
    rows = np.block([
        [b, -eye, z, z, zk],
        [-upper, eye, z, z, zk],
        [z, eye, z, -np.diag(ub), zk],
        [-b, eye, z, -np.diag(lower), zk],
        [z, c, -eye, z, zk],
        [z[pos], -np.maximum(c[pos], 0), eye[pos], z[pos], -zk[pos]],
        [z[pos], z[pos], eye[pos], z[pos], -np.diag(uc[pos])],
        [z[pos], -c[pos], eye[pos], z[pos], -np.diag(lc[pos])],
    ])
    rhs = np.r_[np.zeros(3*n), -lower, np.zeros(n + 2*k), -lc[pos]]
    target = np.array([1., margin])
    solve = milp(np.r_[np.zeros(2*n), -w / max(abs(w)), np.zeros(n+k)],
                 integrality=np.r_[np.zeros(3*n), np.ones(n+k)],
                 bounds=Bounds(np.r_[np.full(n, 2e-6), np.zeros(3*n+k)],
                               np.r_[np.ones(n), ub, uc, np.ones(n+k)]),
                 constraints=[LinearConstraint(rows, -np.inf, rhs),
                              LinearConstraint(eq, target, target)],
                 options={"mip_rel_gap": .0001, "node_limit": nodes})
    if solve.x is None:
        return None
    return np.maximum(solve.x[:n], 2e-6)


def slices(data, level=.00002, nodes=1000):
    for i, j in np.argwhere(~data.known):
        w = np.where(data.known[i], data.d[i], -np.max(abs(data.d[i])))
        w[j] = 0.
        h = deep_slice(data.b, data.c, w, j, level, nodes)
        if h is not None:
            data.add(h)
    data.measure(f"slice-{level}")
    data.enrich()
