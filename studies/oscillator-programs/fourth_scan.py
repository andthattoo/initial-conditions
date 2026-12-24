"""Identify the third set of hyperplanes and output rays from external data."""
from fractions import Fraction
from math import gcd

import numpy as np
from scipy.optimize import linprog

from adaptive_discover import recover_prefix
from adaptive_discover import concentrated
from adaptive_identify import maximize
from deep_relu_scan import jump, normalize
from recursive_relu_identify import integer_rows
from recursive_relu_scan import chord, interior_point, sparse_targets
from relu_identify import solve_exact


def bits(v):
    """Bit length of a primitive signed integer direction."""
    return (max(abs(v)) // gcd(*v)).bit_length()


def full_region(b, rng, rounds):
    """Favor one of the second gates while requiring all to be open."""
    n = len(b)
    for k in range(rounds):
        for j in rng.permutation(n):
            weights = np.ones(n) if k == 0 else np.exp(rng.uniform(-4, 4, n))
            rhs = np.full(n, .0001)
            rhs[j] = 1.
            result = linprog(weights @ b + .001, -b, -rhs, bounds=(.0001, None),
                             method="highs-ds")
            if not result.success:
                raise ValueError("No accessible all-open second region")
            yield result.x


def scan_all(query, a, g, rounds=2, regions=full_region):
    ia = np.linalg.inv(a.astype(float))
    b = g.astype(float) @ ia
    rng = np.random.default_rng(20002)
    n = len(a)
    points, normals, rays, events = [], {}, {}, []
    probes = rng.choice([-1., 1.], size=(4, n))
    for k, h in enumerate(regions(b, rng, rounds)):
        x = interior_point(ia, h)
        if min(np.min(a.astype(float) @ x), np.min(abs(g.astype(float) @ x))) < .0001:
            raise ArithmeticError("Nonpositive prefix")
        if k and np.any((g.astype(float) @ points[0]) * (g.astype(float) @ x) <= 0):
            raise ArithmeticError("Inconsistent second-gate mask")
        points.append(x)
        if k:
            for e in chord(query, points[-2], x, 9):
                gap = e[-1]
                width = bits(gap)
                if width < 90:
                    rays[tuple(normalize(gap, True))] = e
                if 90 <= width < 148:
                    row = np.argmax(abs(gap))
                    v = jump(query, e, probes)[row]
                    if any(v):
                        u = normalize(v, True)
                        key = tuple(u if next(x for x in u if x) > 0 else -u)
                        normals[key] = e
                events.append(e)
        if k%10 == 1:
            print("full", k, len(normals), len(rays), query.count, flush=True)
    return points, list(normals.values()), rays, events


def inverse_right(g):
    gi, dg = integer_rows(g)
    eye = np.eye(len(g), dtype=int).astype(object)
    return integer_rows(solve_exact(gi.T, eye) * np.asarray(dg, dtype=object)[:, None])


class Fragments:
    def __init__(self, g):
        self.right, self.den = inverse_right(g)
        self.g = g.astype(float)
        self.rows = []
        self.evidence = []
        self.bad = 0
        self.lock_order = False

    def add(self, query, e):
        x, y, fx, fy, gap = e
        u, v = self.g @ x, self.g @ y
        mask = u > 0
        if not np.array_equal(mask, v > 0) or mask.sum() < 3:
            return
        if any(np.all((r != 0) | ~mask) and
               (r.astype(float) @ np.maximum(u, 0)) * (r.astype(float) @ np.maximum(v, 0)) < 0
               for r in self.rows):
            return
        row = np.argmax(abs(gap))
        diff = jump(query, e, np.eye(len(x)))
        direction = diff[row]
        if not np.array_equal(diff * gap[row], gap[:, None] * direction) or not any(direction):
            self.bad += 1
            return
        raw = self.right @ direction
        if not np.array_equal(raw != 0, mask):
            self.bad += 1
            return
        z = np.array([Fraction(num, den) for num, den in zip(raw, self.den)], dtype=object)
        self.merge(z, e)

    def merge(self, z, e):
        target = None
        evidence = [e]
        # Align the arbitrary signs and scales on exact pairwise ratios.
        for idx in reversed(range(len(self.rows))):
            r = self.rows[idx]
            shared = np.flatnonzero((r != 0) & (z != 0))
            if len(shared) < 2:
                continue
            j = shared[0]
            ratio = z[j] / r[j]
            if z[shared[1]] != ratio * r[shared[1]]:
                continue
            if any(z[k] != ratio * r[k] for k in shared):
                raise ValueError("Inconsistent overlapping fragments")
            missing = z == 0
            z[missing] = ratio * r[missing]
            self.rows.pop(idx)
            target = idx
            evidence.extend(self.evidence.pop(idx))
        norm = max(abs(z))
        if target is None or not self.lock_order:
            target = len(self.rows)
        self.rows.insert(target, np.array([v / norm for v in z], dtype=object))
        self.evidence.insert(target, evidence)


def follow(query, a, g, events, full, rounds=2):
    points, ns, rays, ev = full
    n = len(g)
    bank = Fragments(g)
    ia = np.linalg.inv(a.astype(float))
    b = g.astype(float) @ ia
    rng = np.random.default_rng(20003)

    def add(e):
        size = bits(e[-1])
        if size < 90:
            rays[tuple(normalize(e[-1], True))] = e
        elif size < 148:
            bank.add(query, e)

    def stats(i):
        print(i, "rows", len(bank.rows), "rays", len(rays), "bad", bank.bad,
              "hits", np.count_nonzero(bank.rows), query.count, flush=True)

    for e in ns + events:
        add(e)
    stats(-1)
    for k in range(rounds):
        targets = sparse_targets(b) if k == 0 else concentrated(b, rng, k-1)
        for j, h in enumerate(targets):
            x = interior_point(ia, h)
            for e in chord(query, x, points[rng.integers(len(points))], 9):
                add(e)
            if j%8 == 7:
                stats(k*n+j)
    # The initial discovery phase prioritizes accumulated fragments at the
    # tail. Once indexed, keep identities stable for targeted completion.
    bank.lock_order = True
    return bank, rays


def refine(query, a, g, bank, rays, rounds=2):
    """Target a missing coordinate near its gate boundary, retaining its sign."""
    ia = np.linalg.inv(a.astype(float))
    b = g.astype(float) @ ia
    rng = np.random.default_rng(20004)
    n = len(b)
    records = []
    for stage in range(rounds):
        start = query.count
        samples = []
        for i, j in np.argwhere(np.array(bank.rows) == 0):
            w = bank.rows[i].astype(float)
            if w[j]:
                continue
            sign = 1 if w.sum() < 0 else -1
            base = np.where(w != 0, sign * w, -1.5)
            base[j] = 0.
            level = (.0001, .001, .01)[stage]
            h = maximize(b, base, j, level)
            if h is None:
                continue
            h = h + rng.uniform(-5e-7, 5e-7, n)
            # Cross the estimated switch while keeping the source active.
            if sign * w @ np.maximum(b @ h, 0) <= 0:
                continue
            others = rng.exponential(size=(256, n))
            others *= rng.uniform(size=others.shape) > .5
            others += .002
            others /= others.sum(axis=1, keepdims=True)
            z = others @ b.T
            score = -sign * np.maximum(z, 0) @ w
            score[z[:, j] < level] = -np.inf
            if score.max() <= 0:
                continue
            v = others[score.argmax()]
            # Locate the first transition of this estimated preactivation.
            lo, hi = h, v
            for _ in range(20):
                mid = (lo + hi) / 2
                if sign * w @ np.maximum(b @ mid, 0) > 0:
                    lo = mid
                else:
                    hi = mid
            for delta in (.001, .02, 1.):
                x = interior_point(ia, lo + delta * (h - lo))
                y = interior_point(ia, hi + delta * (v - hi))
                for e in chord(query, x, y, 7):
                    size = bits(e[-1])
                    if size < 90:
                        rays[tuple(normalize(e[-1], True))] = e
                    elif size < 148:
                        bank.add(query, e)
                if bank.rows[i][j]:
                    break
            samples.append(h)
        records.append(dict(round=stage, probes=len(samples), queries=query.count-start,
                            covered=int(np.count_nonzero(bank.rows)), rays=len(rays)))
        print(records[-1], flush=True)
        if np.count_nonzero(bank.rows) == n*n:
            break
    return records
