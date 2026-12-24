"""All-input, post-extraction certificates for a fourth hidden ReLU.

Write x = relu(B h), h >= 0. First try an unrestricted x >= 0 certificate.
On failure, search a partition of the B gates and positive-weight C gates.
The branch inequalities give B h <= x <= U h with U[i] equal to B[i],
zero or max(B[i],0) on active, inactive or undecided B gates respectively.

Bound the final preactivation by q x + theta T x. Here q uses exact signed
C rows on active gates, zero on inactive gates, and positive parts of rows
on undecided positive-weight gates. Negative-weight gates use coefficients
0 <= theta <= 1 on their signed rows. Additional T rows are nonnegative on
the current cone, with unbounded nonnegative multipliers. A sufficient
certificate is a,d >= 0 satisfying

    q + theta T + a - d <= 0,       d U - a B <= 0.

These are the coefficients of x,h after adding a(x-Bh) + d(Uh-x).
LP solutions only propose witnesses and split sites. Every accepted leaf
uses exact integer or rational arithmetic. A failed search is inconclusive.
"""
from fractions import Fraction
from operator import index
from time import monotonic

import numpy as np
from scipy.optimize import linprog

import adaptive_bound as shallow


_SECONDS = 48
_MAX_NODES = 12000


def _input(b, c, w):
    c, w = shallow._input(c, w)
    b = np.asarray(b, dtype=object)
    if b.ndim != 2 or not b.size or len(b) != c.shape[1]:
        raise ValueError("Incompatible B and C")
    return shallow._rational(b), c, w


def _check(q, t, b, u, dq, db, negatives, result):
    """Round dual variables and increase d to absorb any positive x residual."""
    z = np.maximum(result.x[:-1], 0)
    z[:negatives] = np.minimum(z[:negatives], 1)
    if not np.isfinite(z).all():
        return None
    r = 1 << 52
    integers = np.array([round(float(v) * r) for v in z], dtype=object)
    theta, a, d = np.split(integers, [len(t), len(t) + len(b)])
    if (integers < 0).any() or (theta[:negatives] > r).any():
        return None
    rx = r * q + theta @ t + dq * (a - d)
    # d' = d/r + max(rx,0)/(r*dq) remains nonnegative and ensures
    # every x coefficient is nonpositive. Check the resulting h coefficients.
    rh = dq * (d @ u - a @ b) + np.maximum(rx, 0) @ u
    if rh.max() <= 0:
        return float(Fraction(-rh.max(), r * dq * db))

    # Zero-margin optima sometimes require e.g. a multiplier of exactly 1/3.
    # Reconstruct a vertex from the LP's tight coordinates in integer units.
    eye = np.eye(len(b), dtype=object) * dq
    terms = np.block([[t, np.zeros((len(t), b.shape[1]), dtype=object)],
                      [eye, -b], [-eye, u]])
    base = np.concatenate((q, np.zeros(b.shape[1], dtype=object)))
    try:
        v = shallow._vertex(base, terms, negatives, z, np.argsort(result.slack))
    except ValueError:
        return None
    if (v < 0).any() or (v[:negatives] > 1).any():
        return None
    residual = base + v @ terms
    if residual.max() <= 0:
        return float(-Fraction(residual[len(b):].max()) / db)
    return None


def _solve(q, t, b, u, negatives, seconds):
    """Maximize h-coordinate clearance. Marginals supply a relaxed (x,h)."""
    m, n = b.shape
    eye = np.eye(m)
    a = np.block([[t.T, eye, -eye, np.zeros((m, 1))],
                  [np.zeros((n, len(t))), -b.T, u.T, np.ones((n, 1))]])
    bounds = [(0, 1)] * negatives + [(0, None)] * (len(t) + 2*m - negatives)
    result = linprog([0] * len(bounds) + [-1], A_ub=a,
                     b_ub=np.concatenate((-q, np.zeros(n))),
                     bounds=bounds + [(None, 1)], method="highs-ds",
                     options={"time_limit": max(0.001, seconds)})
    if not result.success:
        raise ValueError("No LP solution within search budget")
    return result


class OpenCone(ValueError):
    """A failed bound can supply a candidate input in the inferred coordinates."""
    def __init__(self, h):
        super().__init__("No exact upper bound at a deep proof leaf")
        self.point = h


def _branch(b, c, w, j, budget):
    """Certify one row on C[j] x >= 0, or everywhere when j is None."""
    b, db = shallow._integer_rows(b)
    rows = w[:, None] * c
    other = w.copy()
    if j is not None:
        # Source j is active, including when its weight is negative.
        rows = np.vstack((rows, (max(abs(w)) or Fraction(1)) * c[j]))
        other[j] = 0
    rows, dq = shallow._integer_rows(rows)
    fixed = np.zeros(len(b), dtype=object) if j is None else rows[j]
    pos = rows[:len(w)][other > 0]
    neg = rows[:len(w)][other < 0]
    terms = neg if j is None else np.vstack((neg, rows[-1]))
    bf = np.asarray(b / db, dtype=float)
    pf = np.asarray(pos / dq, dtype=float)
    stack = [({}, {})]
    leaves = b_splits = c_splits = calls = 0
    clearance = float("inf")
    while stack:
        remaining = budget["deadline"] - monotonic()
        if remaining <= 0 or budget["nodes"] >= _MAX_NODES:
            raise ValueError("Deep proof budget exhausted")
        budget["nodes"] += 1
        bs, cs = stack.pop()
        u = np.maximum(b, 0)
        p = np.maximum(pos, 0)
        for i, active in bs.items():
            u[i] = b[i] if active else 0
        for i, active in cs.items():
            p[i] = pos[i] if active else 0
        q = fixed + p.sum(axis=0)
        t = terms
        if cs:
            # On the corresponding side, each signed row is nonnegative.
            signs = [pos[i] if active else -pos[i] for i, active in cs.items()]
            t = np.vstack((terms, *signs))
        result = _solve(np.asarray(q / dq, dtype=float),
                        np.asarray(t / dq, dtype=float), bf,
                        np.asarray(u / db, dtype=float), len(neg), remaining)
        calls += 1
        if result.x[-1] >= -1e-8:
            bound = _check(q, t, b, u, dq, db, len(neg), result)
            if bound is not None:
                leaves += 1
                clearance = min(clearance, bound)
                continue

        # Branch where the relaxed primal gains the most from ignoring a
        # ReLU identity. The two closed half-spaces cover the parent cone.
        x, h = np.split(-result.ineqlin.marginals, [len(b)])
        d = result.x[len(t) + len(b):-1]
        bgap = (x - np.maximum(bf @ h, 0)) * (d + 1e-8)
        cgap = np.maximum(pf, 0) @ x - np.maximum(pf @ x, 0)
        bgap[list(bs)] = 0
        cgap[list(cs)] = 0
        if max(bgap.max(), cgap.max(initial=0)) <= 1e-13:
            raise OpenCone(h)
        if bgap.max() >= cgap.max(initial=0):
            i = int(bgap.argmax())
            b_splits += 1
            for active in (False, True):
                stack.append(({**bs, i: active}, cs))
        else:
            i = int(cgap.argmax())
            c_splits += 1
            for active in (False, True):
                stack.append((bs, {**cs, i: active}))
    return dict(source=j, subsets=leaves, inequalities=leaves * sum(b.shape),
                min_clearance=clearance, lp_calls=calls,
                b_splits=b_splits, c_splits=c_splits, method="branch")


def _budget():
    return dict(deadline=monotonic() + _SECONDS, nodes=0)


def prove_deep_dead(b, c, w):
    """Prove w @ relu(C @ relu(B @ h)) <= 0 for every h >= 0."""
    b, c, w = _input(b, c, w)
    budget = _budget()
    try:
        return dict(shallow.prove_dead(c, w), method="unrestricted")
    except ValueError:
        return shallow._summary([_branch(b, c, w, None, budget)], method="deep")


def prove_deep_row(b, c, w, missing, replacements=None):
    """Prove equal gated rows after jointly replacing the indicated entries."""
    b, c, w = _input(b, c, w)
    budget = _budget()
    missing = list(map(index, missing))
    if len(set(missing)) != len(missing) or any(j < 0 or j >= len(w) for j in missing):
        raise ValueError("Invalid or duplicate missing source index")
    values = np.asarray([0] * len(missing) if replacements is None else replacements,
                        dtype=object)
    if values.shape != (len(missing),):
        raise ValueError("Expected one replacement per missing index")
    other = w.copy()
    other[missing] = shallow._rational(values)
    try:
        return dict(shallow.prove_row(c, w, missing, replacements=values),
                    method="unrestricted")
    except ValueError:
        pass
    changed = [j for j in missing if other[j] != w[j]]
    candidates = []
    if (w > other).any():
        candidates.append(("teacher", w))
    if (other > w).any():
        candidates.append(("replacement", other))
    cones, inactive = [], []
    for j in changed:
        if (c[j] <= 0).all():
            inactive.append(j)
            continue
        # If no axis activates the changed source, try proving it globally off.
        if (c[j] @ np.maximum(b, 0) <= 0).all():
            try:
                proof = shallow.prove_dead(b, c[j])
            except ValueError:
                pass
            else:
                inactive.append(j)
                cones.append(dict(proof["cones"][0], source=j, method="source_dead"))
                continue
        for name, row in candidates:
            try:
                proof = dict(shallow._cone(c, row, j), method="unrestricted")
            except ValueError:
                proof = _branch(b, c, row, j, budget)
            cones.append(dict(proof, row=name))
    return shallow._summary(cones, changed=changed, inactive_sources=inactive,
                            method="deep")
