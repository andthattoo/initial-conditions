"""An alternative to requiring every second gate to be simultaneously positive."""
from fractions import Fraction
from itertools import combinations

import numpy as np
from scipy.optimize import linprog, milp, Bounds, LinearConstraint

from recursive_relu_identify import integer_rows, local_map
from relu_identify import solve_exact


def impossible(a, g):
    """Certify that no h >= 0 can make every component of B h positive."""
    ai, da = integer_rows(a)
    gi, dg = integer_rows(g)
    b = solve_exact(ai.T, gi.T).T * np.asarray(da, dtype=object)
    b = b / np.asarray(dg, dtype=object)[:, None]
    r = linprog(np.ones(len(b)), b.astype(float).T, -np.ones(len(b)))
    if not r.success:
        return None
    y = np.array([Fraction(float(v)) for v in r.x], dtype=object)
    if np.min(y) < 0 or np.max(y @ b) >= 0:
        return None
    return dict(multipliers=r.x.tolist(), clearance=float(-np.max(y @ b)))


def select_mask(b, eps=.001):
    """Minimize the number of closed gates at a chosen positive margin."""
    n = len(b)
    result = milp(np.r_[np.zeros(n), np.ones(n)],
                  integrality=np.r_[np.zeros(n), np.ones(n)],
                  bounds=Bounds(np.r_[np.full(n, eps), np.zeros(n)], np.ones(2*n)),
                  constraints=[
                      LinearConstraint(np.c_[b, -np.diag(b.min(1)-eps)], eps, np.inf),
                      LinearConstraint(np.r_[np.ones(n), np.zeros(n)], 1, 1)])
    if not result.success:
        raise ValueError("No second-layer mask at this margin")
    return b @ result.x[:n] > 0


def masked_region(b, rng, rounds):
    mask = select_mask(b)
    sign = np.where(mask, 1., -1.)
    n = len(b)
    for k in range(rounds):
        for j in rng.permutation(np.flatnonzero(mask)):
            weights = np.ones(n) if k == 0 else np.exp(rng.uniform(-4, 4, n))
            rhs = np.full(n, .0001)
            rhs[j] = 1.
            result = linprog(weights @ (b*sign[:, None]) + .001,
                             -b*sign[:, None], -rhs, bounds=(.0001, None))
            if not result.success:
                raise ValueError("Infeasible mask")
            yield result.x


def orient_masked(query, bank, g, x):
    """Infer the missing derivative columns by maximizing the number of closed gates."""
    jac = local_map(query, x, query(x)).astype(float) / float(query.scale)
    c = np.array(bank.rows, dtype=float)
    gf = g.astype(float)
    ci = np.linalg.inv(c)
    z = gf @ x
    basis = ci[z < 0, :]
    part = jac @ np.linalg.inv(gf) @ ci
    # True downstream derivative is part + U @ basis. On inactive units
    # this matrix is zero. Infer U from a minimal subset, score all columns.
    best = None
    print("Recovering hidden slopes with", len(basis), "closed second gates", flush=True)
    for ids in combinations(range(len(z)), len(basis)):
        try:
            u = np.linalg.solve(basis[:, ids].T, -part[:, ids].T).T
        except np.linalg.LinAlgError:
            continue
        closed = np.linalg.norm(part + u @ basis, axis=0) < 1e-8
        if best is None or sum(closed) > sum(best):
            best = closed
    if sum(best) <= len(basis):
        raise ValueError("No redundant closed-column constraints for orientation")
    return np.where(best, -1, 1) * np.sign(c @ np.maximum(z, 0)).astype(int)
