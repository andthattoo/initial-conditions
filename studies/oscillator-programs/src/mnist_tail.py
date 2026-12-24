"""Lift switch fragments to signed, exact rows despite a 10 by 32 readout."""
from math import lcm

import numpy as np
from scipy.linalg import qr

from deep_relu_identify import GRID
from fourth_complete import steer
from fourth_exact import solve_column
from recursive_relu_identify import integer_rows
from recursive_relu_scan import interior_point


def design(v, e, i, j, mask):
    """For each missing (i,j), the column is m_i v_j times output ray i."""
    return ((v[:, j] * mask[:, i])[:, None, :] * e[None, :, i]).reshape(-1, len(i))


def solve_missing(g, c, d, e, known, estimate, x, v, y, scale):
    i, j = np.where(~known)
    if not len(i):
        return d
    mask = v @ estimate.T > 0
    matrix = design(v, e.astype(float), i, j, mask)
    norms = np.linalg.norm(matrix, axis=0)
    if np.any(norms == 0):
        raise ArithmeticError("Unexposed fourth coefficient")
    _, r, p = qr((matrix / norms).T, pivoting=True, mode="economic")
    if len(r) < len(i) or min(abs(r.diagonal())) < 1.e-10:
        raise ArithmeticError("Dependent tail observations")
    samples, outputs = np.divmod(p[:len(i)], e.shape[0])
    # Work in integer coordinates per third gate and per output ray.
    gi, dg = integer_rows(g)
    ci, dc = integer_rows(c / np.asarray(dg, dtype=object))
    ei, de = integer_rows(e.T)
    z = np.rint(x[samples] * GRID).astype(np.int64).astype(object)
    u = np.maximum(np.maximum(z @ gi.T, 0) @ ci.T, 0)
    units = np.outer(np.asarray(de, dtype=object), np.asarray(dc, dtype=object)) * GRID
    fixed = (d * scale) / units
    m = mask[samples]
    rays = ei.T[outputs]
    rhs = y[samples, outputs] - np.sum((u @ fixed.T) * m * rays, axis=1)
    mat = u[:, j] * m[:, i] * rays[:, i]
    den = lcm(*(x.denominator for x in rhs))
    sol = solve_column(mat, np.array([int(x * den) for x in rhs], dtype=object))
    out = d.copy()
    out[i, j] = sol * units[i, j] / (den * scale)
    return out


def orient(v, y, d, e):
    """2 f(v) - E |D v| is linear. Approximate missing entries by zero here."""
    z = v @ d.T
    m = (z[:, None, :] * e[None, :, :]).reshape(-1, len(d))
    coef = np.linalg.lstsq(m, (2*y - abs(z) @ e.T).ravel(), rcond=None)[0]
    return np.sign(coef).astype(int), float(np.max(abs(abs(coef) - 1)))


def target(a, b, c, d, groups, known, rng, starts=48):
    """Seed each search at observed switches and at random positive states."""
    i, j = np.where(~known)
    anchors = [np.stack([a @ ev[0] for ev in group]) for group in groups.values()]
    h = np.vstack([anchors[k][rng.integers(len(anchors[k]), size=starts)] for k in i])
    h[1::2] = rng.exponential(size=h[1::2].shape)**2
    w = np.where(known, d, -np.max(abs(d), axis=1, keepdims=True))
    weights = np.repeat(w[i], starts, axis=0)
    jj = np.repeat(j, starts)
    weights[np.arange(len(weights)), jj] = -.1
    poses, scores = steer(b, c, weights, jj, h)
    order = np.argsort(-scores.reshape(-1, starts), axis=1)[:, :8]
    chosen = (order + np.arange(len(i))[:, None]*starts).ravel()
    return poses[chosen]


def estimate_masks(v, y, d, e, known):
    """Damped Gauss-Newton on the missing entries only, used to select equations."""
    i, j = np.where(~known)
    estimate = d.copy()
    reg = 1.e-4
    for step in range(40):
        z = v @ estimate.T
        residual = y - np.maximum(z, 0) @ e.T
        err = np.linalg.norm(residual)
        if err < 1.e-8:
            return estimate, step
        mat = design(v, e, i, j, z > 0)
        gram, rhs = mat.T @ mat, mat.T @ residual.ravel()
        for _ in range(15):
            trial = estimate.copy()
            trial[i, j] += np.linalg.solve(gram + reg*np.eye(len(i)), rhs)
            if np.linalg.norm(y - np.maximum(v @ trial.T, 0) @ e.T) < err:
                estimate = trial
                reg *= .2
                break
            reg *= 10.
        else:
            break
    raise ArithmeticError("Failed to determine the fourth activation patterns")


def complete(query, a, g, c, d, e, groups, known, info):
    af, gf, cf, ef = [m.astype(float) for m in (a, g, c, e)]
    ia = np.linalg.inv(af)
    rng = np.random.default_rng(21004)

    def sample(h):
        x = np.stack([interior_point(ia, u) for u in h])
        if np.min(af @ x.T) <= 0:
            raise ValueError("Invalid first mask")
        v = np.maximum(np.maximum(x @ gf.T, 0) @ cf.T, 0)
        return x, v, np.stack([query(p) for p in x])

    h = rng.exponential(size=(1500, len(a)))**rng.uniform(.4, 4, (1500, 1))
    x, v, y = sample(np.maximum(h / np.max(h, axis=1, keepdims=True), .0001))
    signs, error = orient(v, y.astype(float) / float(query.scale), d.astype(float), ef)
    d = d * signs.astype(object)[:, None]
    info.update(sign_error=error, sign_probes=len(x))
    if known.all():
        return d
    extra = target(af, gf @ ia, cf, d.astype(float), groups, known, rng)
    x, v, y = [np.vstack(pair) for pair in zip((x, v, y), sample(extra))]
    estimate, steps = estimate_masks(v, y.astype(float) / float(query.scale), d.astype(float), ef, known)
    info.update(target_probes=len(extra), mask_iterations=steps,
                exact_equations=int(np.count_nonzero(~known)))
    return solve_missing(g, c, d, e, known, estimate, x, v, y, query.scale)
