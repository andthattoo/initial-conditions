"""Recover fragments of the wide fourth layer from isolated logit slope jumps."""
from fractions import Fraction
from math import lcm

import numpy as np
from scipy.linalg import qr

from deep_relu_scan import jump, DELTA
from fourth_exact import solve_column
from fourth_scan import inverse_right
from recursive_relu_identify import integer_rows


def eligible(group, g, c):
    candidates = []
    for event in group:
        x, y = event[:2]
        u, v = g @ x, g @ y
        second = u > 0
        third = c @ np.maximum(u, 0) > 0
        if np.array_equal(second, v > 0) and np.array_equal(third, c @ np.maximum(v, 0) > 0):
            candidates.append((event, second, third))
    return candidates


def slope(query, event, right, den):
    gap = event[-1]
    k = np.argmax(abs(gap))
    diff = jump(query, event, np.eye(len(right)))
    if not any(diff[k]) or not np.array_equal(diff * gap[k], gap[:, None] * diff[k]):
        return None
    raw = right @ (diff[k] * int(np.sign(gap[k]) / DELTA))
    return np.array([Fraction(r, d * query.scale) for r, d in zip(raw, den)], dtype=object)


def fragments(query, g, c, groups):
    right, den = inverse_right(g)
    ci, dc = integer_rows(c)
    dc = np.asarray(dc, dtype=object)
    cf = c.astype(float)
    e = np.stack(list(groups), axis=1)
    d = np.full((len(groups), len(g)), Fraction(0), dtype=object)
    known = np.zeros_like(d, dtype=bool)
    for i, group in enumerate(groups.values()):
        candidates = eligible(group, g.astype(float), cf)
        filled = known[i]
        while candidates and not filled.all():
            ranking = []
            for j, (_, m, h) in enumerate(candidates):
                n = np.count_nonzero(h & ~filled)
                if n and (not filled.any() or (filled & h).any()) and m.sum() >= n + int(filled.any()):
                    ranking.append((n, m.sum(), -j))
            if not ranking:
                break
            event, m, h = candidates.pop(-max(ranking)[-1])
            new, old = h & ~filled, h & filled
            t = slope(query, event, right, den)
            if t is None or any(t[~m]):
                continue
            block = cf[new][:, m]
            _, r, piv = qr(block, mode="economic", pivoting=True)
            if np.min(abs(r.diagonal())) < 1e-10:
                continue
            cols = np.flatnonzero(m)[piv[:new.sum()]]
            offset = d[i, old] @ c[old] if old.any() else np.zeros(len(c), dtype=object)
            for s in ((1, -1) if old.any() else (1,)):
                rhs = s*t[cols] - offset[cols]
                scale = lcm(*(v.denominator for v in rhs))
                rhs = np.array([int(v * scale) for v in rhs], dtype=object)
                sol = solve_column(ci[new][:, cols].T, rhs) * dc[new] / scale
                if np.array_equal(sol @ c[new][:, m] + offset[m], s*t[m]):
                    d[i, new] = sol
                    filled[new] = True
                    break
    return d, e, known
