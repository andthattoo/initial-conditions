"""Identify the two input-side maps recursively, and the final output rays."""
from math import gcd

import numpy as np

from deep_relu_scan import DELTA, close, find_first, normalize, signature, unit

SEED = 18002


def chord(query, x, y, depth):
    """Refine a line within the recovered all-positive first region."""
    active = [(x, y, query(x), query(y))]
    for level in range(depth + 1):
        next_level = []
        for l, r, a, b in active:
            m = (l + r) / 2
            c = query(m)
            gap = a + b - 2 * c
            curved = any(gap) if query.exact else (
                max(abs(gap)) > 1e-12 * max(max(abs(a)), max(abs(b)), max(abs(c))))
            if curved:
                if level == depth:
                    yield l, r, a, b, gap
                else:
                    next_level.extend([(l, m, a, c), (m, r, c, b)])
        active = next_level


class Recurring:
    """A direction is recurrent when its partner changes on another line."""
    def __init__(self, exact, oriented=False):
        self.exact = exact
        self.oriented = oriented
        self.groups = []
        self.keys = []

    def add(self, key, partner, path, event):
        if self.exact:
            idx = self.keys.index(key) if key in self.keys else len(self.keys)
        else:
            def same(other):
                return np.linalg.norm(key - other) < 2e-5 if self.oriented else close(key, other, 2e-5)
            idx = next((i for i, old in enumerate(self.keys) if same(old)), len(self.keys))
        if idx == len(self.keys):
            self.keys.append(key)
            self.groups.append([])
        self.groups[idx].append((path, partner, event))

    def hits(self):
        return [max(group, key=lambda a: float(max(abs(a[2][-1]))))[2]
                for group in self.groups if any(
                    t != group[0][0] and not close(w, group[0][1], 1e-4)
                    for t, w, _ in group[1:])]


def positive_paths(first, rng, limit):
    """Visit near-axis and convex-combination directions behind the first gates."""
    n = len(first)
    inv = np.linalg.inv(first.astype(float))
    points = []
    for path in range(limit + 1):
        if path % n == 0:
            order = rng.permutation(n)
        h = np.full(n, .003)
        h[order[path % n]] += 1.
        if path >= n:
            h[rng.integers(n)] += rng.uniform(.15, .95)
        # Discrete grid with room for midpoint refinements.
        x = np.rint(64 * (inv @ h) * 2**15) / 2**15
        if np.min(first.astype(float) @ x) <= .01:
            raise ValueError("Invalid interior probe")
        if points:
            yield points[-1], x
        points.append(x)


def sparse_targets(b, steps=220):
    """Approximate second-layer axis pulses via projected iterations in h>=0.

    For a zero target component, penalize only positive preactivations.
    For the targeted component, aim for a preactivation of +1.
    """
    h = np.zeros_like(b)
    v = h
    step = 1 / np.linalg.norm(b, 2)**2
    for i in range(steps):
        p = v @ b.T
        residual = np.maximum(p, 0)
        np.fill_diagonal(residual, p.diagonal() - 1)
        new = np.maximum(v - step * (residual @ b), 0)
        v = new + i / (i + 3) * (new - h)
        h = new
    return h / np.max(h, axis=1, keepdims=True) + .0001


def contrast_targets(b, weight, iterations=400):
    """Reward one gate while charging an L1 penalty for all other open gates.

    For each target i minimize ||[b_i - sum_j alpha_j b_j]_+||^2/2,
    with alpha_i=0 and 0 <= alpha_j <= weight. Its projected residual
    approaches the optimal nonnegative h for the regularized linear reward.
    """
    cap = np.full_like(b, weight)
    np.fill_diagonal(cap, 0)
    z = np.zeros_like(b)
    v = z
    step = 1 / np.linalg.norm(b, 2)**2
    best = sparse_targets(b) - .0001
    for i in range(iterations):
        h = np.maximum(b - v @ b, 0)
        new = np.clip(v + step * (h @ b.T), 0, cap)
        v = new + i / (i + 3) * (new - z)
        z = new
        scale = np.max(h, axis=1)
        valid = scale > .005
        best[valid] = h[valid] / scale[valid, None]
    return best + .0001


def interior_point(inv, h):
    # Coarsen enough to allow exact dyadic midpoint queries at depth 8.
    return np.rint(64 * (inv @ h) * 2**15) / 2**15


def inner_scan(query, first, extended=False, depth=8):
    n = len(first)
    rng = np.random.default_rng(SEED + 1)
    probes = rng.choice([-1., 1.], size=(5, n))
    incoming = Recurring(query.exact)
    outgoing = Recurring(query.exact, oriented=True)
    records = []
    inv = np.linalg.inv(first.astype(float))
    penalties = (.35, 1., 3., .15, .55) if extended else ()
    limit = 120 + n * len(penalties)
    initial = positive_paths(first, rng, limit)
    g = None
    blocks = {}
    for i in range(limit):
        if i >= 120 and (i - 120) % n == 0 and g is not None:
            targets = contrast_targets(g.astype(float) @ inv, penalties[(i - 120) // n])
            queue = []
            depth = 11
        if g is None:
            x, y = next(initial)
        else:
            if len(queue) < 2:
                queue = [interior_point(inv, h) for h in targets[rng.permutation(n)]]
            x = queue.pop()
            y = queue[-1]
            if np.min(first.astype(float) @ np.stack((x, y)).T) < .001:
                raise ValueError("Axis probe outside first region")
        count = valid = 0
        for event in chord(query, x, y, depth):
            count += 1
            witness = signature(query, event, probes)
            if witness is None:
                continue
            valid += 1
            key, direction, row = witness
            if query.exact:
                gap = event[-1]
                scale = gcd(*gap)
                out_key = tuple(v // scale for v in gap)
            else:
                out_key = direction
            if g is None:
                incoming.add(key, direction, i, event)
            if i >= 120 and g is not None:
                # Reject intervals containing a known second gate transition.
                if np.any((g.astype(float) @ event[0]) * (g.astype(float) @ event[1]) <= 0):
                    continue
            outgoing.add(out_key, unit(key), i, event)
        normals, rays = incoming.hits(), outgoing.hits()
        records.append(dict(path=i+1, events=count, clean=valid, normals=len(normals),
                            rays=len(rays), queries=query.count))
        if i % 8 == 3 or min(len(normals), len(rays)) >= n:
            print(records[-1], flush=True)
        if g is None and len(normals) == n:
            g, patches, ratio = orient(query, normals)
            blocks.update(second_sign_ratio=ratio, oriented_queries=query.count,
                          normal_paths=i + 1)
            targets = sparse_targets(g.astype(float) @ inv)
            queue = []
        if min(len(normals), len(rays)) >= n:
            break
    if len(normals) != n or len(rays) != n:
        raise ValueError(f"Incomplete or ambiguous interior scan: {records[-1]}")
    last = np.stack([normalize(e[-1], query.exact) for e in rays], axis=1)
    blocks["inner"] = records
    if extended:
        # Keep both endpoints of every last-layer witness. At least one
        # should activate its corresponding third gate.
        for x, y, fx, fy, _ in rays:
            patches.extend([(x, fx, None), (y, fy, None)])
    return g, patches, last, blocks


def jacobian(query, x, y):
    """A one-sided stencil for the local map, still in response numerator units."""
    return np.stack([query(x + DELTA*d) - y for d in np.eye(len(x))], axis=1) * int(1 / DELTA)


def orient(query, normals):
    """Recover G=B A from jumps, then use an active column of J G^-1 for sign."""
    rows, pairs = [], []
    for left, right, yl, yr, gap in normals:
        a, b = jacobian(query, left, yl), jacobian(query, right, yr)
        diff = b - a
        idx = int(np.argmax(abs(gap)))
        if query.exact and not np.array_equal(diff * gap[idx], gap[:, None] * diff[idx]):
            raise ArithmeticError("Mixed switch at inner witness")
        rows.append(normalize(diff[idx], query.exact))
        pairs.append(((left, yl, a), (right, yr, b)))
    g = np.stack(rows)
    inv = np.linalg.inv(g.astype(float))
    ratios = []
    for j, pair in enumerate(pairs):
        strengths = [np.linalg.norm(m.astype(float) @ inv[:, j]) for _, _, m in pair]
        if max(strengths) == 0:
            raise ArithmeticError("Invisible inner unit")
        x = pair[int(np.argmax(strengths))][0]
        if g[j].astype(float) @ x < 0:
            g[j] *= -1
        ratios.append(min(strengths) / max(strengths))
    return g, [p for pair in pairs for p in pair], float(max(ratios))


def recover_outer(query, extended=False):
    first, info = find_first(query, query.width, seed=SEED)
    print("First layer", info, flush=True)
    g, patches, last, blocks = inner_scan(query, first, extended)
    info.update(blocks)
    print("Recovered outer directions", query.count, "ratio", info["second_sign_ratio"], flush=True)
    return first, g, last, patches, info
