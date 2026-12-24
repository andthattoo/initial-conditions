"""Identify the input planes, then adaptively chase unexplained output components."""
from math import gcd

import numpy as np
from scipy.optimize import linprog

from deep_relu_scan import find_first, normalize, signature, unit
from recursive_relu_scan import (SEED, Recurring, chord, interior_point,
                                 orient, positive_paths, sparse_targets)


def recover_prefix(query):
    """Stop the repeated-normal scan as soon as both input-side maps are known."""
    n = query.width
    a, info = find_first(query, n, seed=SEED)
    rng = np.random.default_rng(SEED + 1)
    probes = rng.choice([-1., 1.], size=(5, n))
    incoming = Recurring(True)
    events = []
    for path, (x, y) in enumerate(positive_paths(a, rng, 120), start=1):
        for event in chord(query, x, y, 8):
            witness = signature(query, event, probes)
            if witness is not None:
                key, direction, _ = witness
                incoming.add(key, direction, path, event)
                events.append(event)
        hits = incoming.hits()
        if len(hits) >= n:
            break
    if len(hits) != n:
        raise ValueError("Incomplete or ambiguous input directions")
    g, patches, ratio = orient(query, hits)
    info.update(normal_paths=path, prefix_queries=query.count, second_sign_ratio=ratio)
    return a, g, patches, events, info


def concentrated(b, rng, batch):
    """Choose one-axis targets with a randomized cost on other positive signals.

    Minimize a weighted sum of ReLU(B h) and a small input cost subject
    to h >= 0 and b_i h >= 1. The target's own cost is constant at optimum.
    """
    n = len(b)
    constraints = np.block([[b, -np.eye(n)], [np.zeros((1, n)), np.zeros((1, n))]])
    rhs = np.r_[np.zeros(n), -1.]
    for j in rng.permutation(n):
        constraints[-1, :n] = -b[j]
        costs = np.ones(n) if batch == 0 else np.exp(rng.uniform(-3., 3., n))
        result = linprog(np.r_[np.full(n, .002), costs], A_ub=constraints, b_ub=rhs,
                         method="highs-ds")
        if not result.success:
            raise ValueError(result.message)
        h = result.x[:n]
        yield h / h.max() + .0001


class Rays:
    """Collect oriented last-layer rays in fixed second-gate regions."""
    def __init__(self, g):
        self.g = g.astype(float)
        self.rays = {}
        self.basis = np.empty((len(g), 0))

    def add(self, event):
        x, y, fx, fy, gap = event
        # Identical signs at both ends imply identical signs along the chord.
        if np.any((self.g @ x) * (self.g @ y) <= 0):
            return False
        divisor = gcd(*gap)
        key = tuple(v // divisor for v in gap)
        if key in self.rays:
            return False
        if self.residual(gap) < 1e-8:
            return False
        self.rays[key] = event
        self.basis = np.linalg.qr(np.stack([unit(k) for k in self.rays], axis=1))[0]
        return True

    def residual(self, response):
        v = response.astype(float)
        scale = np.linalg.norm(v)
        if not scale:
            return 0.
        v /= scale
        return float(np.linalg.norm(v - self.basis @ (self.basis.T @ v)))


def discover(query):
    if not query.exact:
        raise ValueError("Requires exact external observations")
    a, g, patches, events, info = recover_prefix(query)
    n = len(a)
    rays = Rays(g)
    for event in events:
        rays.add(event)
    ia = np.linalg.inv(a.astype(float))
    b = g.astype(float) @ ia
    rng = np.random.default_rng(19001)
    probes = rng.choice([-1., 1.], size=(5, n))
    history = []
    print("Prefix", query.count, "rays", len(rays.rays), flush=True)

    def visit(points, label):
        candidates = []
        before = len(rays.rays)
        for h in points:
            x = interior_point(ia, h)
            if np.min(a.astype(float) @ x) <= .0001:
                raise ArithmeticError("Nonpositive prefix")
            y = query(x)
            candidates.append((x, y))
            patches.append((x, y, None))
        paths = 0
        peak = 0.
        while candidates and len(rays.rays) < n and paths < 5:
            values = [rays.residual(y) for x, y in candidates]
            peak = max(peak, max(values))
            if max(values) < 1e-9:
                break
            # Alternate a low-residual destination and a generic interior one.
            destination = candidates[int(np.argmin(values))][0]
            x, _ = candidates.pop(int(np.argmax(values)))
            y = destination if paths % 2 == 0 else interior_point(ia, rng.uniform(.05, 1., n))
            paths += 1
            for event in chord(query, x, y, 11):
                if rays.residual(event[-1]) < 1e-9:
                    continue
                if signature(query, event, probes) is not None:
                    rays.add(event)
        history.append(dict(batch=label, paths=paths, peak_residual=peak,
                            gained=len(rays.rays)-before, rays=len(rays.rays),
                            queries=query.count))
        if paths or len(history) < 4:
            print(history[-1], flush=True)

    visit(sparse_targets(b), "axis")
    for batch in range(4):
        if len(rays.rays) == n:
            break
        visit(concentrated(b, rng, batch), f"cost-{batch}")
    # The residual can vanish on a whole batch. Vary the linear costs
    # independently of which preceding batches required refinement.
    extra = np.random.default_rng(19002)
    for batch in range(64):
        if len(rays.rays) == n:
            break
        visit(concentrated(b, extra, batch), f"explore-{batch}")
    for x, y, fx, fy, _ in rays.rays.values():
        patches.extend([(x, fx, None), (y, fy, None)])
    d = np.stack([normalize(e[-1], True) for e in rays.rays.values()], axis=1)
    info.update(discovery=history, output_directions=d.shape[1], direction_queries=query.count)
    return (a, g, d), patches, info
