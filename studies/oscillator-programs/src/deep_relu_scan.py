"""Input-side identification for two ReLU layers. Only the query callback is used."""
from fractions import Fraction
from math import gcd

import numpy as np


SEED = 17002
DEPTH = 9
DELTA = 2.**-17


def unit(v):
    x = np.asarray(v, dtype=float)
    return x / np.linalg.norm(x)


def normalize(v, exact):
    size = max(abs(v))
    if not size:
        raise ArithmeticError("Zero normal")
    if exact:
        return np.array([Fraction(x, size) for x in v], dtype=object)
    return v / size


def intervals(query, u, v, depth):
    """Refine bent intervals along two chords. A bend need not be isolated."""
    endpoints = [u, v, -u]
    y = [query(x) for x in endpoints]
    active = [(endpoints[i], endpoints[i+1], y[i], y[i+1]) for i in range(2)]
    for level in range(depth + 1):
        next_level = []
        for l, r, a, b in active:
            m = (l + r) / 2
            c = query(m)
            gap = a + b - 2 * c
            if query.exact:
                curved = any(gap)
            else:
                curved = max(abs(gap)) > 1e-12 * max(max(abs(a)), max(abs(b)), max(abs(c)))
            if curved:
                if level == depth:
                    yield l, r, a, b, gap
                else:
                    next_level.extend([(l, m, a, c), (m, r, c, b)])
        active = next_level


def jump(query, event, directions):
    l, r, a, b, _ = event
    return np.stack([(query(r + DELTA*d) - b) - (query(l + DELTA*d) - a)
                     for d in directions], axis=1)


def signature(query, event, probes):
    """Compare projected right factors of rank-one local slope changes."""
    gap = event[-1]
    row = int(np.argmax(abs(gap)))
    diff = jump(query, event, probes)
    sig = diff[row]
    if not max(abs(sig)):
        return None
    if query.exact:
        if not np.array_equal(diff * gap[row], gap[:, None] * sig[None, :]):
            return None
        sign = 1 if next(i for i in sig if i) > 0 else -1
        divisor = gcd(*sig)
        key = tuple(sign * (i // divisor) for i in sig)
    else:
        residual = diff - np.outer(gap / gap[row], sig)
        if np.linalg.norm(residual) > 2e-6 * np.linalg.norm(diff):
            return None
        key = unit(sig)
    return key, unit(gap), row


def close(v, w, tol):
    return min(np.linalg.norm(v - w), np.linalg.norm(v + w)) < tol


def find_first(query, width, max_paths=7, seed=SEED, depth=DEPTH):
    """Recurring input signature + different output directions -> first layer."""
    rng = np.random.default_rng(seed)
    probes = rng.choice([-1., 1.], size=(5, width))
    if width < 8:
        probes = np.eye(width)
    groups, keys, progress = [], [], []
    for path in range(max_paths):
        u, v = rng.integers(-32, 33, size=(2, width)).astype(float)
        seen = 0
        clean = 0
        for event in intervals(query, u, v, depth):
            seen += 1
            result = signature(query, event, probes)
            if result is None:
                continue
            clean += 1
            key, direction, row = result
            if query.exact:
                idx = keys.index(key) if key in keys else len(keys)
            else:
                idx = next((i for i, old in enumerate(keys) if close(old, key, 2e-5)), len(keys))
            if idx == len(keys):
                keys.append(key)
                groups.append([])
            groups[idx].append((path, direction, row, event))
        accepted = [g for g in groups if any(
            t != g[0][0] and not close(w, g[0][1], 1e-4) for t, w, _, _ in g[1:])]
        progress.append(dict(events=seen, clean=clean, repeated=len(accepted), queries=query.count))
        if len(accepted) >= width:
            break
    if len(accepted) != width:
        raise ValueError(f"Could not isolate all first switches: {progress}")
    first = []
    for group in accepted:
        _, _, row, event = max(group, key=lambda a: float(max(abs(a[3][-1]))))
        change = jump(query, event, np.eye(width))
        gap = event[-1]
        if query.exact and not np.array_equal(change * gap[row], gap[:, None] * change[row]):
            raise ArithmeticError("Mixed switch in coordinate responses")
        first.append(normalize(change[row], query.exact))
    first = np.stack(first)
    # Signs are ambiguous. A positive first-axis pulse gives a nonzero output
    # when each column of B has a positive entry and C is invertible.
    inverse = np.linalg.inv(first.astype(float))
    ratios = []
    for i, x in enumerate(inverse.T):
        pos, neg = (np.linalg.norm(np.asarray(query(t), dtype=float)) for t in (x, -x))
        if max(pos, neg) == 0:
            raise ValueError("Invisible input coordinate")
        if neg > pos:
            first[i] *= -1
        ratios.append(min(pos, neg) / max(pos, neg))
    return first, dict(paths=progress, first_queries=query.count, worst_sign_ratio=max(ratios))
