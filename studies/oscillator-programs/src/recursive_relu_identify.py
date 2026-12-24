"""Recover a three-ReLU lattice using a transcript of external queries alone."""
import argparse
from fractions import Fraction
import json
from math import lcm
from pathlib import Path

import numpy as np

from deep_relu_identify import GRID, Observations
from recursive_relu_lattice import ExactProgram, compile_turns
from recursive_relu_scan import contrast_targets, recover_outer, sparse_targets
from relu_identify import solve_exact


def push_open(h, b, j, floor=.0005):
    """Project each candidate onto h >= .0001 and b[j] h >= floor."""
    normals = b[j]
    lo = np.zeros((len(h), 1))
    hi = np.full_like(lo, 256.)
    for _ in range(40):
        mid = (lo + hi) / 2
        trial = np.maximum(h + mid * normals, .0001)
        closed = np.sum(trial * normals, axis=1, keepdims=True) < floor
        lo, hi = np.where(closed, mid, lo), np.where(closed, hi, mid)
    projected = np.maximum(h + hi * normals, .0001)
    if np.any(np.sum(projected * normals, axis=1) < floor - 1e-10):
        raise ArithmeticError("No feasible opening found")
    return projected


def seek(b, c, known, starts, steps=300):
    """Target missing pairs by maximizing an estimated third preactivation.

    Penalize other unknown edges, leave the sought edge neutral and discourage
    closing its input. These scores schedule probes only. Actual coactivity is
    always determined from the external response.
    """
    rows, cols = np.where(~known)
    w = np.where(known, c, -np.max(abs(c), axis=1, keepdims=True))
    w = np.repeat(w[rows], len(starts), axis=0)
    j = np.repeat(cols, len(starts))
    indices = np.arange(len(j)), j
    w[indices] = 0
    w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12)
    h = np.tile(starts, (len(rows), 1))
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    for k in range(steps):
        p = h @ b.T
        dr = w * (p > 0)
        dr[indices] += 2 * (p[indices] < .001)
        h = np.maximum(h + .15 / (1 + k * .1) * ((dr @ b) - h), .0001)
    h = push_open(h, b, j)
    score = np.sum(np.maximum(h @ b.T, 0) * w, axis=1)
    order = np.argsort(-score.reshape(len(rows), -1), axis=1)
    return h.reshape(len(rows), -1, len(b))[np.arange(len(rows))[:, None], order]


def local_map(query, x, y):
    """Reject stencils crossing visible boundaries. Preserve integer units."""
    for power in (11, 15, 19, 23, 27):
        offsets = np.eye(len(x)) * 2.**-power
        plus = np.stack([query(x + d) for d in offsets], axis=1)
        minus = np.stack([query(x - d) for d in offsets], axis=1)
        bend = plus + minus - 2 * y[:, None]
        if query.exact:
            straight = not np.any(bend)
        else:
            straight = np.max(abs(bend)) <= 1e-13 * max(1., max(abs(y)))
        if straight:
            return (plus - minus) * (1 << (power - 1))
    raise ArithmeticError("Failed to locate a linear neighborhood")


def observe(query, extended=False):
    a, g, d, pairs, info = recover_outer(query, extended)
    n = len(a)
    af, gf = a.astype(float), g.astype(float)
    ia, ig, id_ = (np.linalg.inv(m) for m in (af, gf, d.astype(float)))
    b = gf @ ia
    targets = sparse_targets(b)
    coverage = np.zeros((n, n), dtype=int)
    c = np.zeros((n, n))
    selected, matrices, rounds = [], [], []
    rng = np.random.default_rng(18004)
    seen = set()
    for stage in range(5):
        pool = []
        visible = coverage > 0

        def add(x, y):
            if np.min(af @ x) <= .0001:
                return
            u = gf @ x
            v = id_ @ (y.astype(float) / float(query.scale))
            m2 = u > 0
            m3 = v > 1e-7 * np.max(abs(v))
            reveal = m3[:, None] & m2
            if np.any(reveal & (coverage == 0)):
                pool.append((x, y, m2, m3, reveal))
                visible[:] |= reveal

        if stage == 0:
            for x, y, _ in pairs:
                add(x, y)
            candidates = targets
            if extended:
                candidates = np.vstack([targets] + [contrast_targets(b, p) for p in (.15, .35, 1., 3.)])
        else:
            starts = targets
            if stage > 1:
                starts = np.vstack((starts, rng.exponential(size=(64, n))**3))
            probes = seek(b, c, coverage > 0, starts)
            # Round-robin among missing pairs, best estimated scores first.
            candidates = probes[:, :8].transpose(1, 0, 2).reshape(-1, n)
        before = query.count
        for h in candidates:
            if visible.all():
                break
            x = np.rint(64 * (ia @ h) * GRID) / GRID
            if tuple(x) not in seen:
                seen.add(tuple(x))
                add(x, query(x))
        probes = query.count - before
        # Greedy cover over candidate patches. Re-measure symmetric differences.
        while np.any(visible & (coverage == 0)):
            gain = [np.count_nonzero(mask & (coverage == 0)) for *_, mask in pool]
            x, y, m2, m3, mask = pool.pop(int(np.argmax(gain)))
            new = mask & (coverage == 0)
            jac = local_map(query, x, y)
            current = id_ @ (jac.astype(float) / float(query.scale)) @ ig
            c[new] = current[new]
            coverage += mask
            selected.append(dict(x=x.tolist(), m2=m2.astype(int).tolist(),
                                 m3=m3.astype(int).tolist(), new=int(new.sum())))
            matrices.append((jac, new))
        rounds.append(dict(stage=stage, probes=probes, patches=len(selected),
                           covered=int(np.count_nonzero(coverage)), queries=query.count))
        print(rounds[-1], flush=True)
        if coverage.all():
            break
    info.update(queries=query.count, coverage=coverage.tolist(), rounds=rounds,
                selected_patches=selected, unseen=np.argwhere(coverage == 0).tolist())
    if np.any(np.sum(coverage == 0, axis=1) > 1) and not extended:
        raise ArithmeticError(f"Too many unobserved coefficients: {info['unseen']}")
    return (a, g, d), (b, c), matrices, info


def integer_rows(matrix):
    den = [lcm(*(x.denominator for x in row)) for row in matrix]
    num = np.array([[int(t * k) for t in row] for row, k in zip(matrix, den)], dtype=object)
    return num, den


def exact_maps(outer, matrices, scale):
    """Solve B A = G, then fill supported entries of C from D^-1 J G^-1."""
    a, g, d = outer
    # Clear each direction's own denominator before transposing. Mixing
    # all 32 unrelated denominators in every equation inflates elimination.
    ai, da = integer_rows(a)
    gi, dg = integer_rows(g)
    di, dd = integer_rows(d.T)
    b = solve_exact(ai.T, gi.T).T * np.asarray(da, dtype=object)
    b = b / np.asarray(dg, dtype=object)[:, None]
    eye = np.eye(len(a), dtype=int).astype(object)
    left, dl = integer_rows(solve_exact(di.T, eye) * np.asarray(dd, dtype=object)[:, None])
    right, dr = integer_rows(solve_exact(gi.T, eye) * np.asarray(dg, dtype=object)[:, None])
    # Unobserved coordinates use zero. A separate audit must justify this.
    c = np.full(a.shape, Fraction(0), dtype=object)
    for jac, mask in matrices:
        for i in np.flatnonzero(mask.any(axis=1)):
            temp = left[i] @ jac
            for j in np.flatnonzero(mask[i]):
                c[i, j] = Fraction(temp @ right[j], scale * dl[i] * dr[j])
    return a, b, c, d


def identify(query, directory, extended=False):
    outer, approx, matrices, info = observe(query, extended)
    if len(query.rows) != query.count:
        raise ValueError("Unused records")
    directory.mkdir(exist_ok=True, parents=True)
    if query.exact:
        maps = exact_maps(outer, matrices, query.scale)
        ExactProgram.from_maps(*maps).save(directory / "exact_ring.json")
    else:
        maps = outer[0], *approx, outer[2]
    compile_turns(*(m.astype(float) for m in maps)).save(directory / "oscillator.npz")
    (directory / "scan.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(query.mode, "exported. Unobserved entries", info["unseen"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("observations", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    identify(Observations.load(args.observations), args.directory)
