"""Identify the third map from an adaptive transcript and compile both local programs."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from adaptive_discover import discover
from deep_relu_identify import GRID, Observations
from recursive_relu_identify import exact_maps, local_map, seek
from recursive_relu_lattice import ExactProgram, compile_turns
from recursive_relu_scan import contrast_targets, sparse_targets


def maximize(b, w, j, level):
    """Maximize w @ ReLU(B h) on the simplex sliced at B[j] h = level.

    Only positively rewarded gates require a binary variable. Epigraph
    constraints are sufficient for negatively rewarded ReLUs.
    """
    n = len(b)
    pos = np.flatnonzero(w > 0)
    k = len(pos)
    lo, hi = b.min(axis=1), b.max(axis=1)
    eye = np.eye(n)
    rows = np.block([[b, -eye, np.zeros((n, k))],
                     [np.zeros((k, n)), eye[pos], -np.diag(hi[pos])],
                     [-b[pos], eye[pos], -np.diag(lo[pos])]])
    rhs = np.r_[np.zeros(n + k), -lo[pos]]
    equality = np.zeros((2, 2*n + k))
    equality[0, :n] = 1
    equality[1, :n] = b[j]
    target = np.array([1., level])
    result = milp(np.r_[np.zeros(n), -w, np.zeros(k)],
                  integrality=np.r_[np.zeros(2*n), np.ones(k)],
                  constraints=[LinearConstraint(rows, -np.inf, rhs),
                               LinearConstraint(equality, target, target)],
                  bounds=Bounds(np.r_[np.full(n, 2e-6), np.zeros(n + k)],
                                np.r_[np.ones(n), np.maximum(hi, 0), np.ones(k)]),
                  options={"mip_rel_gap": 1e-7, "node_limit": 3000})
    if result.x is None:
        return None
    return np.maximum(result.x[:n], 2e-6)


def frontier(b, c, known, stage):
    """Move a missing source just inside its positive region, then deeper."""
    rng = np.random.default_rng(19010 + stage)
    scale = np.max(abs(c), axis=1)
    for i, j in np.argwhere(~known):
        cost = (2., .1, 1.)[stage - 3]
        w = np.where(known[i], c[i], -cost * scale[i])
        w[j] = 0.
        for level in ((.0001, .01), (.001, .05), (.00001, .1))[stage - 3]:
            h = maximize(b, w, j, level)
            if h is not None:
                # Move off the optimizer's gate boundaries for a local stencil.
                yield h + rng.uniform(-5e-7, 5e-7, size=len(b))


def observe(query):
    outer, patches, info = discover(query)
    return complete(query, outer, patches, info)


def complete(query, outer, pairs, info):
    a, g, d = outer
    if d.shape != a.shape:
        raise ValueError(f"Only {d.shape[1]} output directions")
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
    for stage in range(6):
        pool = []
        visible = coverage > 0

        def add(x, y):
            if np.min(af @ x) <= .000001:
                return
            u = gf @ x
            v = id_ @ (y.astype(float) / float(query.scale))
            m2 = u > 0
            m3 = v > 1e-10 * np.max(abs(v))
            reveal = m3[:, None] & m2
            if np.any(reveal & (coverage == 0)):
                pool.append((x, y, m2, m3, reveal))
                visible[:] |= reveal

        if stage == 0:
            for x, y, _ in pairs:
                add(x, y)
            candidates = np.vstack([targets] + [contrast_targets(b, p) for p in (.15, .35, 1., 3.)])
        elif stage <= 2:
            starts = targets
            if stage > 1:
                starts = np.vstack((starts, rng.exponential(size=(64, n))**3))
            probes = seek(b, c, coverage > 0, starts)
            # Round-robin among missing pairs, best estimated scores first.
            candidates = probes[:, :8].transpose(1, 0, 2).reshape(-1, n)
        else:
            candidates = frontier(b, c, coverage > 0, stage)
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
    return (a, g, d), (b, c), matrices, info


def identify(query, directory):
    outer, _, matrices, info = observe(query)
    if len(query.rows) != query.count:
        raise ValueError("Unused records")
    maps = exact_maps(outer, matrices, query.scale)
    # exact_maps leaves unseen coefficients at zero. This candidate
    # requires the separate all-input certificate in evaluate_adaptive.py.
    directory.mkdir(exist_ok=True, parents=True)
    ExactProgram.from_maps(*maps).save(directory / "exact_ring.json")
    compile_turns(*(m.astype(float) for m in maps)).save(directory / "oscillator.npz")
    (directory / "scan.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print("Candidate exported. Unobserved entries", info["unseen"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    identify(Observations.load(folder / "observations.json.gz"), folder)
