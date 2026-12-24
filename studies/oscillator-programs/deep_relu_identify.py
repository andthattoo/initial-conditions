"""Fit three maps from selected external I/O, and replay using observations alone."""
import argparse
from fractions import Fraction
import gzip
import json
from pathlib import Path

import numpy as np

from deep_relu_lattice import ExactProgram, compile_turns
from deep_relu_scan import find_first, normalize
from relu_identify import solve_exact

GRID = 2**30
ANCHOR_SEED = 17003
OUT = Path("results/relu_17")


class Observations:
    """Coordinates are snapped to a public dyadic grid before every query.

    Exact responses share a single denominator. The stored records contain
    only external input-output pairs, public dimensions and numerical units.
    """
    def __init__(self, mode, width, oracle=None, rows=None, scale=None):
        self.exact = mode == "exact"
        self.mode = mode
        self.width = width
        self.oracle = oracle
        self.rows = [] if rows is None else rows
        self.scale = scale
        self.count = 0

    def __call__(self, x):
        if not np.all(np.isfinite(x)) or np.max(abs(x)) > 2**20:
            raise ValueError("Invalid probe")
        key = np.rint(x * GRID).astype(np.int64).tolist()
        if self.oracle is None:
            if self.count >= len(self.rows) or self.rows[self.count][0] != key:
                raise ValueError(f"Unmatched query {self.count}")
            values = self.rows[self.count][1]
        else:
            values, scale = self.oracle(key, GRID)
            if self.scale is None:
                self.scale = scale
            if self.scale != scale:
                raise ValueError("All outputs must use the same units")
            self.rows.append((key, values))
        if len(values) != self.width:
            raise ValueError("Invalid output length")
        self.count += 1
        return np.asarray(values, dtype=object if self.exact else float)

    def save(self, path):
        data = dict(mode=self.mode, width=self.width, grid=GRID, scale=self.scale, rows=self.rows)
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=4) as f:
            json.dump(data, f, separators=(",", ":"), allow_nan=False)

    @classmethod
    def load(cls, path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        if data["grid"] != GRID or data["mode"] not in ("exact", "float64"):
            raise ValueError("Incompatible observations")
        return cls(data["mode"], data["width"], rows=data["rows"], scale=data["scale"])


def linear_patches(query, first, extra=8):
    """Estimate piecewise linear responses where all first gates are open."""
    n = len(first)
    rng = np.random.default_rng(ANCHOR_SEED)
    inv = np.linalg.inv(first.astype(float))
    points, maps, retries = [], [], 0
    # Cover different positive directions and add dense controls.
    targets = np.concatenate((np.eye(n) + .002,
                              rng.uniform(.05, 1., size=(extra, n))))
    for h in targets:
        x = np.rint((inv @ h) * GRID) / GRID
        y = query(x)
        for power in (14, 17, 20, 23):
            step = 2.**-power
            # The entire coordinate stencil must stay on the positive side.
            if np.min(first.astype(float) @ x) <= step * np.max(abs(first.astype(float))):
                continue
            plus = np.stack([query(x + d) for d in step * np.eye(n)], axis=1)
            minus = np.stack([query(x - d) for d in step * np.eye(n)], axis=1)
            bend = plus + minus - 2 * y[:, None]
            if ((query.exact and np.any(bend != 0)) or
                    (not query.exact and np.max(abs(bend)) > 1e-12 * max(1., max(abs(y))))):
                retries += 1
                continue
            maps.append((plus - minus) * (1 << (power - 1)))
            points.append(x)
            break
    if len(points) < n:
        raise ValueError("Too few locally linear positive anchors")
    return np.stack(points), np.stack(maps), retries


def infer_masks(jac):
    """Joint diagonalization via one generic combination. Return binary labels.

    J_i = C D_i B A. For S = sum J_i, S^-1 J_i all have eigenvectors
    (B A)^-1. Their eigenvalues are either zero or the reciprocal active count.
    """
    m, n, _ = jac.shape
    total = jac.sum(axis=0)
    family = np.linalg.solve(total, jac)
    rng = np.random.default_rng(ANCHOR_SEED + 1)
    best = None
    for _ in range(8):
        mix = np.einsum("i,ijk->jk", rng.standard_normal(m), family)
        values, vectors = np.linalg.eig(mix)
        if np.max(abs(values.imag)) > 1e-6:
            continue
        vectors = vectors.real
        transformed = np.linalg.solve(vectors, family @ vectors)
        diag = np.diagonal(transformed, axis1=1, axis2=2)
        if np.min(diag.max(axis=0)) <= 0:
            continue
        masks = (diag > .5 * diag.max(axis=0)).astype(int)
        counts = masks.sum(axis=0)
        if np.min(counts) == 0:
            continue
        expected = np.eye(n)[None] * (masks / counts)[:, None, :]
        residual = float(np.max(abs(transformed - expected)))
        if best is None or residual < best[0]:
            best = residual, masks
    if best is None or best[0] > .01:
        raise ValueError(f"Unresolved gate patterns, residual {None if best is None else best[0]}")
    err, masks = best
    order = sorted(range(n), key=lambda j: tuple(masks[:, j]))
    return masks[:, order], err


def independent_rows(masks):
    chosen = []
    for i in range(len(masks)):
        if np.linalg.matrix_rank(masks[chosen + [i]]) > len(chosen):
            chosen.append(i)
        if len(chosen) == masks.shape[1]:
            return chosen
    raise ValueError(f"Gate pattern rank only {len(chosen)}")


def rationals(values, scale=1):
    return np.asarray([Fraction(int(x), scale) for x in values.flat], dtype=object).reshape(values.shape)


def factor(first, points, jac, masks, scale, exact):
    """Unmix one column of each J; then solve for all rows of B."""
    n = len(first)
    idx = independent_rows(masks)
    solve = solve_exact if exact else np.linalg.solve
    key = masks[idx]
    # Use the same probe direction in every region. Each row of the solve
    # is one output column times a scalar, including a possible sign.
    direction = np.arange(1, n + 1).astype(object if exact else float)
    values = jac[idx] @ direction
    summed = np.sum(jac, axis=0)
    if exact:
        key = rationals(key)
        values = rationals(values, scale)
        summed = rationals(summed, scale)
    rays = solve(key, values)
    last = np.stack([normalize(row, exact) for row in rays], axis=1)
    rows = solve(last, summed)
    for j in range(n):
        rows[j] = rows[j] / int(masks[:, j].sum())
        # Positive preactivation on active anchors fixes the sign of the ray.
        anchor = points[np.flatnonzero(masks[:, j])[0]]
        if np.asarray(rows[j], dtype=float) @ anchor < 0:
            last[:, j] *= -1
            rows[j] *= -1
    second = solve(first.T, rows.T).T
    return second, last


def identify(query):
    first, info = find_first(query, query.width)
    points, jac, retries = linear_patches(query, first)
    numerical = jac.astype(float) / float(query.scale)
    masks, residual = infer_masks(numerical)
    second, last = factor(first, points, jac, masks, query.scale, query.exact)
    a, b, c = (m.astype(float) for m in (first, second, last))
    predicted = (points @ a.T @ b.T > 0).astype(int)
    if not np.array_equal(predicted, masks):
        raise ArithmeticError("Recovered gates disagree on the anchors")
    errors = []
    for i, mask in enumerate(masks):
        reconstructed = (last * mask) @ second @ first
        if query.exact and not np.array_equal(reconstructed * query.scale, jac[i]):
            raise ArithmeticError("Exact patch reconstruction failed")
        expected = numerical[i]
        errors.append(np.linalg.norm(reconstructed.astype(float) - expected) / np.linalg.norm(expected))
    if query.count != len(query.rows):
        raise ValueError("Unused observations")
    info.update(queries=query.count, masks=masks.tolist(), anchors=len(points),
                retries=retries, diagonal_residual=residual, patch_error=float(max(errors)),
                mask_rank=int(np.linalg.matrix_rank(masks)))
    return (first, second, last), info


def export(transcript, folder):
    query = Observations.load(transcript)
    maps, info = identify(query)
    folder.mkdir(exist_ok=True, parents=True)
    if query.exact:
        ExactProgram.from_maps(*maps).save(folder / "exact_ring.json")
    compile_turns(*maps).save(folder / "oscillator.npz")
    (folder / "scan.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(query.mode, info["queries"], "observations, patch error", info["patch_error"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    export(args.transcript, args.folder)
