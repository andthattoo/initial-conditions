"""Train-only reduced-rank regression and quadratic spin diagnostics.

Rows correspond to hypotheses about block dimension, not discovered sites.
Use held-out residuals and matched nulls before interpreting a successful fit.
All operations here are NumPy float64. No labels or representations from the
validation/test sets enter the projection, polynomial span or eigenproblem.
"""
from dataclasses import dataclass

import numpy as np


def _matrix(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not min(x.shape) or not np.isfinite(x).all():
        raise ValueError("Expected a finite nonempty matrix of observations")
    return x


def _predictive(x, f):
    """Regress centered targets on whitened features, ordered by gain."""
    if len(x) != len(f):
        raise ValueError("Expected aligned observations and targets")
    mx, mf = x.mean(axis=0), f.mean(axis=0)
    x, f = x - mx, f - mf
    cov = x.T @ x / len(x)
    e, u = np.linalg.eigh(cov)
    keep = e > max(0., e[-1] * 1e-10)
    whiten = u[:, keep] / np.sqrt(e[keep])
    cross = whiten.T @ (x.T @ f / len(x))
    q, s, vt = np.linalg.svd(cross, full_matrices=False)
    if s.size:
        # Fix paired signs for permutation controls using the target basis.
        signs = np.sign(vt[np.arange(len(s)), np.argmax(abs(vt), axis=1)])
        q *= signs
        vt *= signs[:, None]
    info = {
        "input_pr": float(e.sum()**2 / (e @ e)) if keep.any() else 0.,
        "input_rank": int(keep.sum()),
        "predictive_rank": int((s > s[0] * 1e-9).sum()) if s.size else 0,
    }
    return mx, mf, whiten @ q, s[:, None] * vt, info


def _r2(f, pred, mean):
    baseline = np.square(f - mean).sum()
    return float(1 - np.square(f - pred).sum() / baseline) if baseline else None


def _polynomials(z):
    """Quadratic basis with identity second moment under standard Gaussian z."""
    n, rank = z.shape
    j, k = np.triu_indices(rank, k=1)
    poly = np.empty((n, 1 + 2 * rank + len(j)))
    poly[:, 0] = 1.
    poly[:, 1:1+rank] = z
    poly[:, 1+rank:1+2*rank] = (z*z - 1.) / np.sqrt(2.)
    poly[:, 1+2*rank:] = z[:, j] * z[:, k]
    return poly


def _forms(null, rank):
    """Convert orthonormal polynomial coefficient columns to H,b in z'Hz+b'z+c."""
    n = null.shape[1]
    h = np.zeros((n, rank, rank))
    idx = np.arange(rank)
    h[:, idx, idx] = null[1+rank:1+2*rank].T / np.sqrt(2.)
    j, k = np.triu_indices(rank, k=1)
    h[:, j, k] = h[:, k, j] = null[1+2*rank:].T / 2.
    return h, null[1:1+rank].T


def _positive_form(h):
    """Seek S in span(H) and try to certify infeasibility before searching.

    If I - projection(I) is positive definite, it pairs positively with any
    positive definite matrix yet is orthogonal to the span. Otherwise try a
    bounded alternating projection. Failure alone is not a certificate.
    """
    rank = h.shape[1]
    flat = h.reshape(len(h), -1)
    inverse = np.linalg.pinv(flat, rcond=1e-12)
    target = np.eye(rank)
    for it in range(32):
        weights = target.ravel() @ inverse
        s = (weights @ flat).reshape(rank, rank)
        eig, vec = np.linalg.eigh(s)
        if eig[0] > max(1e-9, 1e-7*eig[-1]):
            return weights, s, False
        if it == 0 and eig[-1] < 1 - 1e-8:
            return None, None, True
        # Project onto matrices with eigenvalues >= 1. The target set is
        # unbounded, so a feasible direction can be scaled to lie inside.
        target = (vec * np.maximum(eig, 1.)) @ vec.T
    return None, None, False


@dataclass
class SiteMap:
    """Affine map from raw x to ordered blocks. Does not project onto spheres."""
    mean: np.ndarray
    matrix: np.ndarray
    offset: np.ndarray
    dim: int

    def __call__(self, x):
        a = (np.asarray(x) - self.mean) @ self.matrix + self.offset
        return a.reshape(*a.shape[:-1], -1, self.dim)


def _sites(null, dim, z, seed, row):
    rank = z.shape[1]
    h, b = _forms(null, rank)
    weights, s, excluded = _positive_form(h)
    row["spd_excluded"] = excluded
    if s is None:
        row["status"] = "no_spd"
        return None
    center = np.linalg.solve(s, -.5 * (weights @ b))
    eig, u = np.linalg.eigh(s)
    root = (u * np.sqrt(eig)) @ u.T
    inv = (u / np.sqrt(eig)) @ u.T
    # Match the README's selection rule in all real and control arms.
    rng = np.random.default_rng(seed)
    # Draw in the polynomial basis, so that sign choices and rotations of
    # the fitted near-null basis leave the linear combinations unchanged.
    combo = rng.normal(size=(64, len(null))) @ null
    t = np.einsum("ab,bij->aij", combo, h)
    values, vecs = np.linalg.eigh(inv @ t @ inv)
    spans = np.ptp(values, axis=1)
    blocks = values.reshape(len(t), -1, dim)
    sep = np.min(blocks[:, 1:, 0] - blocks[:, :-1, -1], axis=1)
    score = np.divide(sep, spans, out=np.zeros_like(spans), where=spans > 1e-12)
    best = score.argmax()
    if score[best] <= 0.:
        row["status"] = "degenerate"
        return None
    row["eig_gap"] = float(score[best])
    row["eig_spread"] = float(np.ptp(blocks[best], axis=1).max() / spans[best])
    rotation = root @ vecs[best]
    a = ((z - center) @ rotation).reshape(len(z), -1, dim)
    radii = np.linalg.norm(a, axis=2).mean(axis=0)
    if radii.min() < 1e-12:
        row["status"] = "degenerate"
        return None
    rotation /= np.repeat(radii, dim)
    # A distant center can give tiny radius residuals only because every
    # point lies in a tiny cap. Report coverage along the weakest direction.
    a = (a - a.mean(axis=0)) / radii[None, :, None]
    cov = np.einsum("nid,nie->ide", a, a) / len(a)
    row["min_coverage"] = float(dim * np.linalg.eigvalsh(cov).min())
    row["status"] = "ok"
    return rotation, -center @ rotation


def _scan(xs, fs, ranks, dims, seed):
    xs = [_matrix(x) for x in xs]
    fs = [_matrix(f) for f in fs]
    if any(len(x) != len(f) for x, f in zip(xs, fs)):
        raise ValueError("Expected aligned observations and targets")
    mx, mf, transform, decode, info = _predictive(xs[0], fs[0])
    names = ("train", "val", "test")[:len(xs)]
    for rank in ranks:
        options = [d for d in dims if rank % d == 0 and rank >= 2*d]
        base = dict(info, rank=rank, train_r2=None, val_r2=None, test_r2=None,
                    null_gap=None, null_energy=None, val_null=None, test_null=None,
                    spd_excluded=None, eig_gap=None, eig_spread=None,
                    min_coverage=None, train_radius=None, val_radius=None, test_radius=None)
        if not options:
            yield dict(base, dim=None, n_sites=None, status="no_candidate"), None
            continue
        if rank > info["predictive_rank"]:
            for d in options:
                yield dict(base, dim=d, n_sites=rank//d, status="rank_deficient"), None
            continue
        q = transform[:, :rank]
        zs = [(x - mx) @ q for x in xs]
        for name, z, f in zip(names, zs, fs):
            pred = z @ decode[:rank] + mf
            base[name+"_r2"] = _r2(f, pred, mf)
            # Report horizons separately for the 32-probe Qwen design.
            if name == "test" and f.shape[1] == 32:
                for key, sl in (("now",slice(0,16)),("next",slice(16,24)),("four",slice(24,32))):
                    base["test_"+key+"_r2"] = _r2(f[:,sl],pred[:,sl],mf[sl])
        p = (rank+1)*(rank+2)//2
        # Avoid nullspaces that exist solely because there are too few rows.
        if len(zs[0]) < p:
            for d in options:
                yield dict(base, dim=d, n_sites=rank//d, status="under_sampled"), None
            continue
        design = [_polynomials(z) for z in zs]
        gram = design[0].T @ design[0] / len(design[0])
        vals, vecs = np.linalg.eigh(gram)
        floor = np.finfo(float).eps * max(vals[-1], 1.) * p
        for dim in options:
            n = rank // dim
            null = vecs[:, :n]
            row = dict(base, dim=dim, n_sites=n)
            row["null_gap"] = float(np.sqrt(max(vals[n], floor) / max(vals[n-1], floor)))
            for name, mat in zip(names, design):
                key = "null_energy" if name == "train" else name + "_null"
                row[key] = float(np.mean(np.square(mat @ null)))
            sites = _sites(null, dim, zs[0], seed, row)
            if sites is None:
                yield row, None
                continue
            rotation, offset = sites
            mapper = SiteMap(mx, q @ rotation, offset, dim)
            for name, z in zip(names, zs):
                blocks = (z @ rotation + offset).reshape(len(z), n, dim)
                radii = np.linalg.norm(blocks, axis=-1)
                row[name+"_radius"] = float(np.mean((radii-1.)**2)**.5)
            yield row, mapper


def analyze(x_train, x_val, x_test, f_train, f_val, f_test, *, ranks=(8,9,12), seed=42):
    """One flat result per rank and candidate block size dividing the rank.

    R² uses the training-mean baseline. Null energy is mean squared polynomial
    residual per orthonormal coefficient vector. The singular gap is the
    ratio above / inside the proposed nullspace, capped at numerical precision.
    Radius error is RMS deviation after scaling by each training mean radius.
    Eigenvalue gap and spread are minimum between-group gap and maximum
    within-group span divided by total spectral range. A positive-form
    failure is certified only when spd_excluded is true.
    """
    return [row for row, _ in _scan(
        (x_train,x_val,x_test), (f_train,f_val,f_test), ranks, (2,3,4), seed)]


def fit_sites(x_train, f_train, rank, dim, seed=42):
    """Return a callable raw x -> blocks for a single hypothesis."""
    if dim < 2:
        raise ValueError("dim must be >= 2")
    row, mapper = next(_scan((x_train,), (f_train,), (rank,), (dim,), seed))
    if mapper is None:
        raise ValueError(row["status"])
    return mapper
