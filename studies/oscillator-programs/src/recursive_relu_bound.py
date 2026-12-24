"""Post-extraction audit for one omitted coefficient of a ReLU layer.

On h >= 0 with b[j] h >= 0, replace w[j] by max(w[j], 0) to dominate
both the original and zeroed rows. Expand the other positive ReLU terms
as a maximum of linear forms, one per subset. Each negative term satisfies

    w[i] relu(b[i] h) <= theta[i] w[i] b[i] h     for 0 <= theta[i] <= 1.

Adding mu b[j] h for mu >= 0 only increases this bound. A componentwise
nonpositive coefficient vector for every subset proves both output gates
are off. When b[j] h < 0 the changed term is itself zero. Thus both gated
outputs agree on the entire nonnegative orthant.
"""
from fractions import Fraction
from operator import index

import numpy as np


def _rational(x):
    return Fraction(x.item() if isinstance(x, np.generic) else x)


def _search(base, terms):
    """Find candidate multipliers by projected accelerated gradient descent."""
    base = base.astype(float)
    terms = terms.astype(float)
    if not np.isfinite(base).all() or not np.isfinite(terms).all():
        raise ValueError("Nonfinite search data")
    z = np.zeros((len(base), len(terms)))
    norm = np.linalg.norm(terms, 2)
    if not norm or base.max() <= 0:
        return z, 0
    caps = np.ones(len(terms))
    caps[-1] = 100.0  # Search limit on 4*mu.
    step = 1 / norm**2
    v = z
    for k in range(10_000):
        violation = np.maximum(base + v @ terms + 1e-5, 0)
        new = np.clip(v - step * (violation @ terms.T), 0, caps)
        v = new + k / (k + 3) * (new - z)
        z = new
        if k % 200 == 0 and (base + z @ terms).max() < 0:
            break
    return z, k + 1


def prove_invisible(b, w, j):
    """Certify relu(w @ relu(b @ h)) is invariant to zeroing w[j].

    Return a JSON-compatible summary only after exact rational verification.
    A ValueError means no proof was obtained and does not imply visibility.
    """
    b, w = np.asarray(b, dtype=object), np.asarray(w, dtype=object)
    j = index(j)
    if (b.ndim != 2 or not b.shape[1] or w.shape != (len(b),)
            or not 0 <= j < len(b)):
        raise ValueError("Expected a nonempty matrix, matching vector and valid index")
    rational = np.frompyfunc(_rational, 1, 1)
    b, w = rational(b), rational(w)
    others = w.copy()
    others[j] = 0
    pos, neg = others > 0, others < 0
    count = int(pos.sum())
    if count > 12:
        raise ValueError("Too many positive coefficients for subset enumeration")
    masks = (np.arange(1 << count)[:, None] >> np.arange(count)) & 1
    rows = others[:, None] * b
    base = masks @ rows[pos] + max(w[j], 0) * b[j]
    terms = np.vstack((rows[neg], b[j] * Fraction(1, 4)))
    z, iterations = _search(base, terms)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite candidate multipliers")

    # Treat each binary64 witness as the exact rational it represents.
    exact = rational(z)
    if (exact < 0).any() or (exact[:, :-1] > 1).any():
        raise ValueError("Invalid multiplier bounds")
    coefficients = base + exact @ terms
    clearance = -coefficients.max()
    if clearance < 0:
        raise ValueError("No proof obtained, exact coefficient check failed")
    return dict(verified=True, coordinate=j, subsets=len(base),
                inequalities=coefficients.size, min_clearance=float(clearance),
                positive_terms=count, negative_terms=int(neg.sum()),
                iterations=iterations)
