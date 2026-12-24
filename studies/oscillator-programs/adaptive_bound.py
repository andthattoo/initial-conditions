"""Post-hoc certificates for changed ReLU coefficients, independent of extraction.

On h >= 0, two rows agree whenever every changed source is off. On each
remaining cone b[j] h >= 0 it suffices to show both rows' preactivations
are nonpositive. There the j-th contribution is exactly w[j] b[j] h,
even for a negative w[j]. For other positive coefficients expand ReLU
as a maximum over subsets of linear forms. For each such form the LP
seeks a componentwise nonpositive upper bound, using

    w[i] relu(b[i] h) <= theta[i] w[i] b[i] h   (w[i] < 0, 0 <= theta[i] <= 1)
                        0 <= mu b[j] h           (mu >= 0).

Only exact checks authorize a proof. A failed search is inconclusive.
"""
from fractions import Fraction
from math import lcm
from operator import index

import numpy as np
from scipy.optimize import linprog


def _fraction(x):
    # Fraction(np.int64(...)) can itself retain a fixed-width numerator.
    # Normalize before *any* arithmetic to avoid silent integer overflow.
    q = Fraction(x.item() if isinstance(x, np.generic) else x)
    return Fraction(int(q.numerator), int(q.denominator))


_rational = np.frompyfunc(_fraction, 1, 1)
_MAX_BITS = 14
_DEN = 1 << 46


def _input(b, w):
    b, w = np.asarray(b, dtype=object), np.asarray(w, dtype=object)
    if b.ndim != 2 or not b.size or w.shape != (len(b),):
        raise ValueError("Expected a nonempty matrix and a matching row")
    return _rational(b), _rational(w)


def _integer_rows(rows):
    # One denominator permits batches of Python integer dot products.
    d = lcm(*(x.denominator for x in rows.flat))
    integer = np.frompyfunc(lambda x: x.numerator * (d // x.denominator), 1, 1)
    return integer(rows), d


def _project(base, terms, negatives):
    """Try many dual witnesses at once, saving individual LPs for hard cases."""
    z = np.zeros((len(base), len(terms)))
    norm = np.linalg.norm(terms, 2) if terms.size else 0
    if norm and base.max() > 0:
        step = 1 / norm**2
        cap = np.ones(len(terms))
        cap[negatives:] = 65536.0  # Only limits the fast search for mu.
        v = z
        for k in range(600):
            gradient = np.maximum(base + v @ terms + 1e-5, 0) @ terms.T
            new = np.clip(v - step * gradient, 0, cap)
            v, z = new + k / (k + 3) * (new - z), new
            if k % 100 == 0 and (base + z @ terms).max() < 0:
                break
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite candidate")
    # Casting to object after int64 produces unbounded Python integers.
    return np.rint(z * _DEN).astype(np.int64).astype(object)


def _vertex(base, terms, negatives, z, order):
    """Reconstruct a degenerate LP vertex using exact active constraints.

    Zero-clearance certificates can require non-dyadic multipliers. Keep
    bound variables fixed and solve independent tight coordinates first.
    """
    fixed = np.array([int(i < negatives and x >= 1) for i, x in enumerate(z)],
                     dtype=object)
    free = [i for i, x in enumerate(z) if x > 0 and not fixed[i]]
    rhs = -base - fixed @ terms
    pivots = {}
    for k in order:
        row = np.append(terms[free, k], rhs[k]).astype(object)
        for i, p in pivots.items():
            row -= row[i] * p
        i = next((i for i in range(len(free)) if row[i]), None)
        if i is not None:
            pivots[i] = row / Fraction(row[i])
        if len(pivots) == len(free):
            break
    if len(pivots) != len(free):
        raise ValueError("No exact LP vertex recovered")
    for i, row in reversed(pivots.items()):
        fixed[free[i]] = row[-1] - row[:-1] @ fixed[free]
    return fixed


def _lp(base, terms, negatives, scaled_base, scaled_terms):
    # Maximize the minimum coordinate slack in rescaled units. The last
    # variable is this slack. It has no role in the exact certificate.
    bounds = [(0, 1)] * negatives + [(0, None)] * (len(terms) - negatives)
    result = linprog([0] * len(terms) + [-1],
                     A_ub=np.column_stack((scaled_terms.T, np.ones(len(base)))),
                     b_ub=-scaled_base, bounds=bounds + [(None, 1)],
                     method="highs-ds")
    if not result.success:
        raise ValueError("LP search failed")
    z = result.x[:-1]
    for attempt in range(2):
        if attempt == 0:
            witness = _rational(z)
        else:
            witness = _vertex(base, terms, negatives, z, np.argsort(result.slack))
        if (witness < 0).any() or (witness[:negatives] > 1).any():
            continue
        clearance = -(base + witness @ terms).max()
        if clearance >= 0:
            return clearance
    raise ValueError("No exact nonpositive upper bound on this cone")


def _cone(b, w, j):
    rows = w[:, None] * b
    if j is not None:
        # A positive scaling of the free nonnegative multiplier is harmless.
        scale = max(abs(w)) or Fraction(1)
        rows = np.vstack((rows, scale * b[j]))
    rows, denominator = _integer_rows(rows)
    fixed = np.zeros(b.shape[1], dtype=object) if j is None else rows[j]
    others = w.copy()
    if j is not None:
        others[j] = 0
    pos = rows[:len(w)][others > 0]
    neg = rows[:len(w)][others < 0]
    terms = neg if j is None else np.vstack((neg, rows[-1]))
    # For very wide positive supports relax the tail using
    # relu(p h) <= max(p,0) h. Failure of this stronger test is inconclusive.
    relaxed = max(0, len(pos) - _MAX_BITS)
    if relaxed:
        fixed = fixed + np.maximum(pos[_MAX_BITS:], 0).sum(axis=0)
        pos = pos[:_MAX_BITS]
    units = np.maximum(abs(rows).max(axis=0), 1)
    scaled_terms = np.asarray(terms / units, dtype=float)
    subsets = 1 << len(pos)
    smallest = None
    lps = 0
    for start in range(0, subsets, 256):
        ids = np.arange(start, min(start + 256, subsets))
        masks = (ids[:, None] >> np.arange(len(pos))) & 1
        base = masks @ pos + fixed
        scaled = np.asarray(base / units, dtype=float)
        z = _project(scaled, scaled_terms, len(neg))
        if (z < 0).any() or (z[:, :len(neg)] > _DEN).any():
            raise ValueError("Invalid projected multipliers")
        # Exact int arithmetic certifies every component of every subset.
        maximum = (base * _DEN + z @ terms).max(axis=1)
        passed = maximum <= 0
        clearances = []
        if passed.any():
            clearances.append(Fraction(-maximum[passed].max(), _DEN))
        for k in np.flatnonzero(~passed):
            clearances.append(_lp(base[k], terms, len(neg), scaled[k], scaled_terms))
            lps += 1
        local = min(clearances)
        smallest = local if smallest is None else min(smallest, local)
    return dict(source=j, subsets=subsets, inequalities=subsets * b.shape[1],
                min_clearance=float(Fraction(smallest) / denominator),
                lp_calls=lps, relaxed_positive_terms=relaxed)


def _summary(cones, **metadata):
    return dict(verified=True, cones=cones,
                subsets=sum(c["subsets"] for c in cones),
                inequalities=sum(c["inequalities"] for c in cones),
                lp_calls=sum(c["lp_calls"] for c in cones),
                min_clearance=min((c["min_clearance"] for c in cones), default=0.0),
                **metadata)


def prove_dead(b, w):
    """Prove w @ relu(b @ h) <= 0 for all h >= 0, else raise ValueError."""
    b, w = _input(b, w)
    return _summary([_cone(b, w, None)])


def prove_row(b, w, missing, *, replacements=None):
    """Prove equal gated rows after jointly replacing missing coefficients.

    Values are in the same order and units as w[missing], defaulting to zero.
    A componentwise larger row being inactive implies the other is too.
    """
    b, w = _input(b, w)
    missing = list(map(index, missing))
    if len(set(missing)) != len(missing) or any(j < 0 or j >= len(w) for j in missing):
        raise ValueError("Invalid or duplicate missing source index")
    if replacements is None:
        replacements = [0] * len(missing)
    values = np.asarray(replacements, dtype=object)
    if values.shape != (len(missing),):
        raise ValueError("Expected one replacement per missing index")
    other = w.copy()
    other[missing] = _rational(values)
    changed = [j for j in missing if other[j] != w[j]]
    candidates = []
    if (w > other).any():
        candidates.append(("teacher", w))
    if (other > w).any():
        candidates.append(("replacement", other))
    cones = []
    inactive = []
    for j in changed:
        if (b[j] <= 0).all():
            inactive.append(j)
            continue
        for name, row in candidates:
            cones.append(dict(row=name, **_cone(b, row, j)))
    return _summary(cones, changed=changed, inactive_sources=inactive)
