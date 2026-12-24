"""Rational reconstruction from independently selected input-output equations."""
from fractions import Fraction

import numpy as np

from deep_relu_identify import GRID
from recursive_relu_identify import integer_rows
from recursive_relu_lattice import ExactProgram
from relu_identify import solve_exact


def solve_column(matrix, values):
    """Fraction-free elimination with a single right-hand side."""
    n = len(matrix)
    rows = np.column_stack((matrix, values)).tolist()
    previous = 1
    for k in range(n):
        pivot = next((i for i in range(k, n) if rows[i][k]), None)
        if pivot is None:
            raise ArithmeticError("Dependent equations")
        rows[pivot], rows[k] = rows[k], rows[pivot]
        lead = rows[k]
        for i in range(k + 1, n):
            row = rows[i]
            for j in range(k+1, n+1):
                row[j], remainder = divmod(lead[k]*row[j] - row[k]*lead[j], previous)
                if remainder:
                    raise ArithmeticError("Integer solve not exact")
        previous = lead[k]
    x = np.empty(n, dtype=object)
    for k in reversed(range(n)):
        rhs = rows[k][-1] - sum(rows[k][j] * x[j] for j in range(k+1, n))
        x[k] = Fraction(rhs, rows[k][k])
    if not np.array_equal(matrix @ x, values):
        raise ArithmeticError("Inconsistent exact observations")
    return x


def reconstruct(a, g, c, e, data):
    ai, da = integer_rows(a)
    gi, dg = integer_rows(g)
    ei, de = integer_rows(e.T)
    b = solve_exact(ai.T, gi.T).T * np.asarray(da, dtype=object)
    b = b / np.asarray(dg, dtype=object)[:, None]
    eye = np.eye(len(a), dtype=int).astype(object)
    left, den = integer_rows(solve_exact(ei.T, eye) * np.asarray(de, dtype=object)[:, None])
    # Each selected dyadic input can feed many different response equations.
    ids = sorted({k for rows in data.indices for k in rows})
    x, y = map(np.stack, zip(*(data.samples[i] for i in ids)))
    idx = {i: k for k, i in enumerate(ids)}
    prefix = ExactProgram.from_maps(a, b, c)
    v = np.rint(x * GRID).astype(np.int64).astype(object)
    for tape in prefix.tapes:
        matrix = np.array([np.roll(row[::-1], i+1) for i, row in enumerate(
            np.asarray(tape, dtype=object))], dtype=object)
        v = np.maximum(v @ matrix.T, 0)
    # v[:,j]*scale[j]/GRID is the j-th recovered third-layer activation.
    scales = np.array(prefix.scales[-1], dtype=object)
    d = np.full(a.shape, Fraction(0), dtype=object)
    for i, selected in enumerate(data.indices):
        known = data.known[i]
        rows = [idx[k] for k in selected]
        if len(rows) != int(known.sum()) or not len(rows) or np.any(v[rows][:, ~known]):
            raise ValueError(f"Underdetermined fourth row {i}")
        z = solve_column(v[rows][:, known], y[rows] @ left[i])
        d[i, known] = (z * GRID) / (den[i] * data.query.scale * scales[known])
    return a, b, c, d, e
