"""Adaptive external probes with a sparse, deterministic description of each image."""
import gzip
import json
from fractions import Fraction

import numpy as np

from deep_relu_identify import GRID

N, WIDTH, CLASSES = 784, 32, 10
# Fix the probe coordinates without seeing any model weights or images.
AXES = np.random.default_rng(21002).permutation(N)[:WIDTH].tolist()


class Queries:
    """A record denotes 32 fixed coordinates, one optional extra pixel, and 10 logits."""
    exact = True
    width = WIDTH

    def __init__(self, oracle=None, rows=None, scale=None):
        self.oracle = oracle
        self.rows = [] if rows is None else rows
        self.count = 0
        self.scale = scale

    def __call__(self, x, pixel=-1, increment=0):
        if len(x) != WIDTH or not np.isfinite(x).all() or np.max(abs(x)) > 2**20:
            raise ValueError("Invalid probe coordinates")
        if pixel != -1 and (not 0 <= pixel < N or pixel in AXES):
            raise ValueError("Invalid extra coordinate")
        key = np.rint(x * GRID).astype(np.int64).tolist()
        spec = [key, int(pixel), int(increment)]
        if self.oracle is None:
            if self.count >= len(self.rows) or self.rows[self.count][0] != spec:
                raise ValueError(f"Unmatched query {self.count}")
            values = self.rows[self.count][1]
        else:
            values, scale = self.oracle(spec)
            if self.scale is None:
                self.scale = scale
            if self.scale != scale:
                raise ValueError("Inconsistent response units")
            self.rows.append([spec, values])
        self.count += 1
        if len(values) != CLASSES:
            raise ValueError("Only ten scores expected")
        return np.asarray(values, dtype=object)

    def save(self, path):
        data = dict(axes=AXES, grid=GRID, scale=self.scale, rows=self.rows)
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=4) as f:
            json.dump(data, f, separators=(",", ":"), allow_nan=False)

    @classmethod
    def load(cls, path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        if data["axes"] != AXES or data["grid"] != GRID or data["scale"] <= 0:
            raise ValueError("Wrong transcript format")
        return cls(rows=data["rows"], scale=data["scale"])


def lift(query, restricted):
    """Keep only gate i active. In this cone one output ratio gives A[i,j]."""
    inverse = np.linalg.inv(restricted.astype(float))
    full = np.empty((WIDTH, N), dtype=object)
    full[:, AXES] = restricted
    other = sorted(set(range(N)) - set(AXES))
    step = GRID // 256
    for i, row in enumerate(restricted):
        h = np.full(WIDTH, -32.)
        h[i] = 32.
        x = np.rint(inverse @ h * GRID) / GRID
        y = query(x)
        k = np.argmax(abs(y))
        if not y[k]:
            raise ArithmeticError("Invisible first-layer unit")
        base = sum(t * int(v) for t, v in zip(row, np.rint(x * GRID)))
        for j in other:
            moved = query(x, j, step)
            if not np.array_equal(moved * y[k], y * moved[k]):
                raise ArithmeticError("Isolated coordinate crossed a gate")
            full[i, j] = base * Fraction(moved[k] - y[k], y[k] * step)
    return full
