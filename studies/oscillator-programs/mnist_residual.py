"""Identify the last hidden unit using the exact ten-score residual."""
from fractions import Fraction
from math import lcm

import numpy as np

from deep_relu_identify import GRID
from deep_relu_scan import normalize
from fourth_complete import Data, target, slices
from fourth_exact import solve_column
from fourth_search import pulses
from recursive_relu_lattice import _primitive
from recursive_relu_scan import interior_point


class Residual:
    """The first mask stays open. G therefore evaluates the second preactivation."""
    def __init__(self, query, g, c, d, e):
        self.query = query
        self.scale = query.scale
        self.ray = None
        self.maps = []
        self.scales = []
        scales = [Fraction(1)] * len(g)
        for w in (g, c, d, e):
            rows, scales = zip(*[_primitive(row * np.asarray(scales, dtype=object)) for row in w])
            self.maps.append(np.asarray(rows, dtype=object))
            self.scales.append(np.asarray(scales, dtype=object))

    @property
    def count(self):
        return self.query.count

    def state(self, x):
        z = np.rint(x * GRID).astype(np.int64).astype(object)
        for w in self.maps[:2]:
            z = np.maximum(w @ z, 0)
        return z

    def __call__(self, x):
        v = self.state(x)
        pred = self.maps[3] @ np.maximum(self.maps[2] @ v, 0)
        gap = self.query(x) - pred * self.scales[-1] * self.scale / GRID
        if not any(gap):
            return np.array([0], dtype=object)
        direction = normalize(gap, True)
        if self.ray is None:
            self.ray = direction
        if not np.array_equal(direction, self.ray):
            raise ArithmeticError("Residual has multiple directions")
        return np.array([max(abs(gap))], dtype=object)


def finish(query, a, g, c, d, e, info):
    if len(d) == len(a):
        return d, e
    if len(d) != len(a)-1:
        raise ValueError("Expected one unresolved output ray")
    residual = Residual(query, g, c, d, e)
    data = Data(residual, a, g, c, np.ones((1, 1)), [])
    rng = np.random.default_rng(21007)
    for stage in range(12):
        for h in pulses(data.b, data.c, rng, stage):
            data.add(h)
        if residual.ray is not None:
            break
    if residual.ray is None:
        raise ArithmeticError("No visible residual")
    info.update(residual_search=len(data.samples), residual_hits=sum(bool(y[0]) for _, y in data.samples))
    data.measure("residual")
    data.enrich()
    for k in range(2):
        if not data.known.all():
            target(data, k + 1, starts=64)
    if not data.known.all():
        slices(data)
    if not data.known.all():
        raise ArithmeticError("Unresolved last row")
    ids = data.indices[0]
    if len(ids) != len(a):
        raise ArithmeticError("Underdetermined last row")
    v = np.stack([residual.state(data.samples[k][0]) for k in ids])
    y = [data.samples[k][1][0] for k in ids]
    den = lcm(*(val.denominator for val in y))
    rhs = np.asarray([int(val * den) for val in y], dtype=object)
    sol = solve_column(v, rhs)
    row = sol * GRID / (query.scale * den * residual.scales[1])
    info.update(residual_history=data.history, residual_probes=len(data.samples))
    return np.vstack((d, row)), np.column_stack((e, residual.ray))
