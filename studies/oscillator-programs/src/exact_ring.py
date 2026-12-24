"""An autonomous local ring with an exact dyadic program (Experiment 15).

Layer matrices act on column vectors. Exactness refers to real arithmetic
on the stored coefficients. Layerwise floating-point rounding is excluded.
"""
import json
from dataclasses import dataclass
from fractions import Fraction
from math import lcm
from pathlib import Path

import numpy as np


FORMAT = "dyadic-ring-v1"
SEED = 15015
EXAMPLES = 64


def tick(travel, accumulator, tape):
    """Simultaneously read local heads, shift each tape left and send inputs right."""
    sums = tuple(a + x * row[0] for x, a, row in zip(travel, accumulator, tape, strict=True))
    return travel[-1:] + travel[:-1], sums, tuple(row[1:] + row[:1] for row in tape)


@dataclass(frozen=True)
class Ring:
    tape: tuple[tuple[int, ...], ...]
    denominator_exponent: int

    def __post_init__(self):
        n = len(self.tape)
        if not n or any(len(row) != n for row in self.tape):
            raise ValueError("Expected a nonempty square program")
        if type(self.denominator_exponent) is not int or self.denominator_exponent < 0:
            raise ValueError("Invalid denominator exponent")

    def run(self, x):
        """One vector in, n local ticks, a fixed readout in exact rationals."""
        n = len(self.tape)
        if len(x) != n:
            raise ValueError("Input width differs from program width")
        values = tuple(Fraction(v.item() if isinstance(v, np.generic) else v) for v in x)
        scale = lcm(*(v.denominator for v in values))
        travel = tuple(v.numerator * (scale // v.denominator) for v in values)
        accum = (0,) * n
        tape = self.tape
        for _ in range(n):
            travel, accum, tape = tick(travel, accum, tape)
        return tuple(Fraction(y, scale << self.denominator_exponent) for y in accum)

    def save(self, path):
        # Hex strings preserve big integers even with JSON readers limited to binary64.
        data = dict(format=FORMAT, denominator_exponent=self.denominator_exponent,
                    tape_hex=[[format(a, "x") for a in row] for row in self.tape])
        Path(path).write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["format"] != FORMAT:
            raise ValueError("Unknown program format")
        tape = tuple(tuple(int(a, 16) for a in row) for row in data["tape_hex"])
        return cls(tape, data["denominator_exponent"])


def replay(path, x):
    """Run a saved program on one vector. No teacher weights are required."""
    return Ring.load(path).run(x)


def _dyadic_layer(w):
    ratios = [float(a).as_integer_ratio() for a in w.flat]
    scale = max(d for _, d in ratios)
    nums = np.array([a * (scale // d) for a, d in ratios], dtype=object)
    return nums.reshape(w.shape), scale.bit_length() - 1


def extract(layers):
    """Probe the exact teacher with each basis vector and distribute its responses."""
    weights = np.asarray(layers, dtype=np.float64)
    if (weights.ndim != 3 or not weights.size or weights.shape[1] != weights.shape[2]
            or not np.isfinite(weights).all()):
        raise ValueError("Expected finite square layers with shape (depth, width, width)")
    n = weights.shape[-1]
    teacher = [_dyadic_layer(w) for w in weights]
    exponent = sum(e for _, e in teacher)
    columns = []
    for query in np.eye(n, dtype=object):
        y = query
        for nums, _ in teacher:
            y = nums @ y
        columns.append(y)
    # Cancel powers of two shared by all coefficients and the denominator.
    common = min(((a & -a).bit_length() - 1 for col in columns for a in col if a),
                 default=exponent)
    shift = min(exponent, common)
    tape = tuple(tuple(columns[(i - t) % n][i] >> shift for t in range(n)) for i in range(n))
    return Ring(tape, exponent - shift)


def _independent_product(layers):
    """Compose in the opposite association with individually reduced rationals."""
    exact = np.frompyfunc(lambda x: Fraction(float(x)), 1, 1)(layers)
    product = exact[-1]
    for w in exact[-2::-1]:
        product = product @ w
    return product


def certify(layers, folder):
    """Export, reload, and compare every coefficient with an independent product."""
    program = extract(layers)
    path = Path(folder) / "exact_ring.json"
    program.save(path)
    loaded = Ring.load(path)
    if loaded != program:
        raise ArithmeticError("Program changed during serialization")
    n = len(loaded.tape)
    reference = _independent_product(np.asarray(layers, dtype=np.float64))
    basis = np.eye(n, dtype=object)
    observed = np.asarray([loaded.run(x) for x in basis], dtype=object).T
    mismatches = int(np.count_nonzero(observed != reference))
    rng = np.random.default_rng(SEED)
    examples = rng.integers(-(2**20), 2**20, (EXAMPLES, n)).astype(object)
    actual = np.asarray([loaded.run(x) for x in examples], dtype=object).T
    example_errors = int(np.count_nonzero(actual != reference @ examples.T))
    if mismatches or example_errors:
        raise ArithmeticError(f"Exact check failed for {mismatches} coefficients and "
                              f"{example_errors} example outputs")
    bits = [a.bit_length() for row in loaded.tape for a in row]
    return dict(sites=n, ticks=n, tape_entries=n*n, basis_queries=n, basis_coefficients=n*n,
                basis_mismatches=mismatches, examples=EXAMPLES, example_values=EXAMPLES*n,
                example_mismatches=example_errors, seed=SEED, verified=True,
                denominator_exponent=loaded.denominator_exponent, max_numerator_bits=max(bits),
                sum_numerator_bits=sum(bits), file_bytes=path.stat().st_size)
