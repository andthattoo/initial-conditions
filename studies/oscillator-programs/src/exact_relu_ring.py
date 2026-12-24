"""An autonomous rational ring for B ReLU(A x), with no dense runtime operations."""
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np


FORMAT = "rational-relu-ring-v1"
ZERO = Fraction(0)
Tape = tuple[tuple[Fraction, ...], ...]


def _rational(v):
    # Convert NumPy scalars to native types to avoid fixed-width integer arithmetic.
    return Fraction(v.item() if isinstance(v, np.generic) else v)


@dataclass(frozen=True)
class State:
    travel: tuple[Fraction, ...]
    accumulator: tuple[Fraction, ...]
    phase: int


@dataclass(frozen=True)
class ExactProgram:
    """Two cyclic coefficient tapes per site. The phase indexes synchronized heads."""
    first: Tape
    second: Tape

    def __post_init__(self):
        n = len(self.first)
        if not n or len(self.second) != n or any(len(row) != n for row in self.first + self.second):
            raise ValueError("Expected two nonempty square tapes of equal width")

    @classmethod
    def from_maps(cls, first, second):
        a, b = (np.asarray(matrix, dtype=object) for matrix in (first, second))
        if a.ndim != 2 or not a.size or a.shape[0] != a.shape[1] or a.shape != b.shape:
            raise ValueError("Expected equally sized nonempty square maps")
        n = len(a)

        def pack(matrix):
            return tuple(tuple(_rational(matrix[i, (i - t) % n]) for t in range(n))
                         for i in range(n))
        return cls(pack(a), pack(b))

    def maps(self):
        """Decode stored maps in column-vector convention for auditing only."""
        n = len(self.first)

        def unpack(tape):
            return np.array([[tape[i][(i - j) % n] for j in range(n)] for i in range(n)],
                            dtype=object)
        return unpack(self.first), unpack(self.second)

    @property
    def ticks(self):
        return 2 * len(self.first)

    def start(self, x):
        if len(x) != len(self.first):
            raise ValueError("Input width differs from ring width")
        return State(tuple(_rational(v) for v in x), (ZERO,) * len(x), 0)

    def tick(self, state):
        """One simultaneous update, using only each site's own data and its left neighbor."""
        n = len(self.first)
        stage, t = divmod(state.phase, n)
        tape = self.first if stage == 0 else self.second
        # At time t, site i holds the stage input that began at site (i-t) mod n.
        sums = tuple(a + x * row[t] for a, x, row in
                     zip(state.accumulator, state.travel, tape, strict=True))
        if t + 1 == n:
            # The sum for row i is already at site i. Feed it directly to the
            # next stage, applying the only rectification at the first boundary.
            travel = tuple(max(ZERO, y) for y in sums) if stage == 0 else sums
            return State(travel, (ZERO,) * n, (state.phase + 1) % self.ticks)
        return State(state.travel[-1:] + state.travel[:-1], sums, state.phase + 1)

    def run(self, x):
        state = self.start(x)
        for _ in range(self.ticks):
            state = self.tick(state)
        return state.travel

    def save(self, path):
        # Hex strings round-trip arbitrarily large rational components.
        def encode(tape):
            return [[[format(q.numerator, "x"), format(q.denominator, "x")] for q in row]
                    for row in tape]
        payload = dict(format=FORMAT, first=encode(self.first), second=encode(self.second))
        Path(path).write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload["format"] != FORMAT:
            raise ValueError("Unknown ReLU ring format")

        def decode(tape):
            return tuple(tuple(Fraction(int(a, 16), int(b, 16)) for a, b in row)
                         for row in tape)
        return cls(decode(payload["first"]), decode(payload["second"]))
