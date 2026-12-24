"""Two local realizations of C ReLU(B ReLU(A x)) from extracted maps."""
from dataclasses import dataclass
from fractions import Fraction
import json
from math import lcm
from pathlib import Path

import numpy as np

from linear_lattice import Program, compile_map, tick as turn_tick


FORMAT = "two-relu-ring-v1"
Tape = tuple[tuple[int, ...], ...]


def _integers(values):
    """Clear denominators once. All subsequent local arithmetic uses integers."""
    qs = [Fraction(x.item() if isinstance(x, np.generic) else x) for x in values]
    scale = lcm(*(q.denominator for q in qs))
    return tuple(q.numerator * (scale // q.denominator) for q in qs), scale


@dataclass(frozen=True)
class State:
    travel: tuple[int, ...]
    accumulator: tuple[int, ...]
    phase: int
    denominator: int

    @property
    def signal(self):
        return tuple(Fraction(v, self.denominator) for v in self.travel)


@dataclass(frozen=True)
class ExactProgram:
    """Three cyclic integer tapes per site, synchronized by a phase modulo 3n."""
    tapes: tuple[Tape, ...]
    scales: tuple[int, ...]

    def __post_init__(self):
        if len(self.tapes) != 3 or len(self.scales) != 3 or not self.tapes[0]:
            raise ValueError("Expected three nonempty stages")
        n = len(self.tapes[0])
        for tape, d in zip(self.tapes, self.scales):
            if len(tape) != n or any(len(row) != n for row in tape):
                raise ValueError("Every stage must have the same square shape")
            if type(d) is not int or d < 1:
                raise ValueError("Invalid scale")

    @classmethod
    def from_maps(cls, a, b, c):
        tapes, scales = [], []
        for matrix in (a, b, c):
            m = np.asarray(matrix, dtype=object)
            if m.ndim != 2 or not m.size or m.shape[0] != m.shape[1]:
                raise ValueError("Expected square nonempty matrices")
            n = len(m)
            nums, d = _integers(m.flat)
            # Entry t at site i multiplies the signal that began at i-t.
            tape = tuple(tuple(nums[i*n + (i-t) % n] for t in range(n)) for i in range(n))
            tapes.append(tape)
            scales.append(d)
        return cls(tuple(tapes), tuple(scales))

    @property
    def width(self):
        return len(self.tapes[0])

    @property
    def ticks(self):
        return 3 * self.width

    def maps(self):
        """Unpack column-vector maps for auditing. The runtime never calls this."""
        n = self.width
        def unpack(tape, d):
            return np.array([[Fraction(tape[i][(i-j) % n], d) for j in range(n)]
                             for i in range(n)], dtype=object)
        return tuple(unpack(tape, d) for tape, d in zip(self.tapes, self.scales))

    def start(self, x):
        if len(x) != self.width:
            raise ValueError("Input width differs from ring width")
        travel, d = _integers(x)
        return State(travel, (0,) * self.width, 0, d)

    def tick(self, state):
        """Simultaneously multiply and add locally, then shift or finish a stage."""
        n = self.width
        stage, t = divmod(state.phase, n)
        tape = self.tapes[stage]
        sums = tuple(a + x * row[t] for a, x, row in
                     zip(state.accumulator, state.travel, tape, strict=True))
        phase = (state.phase + 1) % self.ticks
        if t + 1 < n:
            travel = state.travel[-1:] + state.travel[:-1]
            return State(travel, sums, phase, state.denominator)
        # ReLU commutes with the common positive denominator. The third map
        # keeps its signed output. At each boundary the new signal is local.
        travel = tuple(max(0, v) for v in sums) if stage < 2 else sums
        return State(travel, (0,) * n, phase, state.denominator * self.scales[stage])

    def run(self, x):
        state = self.start(x)
        for _ in range(self.ticks):
            state = self.tick(state)
        return state.signal

    def save(self, path):
        # Hex strings avoid precision loss and decimal digit limits for big integers.
        data = dict(format=FORMAT, scales=[format(s, "x") for s in self.scales],
                    tapes=[[[format(x, "x") for x in row] for row in tape]
                           for tape in self.tapes])
        Path(path).write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != FORMAT:
            raise ValueError("Unknown two-ReLU ring format")
        scales = tuple(int(s, 16) for s in data["scales"])
        tapes = tuple(tuple(tuple(int(x, 16) for x in row) for row in tape)
                      for tape in data["tapes"])
        return cls(tapes, scales)


def compile_turns(a, b, c):
    """Compile the recovered maps into three consecutive neighbor-rotation meshes."""
    return Program.chain(compile_map(np.asarray(m, dtype=np.float64)) for m in (a, b, c))


def run(program, x, dtype=np.float64, gates=(True, True)):
    """Run one autonomous period. The last axis indexes sites, all others batch."""
    if program.count != 3 or len(gates) != 2:
        raise ValueError("Need three rotation meshes and two switch settings")
    state = np.array(x, dtype=dtype, copy=True)
    if state.ndim == 0 or state.shape[-1] != program.width:
        raise ValueError("Input width differs from oscillator width")
    tape = program.tape(dtype)
    length = program.period // 3
    mask = np.zeros(program.period, dtype=bool)
    mask[length-1], mask[2*length-1] = gates
    for _ in range(program.period):
        state, tape = turn_tick(state, tape)
        if mask[0]:
            np.maximum(state, 0, out=state)
        mask = np.roll(mask, -1)
    return state
