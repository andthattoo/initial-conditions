"""Local exact and rotation programs for any positive number of square maps."""
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
import json
from math import gcd, lcm
from pathlib import Path

import numpy as np

from linear_lattice import Program, compile_map, tick as turn_tick


FORMAT = "recursive-relu-ring-v1"
Tape = tuple[tuple[int, ...], ...]
Scales = tuple[Fraction, ...]


def _fraction(value):
    return Fraction(value.item() if isinstance(value, np.generic) else value)


def _integers(values):
    """Clear denominators, including for non-dyadic rational inputs."""
    qs = tuple(_fraction(x) for x in values)
    d = lcm(*(x.denominator for x in qs))
    return tuple(x.numerator * (d // x.denominator) for x in qs), d


def _primitive(values):
    """Write a rational row as positive scale times a primitive signed integer row."""
    nums, d = _integers(values)
    common = gcd(*nums) or 1
    return tuple(x // common for x in nums), Fraction(common, d)


@dataclass(frozen=True)
class State:
    travel: tuple[int, ...]
    accumulator: tuple[int, ...]
    phase: int
    denominator: int
    scales: Scales

    @property
    def signal(self):
        return tuple(v * s / self.denominator for v, s in
                     zip(self.travel, self.scales, strict=True))


@dataclass(frozen=True)
class ExactProgram:
    """One local integer tape per stage and site, plus positive row factors.

    At compilation, absorb each stage's row scales into the next stage's
    columns. ReLU commutes with positive scaling. The ring therefore works
    entirely on integer signals until the final rational readout.
    """
    tapes: tuple[Tape, ...]
    scales: tuple[Scales, ...]

    def __post_init__(self):
        if not self.tapes or not self.tapes[0] or len(self.scales) != len(self.tapes):
            raise ValueError("Expected at least one stage with matching scales")
        n = self.width
        for tape, scales in zip(self.tapes, self.scales):
            if len(tape) != n or any(len(row) != n for row in tape):
                raise ValueError("Every stage must have the same square shape")
            if len(scales) != n or any(not isinstance(s, Fraction) or s <= 0 for s in scales):
                raise ValueError("Expected one positive rational factor per site")

    @classmethod
    def from_maps(cls, *maps):
        if not maps:
            raise ValueError("No maps supplied")
        tapes, scales = [], []
        for matrix in maps:
            m = np.asarray(matrix, dtype=object)
            if m.ndim != 2 or not m.size or m.shape[0] != m.shape[1]:
                raise ValueError("Expected square nonempty matrices")
            n = len(m)
            previous = scales[-1] if scales else (Fraction(1),) * n
            if len(previous) != n:
                raise ValueError("Stage widths differ")
            tape, factors = [], []
            for i, row in enumerate(m):
                nums, s = _primitive(_fraction(x) * p for x, p in zip(row, previous))
                tape.append(tuple(nums[(i-t) % n] for t in range(n)))
                factors.append(s)
            tapes.append(tuple(tape))
            scales.append(tuple(factors))
        return cls(tuple(tapes), tuple(scales))

    @property
    def width(self):
        return len(self.tapes[0])

    @property
    def ticks(self):
        return len(self.tapes) * self.width

    @cached_property
    def output_units(self):
        """Fixed local integer multipliers restore common units at the last tick."""
        return _integers(self.scales[-1])

    def maps(self):
        """Reconstruct the original column-vector maps for auditing."""
        n = self.width
        previous = (Fraction(1),) * n
        result = []
        for tape, factors in zip(self.tapes, self.scales):
            result.append(np.array([[tape[i][(i-j) % n] * factors[i] / previous[j]
                                     for j in range(n)] for i in range(n)], dtype=object))
            previous = factors
        return tuple(result)

    def start(self, x):
        if len(x) != self.width:
            raise ValueError("Input width differs from ring width")
        travel, d = _integers(x)
        return State(travel, (0,) * self.width, 0, d, (Fraction(1),) * self.width)

    def tick(self, state):
        """Multiply, accumulate, and shift one site right or begin the next stage."""
        n = self.width
        stage, t = divmod(state.phase, n)
        tape = self.tapes[stage]
        sums = tuple(a + x * row[t] for a, x, row in
                     zip(state.accumulator, state.travel, tape, strict=True))
        phase = (state.phase + 1) % self.ticks
        if t + 1 < n:
            travel = state.travel[-1:] + state.travel[:-1]
            scales = state.scales[-1:] + state.scales[:-1]
            return State(travel, sums, phase, state.denominator, scales)
        if phase:
            return State(tuple(max(0, v) for v in sums), (0,) * n,
                         phase, state.denominator, self.scales[stage])
        multipliers, d = self.output_units
        out = tuple(v * m for v, m in zip(sums, multipliers))
        return State(out, (0,) * n, 0, state.denominator * d, (Fraction(1),) * n)

    def run(self, x):
        state = self.start(x)
        for _ in range(self.ticks):
            state = self.tick(state)
        return state.signal

    def save(self, path):
        # Hex literals round-trip even for integers above Python's decimal digit limit.
        data = dict(format=FORMAT,
                    scales=[[[format(s.numerator, "x"), format(s.denominator, "x")]
                             for s in stage] for stage in self.scales],
                    tapes=[[[format(x, "x") for x in row] for row in tape]
                           for tape in self.tapes])
        Path(path).write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != FORMAT:
            raise ValueError("Unknown recursive ring format")
        scales = tuple(tuple(Fraction(int(a, 16), int(b, 16)) for a, b in stage)
                       for stage in data["scales"])
        tapes = tuple(tuple(tuple(int(x, 16) for x in row) for row in tape)
                      for tape in data["tapes"])
        return cls(tapes, scales)


def compile_turns(*maps):
    """Compile each square map into a nearest-neighbor rotation mesh."""
    return Program.chain(compile_map(np.asarray(m, dtype=np.float64)) for m in maps)


def run(program, x, dtype=np.float64, gates=None):
    """Apply one period. Gates default to ReLU at every internal boundary."""
    switches = (True,) * (program.count-1) if gates is None else tuple(gates)
    if len(switches) != program.count - 1:
        raise ValueError("Expected one switch per internal boundary")
    state = np.array(x, dtype=dtype, copy=True)
    if state.ndim == 0 or state.shape[-1] != program.width:
        raise ValueError("Input width differs from oscillator width")
    tape = program.tape(dtype)
    length = program.period // program.count
    mask = np.zeros(program.period, dtype=bool)
    mask[length-1:-1:length] = switches
    for _ in range(program.period):
        state, tape = turn_tick(state, tape)
        if mask[0]:
            np.maximum(state, 0, out=state)
        mask = np.roll(mask, -1)
    return state
