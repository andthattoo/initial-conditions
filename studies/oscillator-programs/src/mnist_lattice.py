"""Stream rectangular inputs through a fixed-width ReLU lattice.

Each input block is loaded once. Accumulators persist between blocks and
the first ReLU waits for their sum. Only output sites with scores need
last-stage tapes. Neither runtime calls the original maps.
"""
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from linear_lattice import compile_map, eliminate, mesh
from recursive_relu_lattice import _integers, _primitive


_FORMAT = "streamed-relu-ring-v1"


def _validate(dims):
    if (len(dims) < 3 or min(dims) < 1 or len(set(dims[1:-1])) != 1
            or dims[-1] > dims[1]):
        raise ValueError("Expected fixed hidden width and one score per output site")


def _dimensions(maps):
    if not maps or any(m.ndim != 2 for m in maps):
        raise ValueError("Expected a sequence of matrices")
    dims = (maps[0].shape[1], *(len(m) for m in maps))
    _validate(dims)
    if any(m.shape[1] != d for m, d in zip(maps, dims)):
        raise ValueError("Incompatible map sizes")
    return dims


def _fraction(x):
    q = Fraction(x.item() if isinstance(x, np.generic) else x)
    return Fraction(int(q.numerator), int(q.denominator))


def _order(n, inputs, site):
    # Omit deterministic zero-padding positions in the final input block.
    for offset in range(0, inputs, n):
        for t in range(n):
            j = offset + (site - t) % n
            if j < inputs:
                yield j


def _expand(tape, n):
    """Unpack the clocks once, indexed by input block, tick and site."""
    d = len(tape[0])
    out = np.zeros(((d + n - 1) // n, n, len(tape)), dtype=object)
    for i, row in enumerate(tape):
        for j, value in zip(_order(n, d, i), row, strict=True):
            out[j // n, (i - j) % n, i] = value
    return out


def _accumulate(x, clocks):
    """Vectorize the same shift-and-add tick over sites and examples."""
    _, n, m = clocks.shape
    out = np.zeros((m, x.shape[1]), dtype=x.dtype)
    window = np.zeros((2*n, x.shape[1]), dtype=x.dtype)
    for k, block in enumerate(clocks):
        signal = x[k*n:(k+1)*n]
        window[:len(signal)] = signal
        window[len(signal):n] = 0
        window[n:] = window[:n]
        for t, weights in enumerate(block):
            # A sliding view into two signal copies rotates one site right.
            out += window[n-t:n-t+m] * weights[:, None]
    return out


def _limbs(clocks, bits):
    """Signed radix digits, largest first. No carries until all blocks sum."""
    size = max(abs(v).bit_length() for v in clocks.flat)
    mask = (1 << bits) - 1
    return tuple(np.fromiter(
        (((abs(v) >> shift) & mask) * (-1 if v < 0 else 1) for v in clocks.flat),
        dtype=np.int64, count=clocks.size).reshape(clocks.shape)
        for shift in reversed(range(0, max(1, size), bits)))


@dataclass(frozen=True)
class ExactProgram:
    tapes: tuple
    scales: tuple

    def __post_init__(self):
        if not self.tapes or not self.tapes[0] or len(self.scales) != len(self.tapes):
            raise ValueError("No matching tapes and scales")
        _validate(self.dims)
        for tape, scales, d in zip(self.tapes, self.scales, self.dims):
            if any(len(row) != d for row in tape) or len(tape) != len(scales):
                raise ValueError("Wrong number of tape values")
            if any(not isinstance(s, Fraction) or s <= 0 for s in scales):
                raise ValueError("Expected positive rational scales")

    @classmethod
    def from_maps(cls, *maps):
        maps = tuple(np.asarray(m, dtype=object) for m in maps)
        d, n, *_ = _dimensions(maps)
        previous = (Fraction(1),) * d
        tapes, scales = [], []
        for m in maps:
            tape, factors = [], []
            for i, row in enumerate(m):
                # Positive row scales commute through the next ReLU.
                nums, s = _primitive(_fraction(x) * p for x, p in zip(row, previous))
                tape.append(tuple(nums[j] for j in _order(n, len(row), i)))
                factors.append(s)
            tapes.append(tuple(tape))
            previous = tuple(factors)
            scales.append(previous)
        return cls(tuple(tapes), tuple(scales))

    @property
    def dims(self):
        return (len(self.tapes[0][0]), *(len(t) for t in self.tapes))

    @property
    def width(self):
        return len(self.tapes[0])

    @property
    def ticks(self):
        n = self.width
        return n * ((self.dims[0] + n - 1) // n + len(self.tapes) - 1)

    def maps(self):
        """Recover the rational column-vector maps for independent audits."""
        previous = (Fraction(1),) * self.dims[0]
        result = []
        for tape, factors in zip(self.tapes, self.scales):
            m = np.empty((len(tape), len(previous)), dtype=object)
            for i, row in enumerate(tape):
                for j, v in zip(_order(self.width, len(row), i), row, strict=True):
                    m[i, j] = v * factors[i] / previous[j]
            result.append(m)
            previous = factors
        return tuple(result)

    def run(self, x):
        """Scalar reference implementation of the ring with explicit shifts."""
        if np.shape(x) != (self.dims[0],):
            raise ValueError("Expected a single input vector")
        signal, denominator = _integers(_fraction(v) for v in x)
        n = self.width
        for stage, tape in enumerate(self.tapes):
            cursors = [iter(row) for row in tape]
            acc = [0] * len(tape)
            for start in range(0, len(signal), n):
                block = signal[start:start+n]
                travel = block + (0,) * (n - len(block))
                for t in range(n):
                    for i, cursor in enumerate(cursors):
                        if (i-t) % n < len(block):
                            acc[i] += travel[i] * next(cursor)
                    travel = travel[-1:] + travel[:-1]
            if stage + 1 < len(self.tapes):
                signal = tuple(max(0, value) for value in acc)
        return tuple(v * s / denominator for v, s in zip(acc, self.scales[-1]))

    def test_batch(self, x):
        """Return (integer scores, common denominator) for raw integer inputs.

        For pixels interpreted as x/256, multiply the denominator by 256.
        There are no biases, so only one normalization factor is needed.
        """
        x = np.asarray(x)
        d = self.dims[0]
        if x.ndim != 2 or x.shape[1] != d or x.dtype.kind not in "iu":
            raise ValueError("Expected a batch of integer vectors")
        peak = max(abs(int(x.min(initial=0))), abs(int(x.max(initial=0))))
        # d * peak * (2**bits - 1) < 2**63 bounds every partial sum.
        bits = min(62, 63 - (d * peak).bit_length())
        first, *rest = [_expand(tape, self.width) for tape in self.tapes]
        digits = _limbs(first, bits) if bits > 0 else ()
        multipliers, denominator = _integers(self.scales[-1])
        out = np.empty((len(x), len(multipliers)), dtype=object)
        for start in range(0, len(x), 1024):
            tile = x[start:start+1024].T
            if digits:
                pixels = np.ascontiguousarray(tile, dtype=np.int64)
                state = _accumulate(pixels, digits[0]).astype(object)
                for limb in digits[1:]:
                    state = (state << bits) + _accumulate(pixels, limb).astype(object)
            else:
                state = _accumulate(tile.astype(object), first)
            for clocks in rest:
                np.maximum(state, 0, out=state)
                state = _accumulate(state, clocks)
            out[start:start+1024] = state.T * np.asarray(multipliers, dtype=object)
        return out, denominator

    def save(self, path):
        data = dict(format=_FORMAT,
                    scales=[[[format(s.numerator, "x"), format(s.denominator, "x")]
                             for s in stage] for stage in self.scales],
                    tapes=[[[format(v, "x") for v in row] for row in tape]
                           for tape in self.tapes])
        Path(path).write_text(json.dumps(data, separators=(",", ":")) + "\n",
                              encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != _FORMAT:
            raise ValueError("Unknown ring format")
        scales = tuple(tuple(Fraction(int(a, 16), int(b, 16)) for a, b in stage)
                       for stage in data["scales"])
        tapes = tuple(tuple(tuple(int(v, 16) for v in row) for row in tape)
                      for tape in data["tapes"])
        return cls(tapes, scales)


def _blocks(dims):
    n = dims[1]
    for stage, (d, m) in enumerate(zip(dims, dims[1:])):
        for start in range(0, d, n):
            yield stage, start, min(d - start, n), m


def _angles(n, k):
    return k * n - k * (k + 1) // 2


def _duration(n, k):
    return max(0, n + min(k, n - 1) - 2)


@dataclass(frozen=True)
class Program:
    dims: tuple
    values: np.ndarray

    def __post_init__(self):
        _validate(self.dims)
        count = sum(d * m for d, m in zip(self.dims, self.dims[1:]))
        if (self.values.shape != (count,) or self.values.dtype.kind != "f"
                or not np.isfinite(self.values).all()):
            raise ValueError("Invalid rotation tape")

    @property
    def width(self):
        return self.dims[1]

    @property
    def scalars(self):
        return self.values.size

    @property
    def period(self):
        return sum(_duration(d, min(d, m)) + 1 + _duration(m, min(d, m))
                   for _, _, d, m in _blocks(self.dims))

    def save(self, path):
        with Path(path).open("wb") as stream:
            np.savez(stream, dims=self.dims, values=self.values)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(tuple(map(int, data["dims"])), data["values"])


def compile_turns(*maps):
    """Factor each input block, hidden map and readout into local turns."""
    maps = tuple(np.asarray(m, dtype=np.float64) for m in maps)
    dims = _dimensions(maps)
    values = []
    for stage, start, d, m in _blocks(dims):
        block = maps[stage][:, start:start+d]
        if d == m:
            p = compile_map(block)
            values.extend((p.right[0], p.gain[0], p.left[0]))
        else:
            # Only the first k columns of each orthogonal factor matter.
            # Later eliminations touch only discarded or zero-padded sites.
            u, sigma, vt = np.linalg.svd(block, full_matrices=True)
            k = min(d, m)
            left, du = eliminate(u)
            right, dv = eliminate(vt.T)
            values.extend((right[:_angles(d, k)], du[:k] * sigma * dv[:k],
                           left[:_angles(m, k)]))
    return Program(dims, np.concatenate(values))


def _rotations(n, k, angles, inverse):
    """Unpack disjoint nearest-neighbor rotations in clock order."""
    ticks = [[] for _ in range(_duration(n, k))]
    for (tick, site), angle in zip(mesh(n), angles):
        ticks[tick].append((site, angle))
    turns = []
    for pairs in reversed(ticks) if inverse else ticks:
        first, last = pairs[0][0], pairs[-1][0]
        theta = np.array([a for _, a in pairs])[:, None]
        turns.append((slice(first, last+1, 2), slice(first+1, last+2, 2),
                      np.cos(theta), np.sin(-theta if inverse else theta)))
    return turns


def _unpack(program, dtype):
    groups = [[] for _ in program.dims[1:]]
    values = program.values.astype(dtype, copy=False)
    cursor = 0
    for stage, start, d, m in _blocks(program.dims):
        k = min(d, m)
        mid = cursor + _angles(d, k)
        end = mid + k + _angles(m, k)
        right = _rotations(d, k, values[cursor:mid], False)
        left = _rotations(m, k, values[mid+k:end], True)
        groups[stage].append((slice(start, start+d), right, values[mid:mid+k], left))
        cursor = end
    return groups


def _turn(x, turns):
    for i, j, c, s in turns:
        a = c * x[i] - s * x[j]
        x[j] = s * x[i] + c * x[j]
        x[i] = a


def run(program, x, dtype=np.float64):
    """Apply one oscillator period to one image or a batch, in input units."""
    if np.dtype(dtype) not in (np.dtype("float64"), np.dtype("float32")):
        raise TypeError("Use float32 or float64")
    x = np.asarray(x)
    if not x.ndim or x.shape[-1] != program.dims[0]:
        raise ValueError("Input width differs from compiled program")
    shape = (*x.shape[:-1], program.dims[-1])
    flat = x.reshape(-1, program.dims[0])
    out = np.empty((len(flat), program.dims[-1]), dtype=dtype)
    groups = _unpack(program, dtype)
    for start in range(0, len(flat), 1024):
        state = np.array(flat[start:start+1024].T, dtype=dtype, order="C", copy=True)
        for stage, blocks in enumerate(groups):
            acc = np.zeros((program.dims[stage+1], state.shape[1]), dtype=dtype)
            for section, right, gain, left in blocks:
                signal = state[section]
                _turn(signal, right)
                pulse = np.zeros_like(acc)
                pulse[:len(gain)] = gain[:, None] * signal[:len(gain)]
                _turn(pulse, left)
                acc += pulse
            if stage + 1 < len(groups):
                np.maximum(acc, 0, out=acc)
            state = acc
        out[start:start+1024] = state.T
    return out.reshape(shape)
