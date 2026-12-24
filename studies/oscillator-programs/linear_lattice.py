"""Compile a square linear map into a nearest-neighbor rotation lattice.

Vectors are stored by row. The mathematical column-vector map y = A x
therefore acts as X -> X @ A.T. Only compilation looks at dense matrices.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def mesh(width):
    """Fixed (tick, left site) geometry for a triangular elimination."""
    if width < 1:
        raise ValueError("Width must be positive")
    return [(2 * col + width - 1 - row, row - 1)
            for col in range(width - 1) for row in range(width - 1, col, -1)]


def half_period(width):
    return max(0, 2 * width - 3)


def eliminate(q):
    """Return angles of the left elimination E and signs with E Q = D."""
    work = np.array(q, dtype=np.float64, copy=True)
    n = len(work)
    angles = []
    for col in range(n - 1):
        for row in range(n - 1, col, -1):
            a, b = work[row - 1, col], work[row, col]
            norm = np.hypot(a, b)
            if norm == 0:
                c, s = 1., 0.
            else:
                c, s = a / norm, -b / norm
            angles.append(np.arctan2(s, c))
            top, bottom = work[row - 1].copy(), work[row].copy()
            work[row - 1] = c * top - s * bottom
            work[row] = s * top + c * bottom
    signs = np.where(np.diag(work) < 0, -1., 1.)
    if not np.allclose(work, np.diag(signs), atol=1e-10, rtol=0):
        raise ArithmeticError("Orthogonal elimination failed")
    return np.array(angles, dtype=np.float64), signs


@dataclass(frozen=True)
class Program:
    """Compressed initial conditions. Left and right each hold n(n-1)/2 angles."""
    right: np.ndarray
    gain: np.ndarray
    left: np.ndarray

    def __post_init__(self):
        if self.gain.ndim != 2 or min(self.gain.shape) < 1:
            raise ValueError("Expected at least one group and one site")
        b, n = self.gain.shape
        shape = (b, n * (n - 1) // 2)
        if self.right.shape != shape or self.left.shape != shape:
            raise ValueError("Wrong number of angles")
        if any(v.dtype.kind != "f" or not np.isfinite(v).all()
               for v in (self.left, self.gain, self.right)):
            raise ValueError("Nonfinite or non-real program")

    @property
    def width(self):
        return self.gain.shape[1]

    @property
    def count(self):
        return self.gain.shape[0]

    @property
    def period(self):
        return self.count * (2 * half_period(self.width) + 1)

    @property
    def scalars(self):
        return self.left.size + self.right.size + self.gain.size

    def save(self, path):
        np.savez(Path(path), right=self.right, gain=self.gain, left=self.left)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as arrays:
            return cls(arrays["right"], arrays["gain"], arrays["left"])

    @classmethod
    def chain(cls, programs):
        programs = tuple(programs)
        if not programs or len({p.width for p in programs}) != 1:
            raise ValueError("Need programs with the same width")
        return cls(*(np.concatenate([getattr(p, name) for p in programs], axis=0)
                     for name in ("right", "gain", "left")))

    def tape(self, dtype=np.float64):
        """Unpack the geometry once. Inactive edges get 0 and idle gains get 1."""
        if np.dtype(dtype) not in (np.dtype("float64"), np.dtype("float32")):
            raise TypeError("Use float32 or float64")
        n, half = self.width, half_period(self.width)
        angles = np.zeros((self.period, n - 1), dtype=dtype)
        gains = np.ones((self.period, n), dtype=dtype)
        for group in range(self.count):
            center = group * (2 * half + 1) + half
            gains[center] = self.gain[group]
            for j, (t, i) in enumerate(mesh(n)):
                angles[center - half + t, i] = self.right[group, j]
                angles[center + half - t, i] = -self.left[group, j]
        return angles, gains


def compile_map(matrix):
    """A = U S V^T = E_U^T (D_U S D_V) E_V. No inverses of singular values."""
    a = np.asarray(matrix)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not len(a) or not np.isrealobj(a):
        raise ValueError("Need a real nonempty square operator")
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite operator")
    u, sigma, vt = np.linalg.svd(a.astype(np.float64), full_matrices=False)
    left, du = eliminate(u)
    right, dv = eliminate(vt.T)
    return Program(right[None], (du * sigma * dv)[None], left[None])


def extract(query, width):
    """One batch of n basis probes. Requires a linear (zero-bias) teacher."""
    out = np.asarray(query(np.eye(width, dtype=np.float64)))
    if out.shape != (width, width):
        raise ValueError("The teacher must preserve shape")
    return compile_map(out.T)


def from_observations(inputs, outputs):
    """Minimum-norm linear fit. A deficient sample only identifies a subspace."""
    x = np.asarray(inputs, dtype=np.float64)
    y = np.asarray(outputs, dtype=np.float64)
    if x.ndim != 2 or x.shape != y.shape or min(x.shape) < 1:
        raise ValueError("Need matching, nonempty observation matrices")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite observations")
    coef, _, rank, singular = np.linalg.lstsq(x, y, rcond=None)
    return compile_map(coef.T), int(rank), singular


def local_step(x, angles, gain):
    """One tick on disjoint edges. Supports a batch or a grid of wavefronts.

    A pair (a,b) becomes (cos(theta)*a - sin(theta)*b,
                           sin(theta)*a + cos(theta)*b).
    The compiler never activates two incident edges, or a gain and a turn
    on the same site. The leftmost and rightmost sites have open boundaries.
    """
    s = np.sin(angles)
    c = np.cos(angles)
    out = x * gain
    out[..., :-1] *= c
    out[..., 1:] *= c
    out[..., :-1] -= s * x[..., 1:]
    out[..., 1:] += s * x[..., :-1]
    return out


def tick(x, tape):
    """Same autonomous law every time. Each edge and site cycles its own tape."""
    angles, gains = tape
    y = local_step(x, angles[0], gains[0])
    return y, (np.roll(angles, -1, axis=0), np.roll(gains, -1, axis=0))


def run(program, x, dtype=np.float64, trace=False):
    """One period. No dense projections, teacher callbacks or host-supplied gates."""
    tape = program.tape(dtype)
    state = np.array(x, dtype=dtype, copy=True)
    if state.ndim == 0 or state.shape[-1] != program.width:
        raise ValueError("Signal width must equal lattice width")
    if trace:
        path = [state.copy()]
    for _ in range(program.period):
        state, tape = tick(state, tape)
        if trace:
            path.append(state)
    return np.stack(path) if trace else state


def stationary_grid(program, x):
    """Alternative fixed linear grid. Apply the same sparse update to ALL rows.

    The coefficients stay at their spatial positions. The input pulse enters row
    zero and propagates toward the last row. No cyclic tapes or timestep index.
    """
    angles, gains = program.tape()
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2) or x.shape[-1] != program.width:
        raise ValueError("Expected vector or batch of vectors")
    grid = np.zeros((*x.shape[:-1], program.period + 1, program.width))
    grid[..., 0, :] = x
    for _ in range(program.period):
        grid[..., 1:, :] = local_step(grid[..., :-1, :], angles, gains)
        grid[..., 0, :] = 0.
    return grid[..., -1, :].copy()


def best_circulant(a):
    """Frobenius projection onto scalar translation-equivariant ring maps."""
    n = len(a)
    rows, cols = np.indices((n, n))
    offsets = (rows - cols) % n
    kernel = np.bincount(offsets.ravel(), weights=a.ravel(), minlength=n) / n
    return kernel[offsets]


def conservative(program, x):
    """Use only rotations internally by coupling each site to an idle auxiliary.

    For one compiled map the signed gains g_i are replaced by angles
    arccos(g_i / scale). The readout is just the first coordinate at each
    site times one global scalar. The discarded coordinates retain energy.
    """
    if program.count != 1:
        raise ValueError("This dilation expects a single global program")
    scale = float(np.max(np.abs(program.gain))) or 1.
    angles, _ = program.tape()
    local = np.zeros((program.period, program.width))
    local[half_period(program.width)] = np.arccos(np.clip(program.gain[0] / scale, -1, 1))
    u = np.asarray(x, dtype=np.float64)
    v = np.zeros_like(u)
    initial = np.sum(u**2, axis=-1)
    worst = 0.
    gain = np.ones(program.width)
    for _ in range(program.period):
        a = local_step(u, angles[0], gain)
        c, s = np.cos(local[0]), np.sin(local[0])
        u, v = c * a - s * v, s * a + c * v
        energy = np.sum(u**2 + v**2, axis=-1)
        error = np.abs(energy - initial) / np.where(initial == 0, 1., initial)
        worst = max(worst, float(np.max(error)))
        angles = np.roll(angles, -1, axis=0)
        local = np.roll(local, -1, axis=0)
    return scale * u, v, scale, worst
