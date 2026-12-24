"""Fixed factor pairs for the 192-mode flat baseline of Experiment 24."""
from hashlib import sha256
from operator import index
from pathlib import Path

import numpy as np

import frequency_law
import packed_mnist


_LAWS = {80: "law_43.flw", 96: "law_51.flw"}
_DIRECTORY = Path(__file__).resolve().parents[1] / "results" / "mnist_23"


def _learned(rank):
    if rank not in _LAWS:
        raise ValueError("The frozen FP16 laws have ranks 80 and 96")
    raw = (_DIRECTORY / _LAWS[rank]).read_bytes()
    if not raw.startswith(b"FLW1\x10"):
        raise ValueError("Expected the FP16 source law")
    factors = frequency_law.unpack(raw)
    if factors[0].shape[1] != rank:
        raise ValueError("Unexpected source law rank")
    return tuple(a.astype(np.float32) for a in factors)


def start_g(rank):
    """Return a fresh copy of the original augmented law's ten gain rows."""
    return _learned(index(rank))[0]


def basis(kind, rank):
    """Return independent float32 arrays U, V, each with shape (32, rank)."""
    rank = index(rank)
    if not 1 <= rank <= 32**2:
        raise ValueError("Expected one to 1024 matrix atoms")
    if kind == "learned":
        return _learned(rank)[1:]
    if kind == "random":
        rng = np.random.default_rng(24001)
        return tuple(rng.standard_normal((32, rank)).astype(np.float32)
                     for _ in range(2))
    if kind == "analytic":
        # RMS-one DCT-IV columns. Every 32 atoms use both complete mode
        # sets, since 13 is odd. The odd stride 7 gives distinct pairs for
        # every group, hence Frobenius-orthogonal rank-one outer products.
        t = np.arange(32) + 0.5
        modes = np.sqrt(2) * np.cos((np.pi / 32) * np.outer(t, t))
        r = np.arange(rank)
        pairs = (r % 32, (13*r + 7*(r // 32)) % 32)
        return tuple(np.ascontiguousarray(modes[:, cols], dtype=np.float32)
                     for cols in pairs)
    raise ValueError("Expected 'analytic', 'random' or 'learned'")


def digest(u, v):
    """SHA-256 of U followed by V, in C order as little-endian float32."""
    h = sha256()
    for array in (u, v):
        h.update(np.asarray(array, dtype="<f4").tobytes(order="C"))
    return h.hexdigest()


def predict(x, g, u, v):
    """Score flattened pixel/256 inputs from the supplied, unquantized arrays."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2) or x.shape[-1] != 784 or not x.size:
        raise ValueError("Expected flattened images")
    weights = frequency_law.maps(g, u, v)
    ring = packed_mnist.Ring(columns=packed_mnist.frequencies()[:192], use_dct=True,
                            clocks=[packed_mnist._clocks(w) for w in weights])
    flat = x.reshape(-1, 784)
    y = np.vstack([ring.execute(flat[i:i+1024]) for i in range(0, len(flat), 1024)])
    return y.reshape(*x.shape[:-1], 10)
