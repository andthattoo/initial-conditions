"""Standalone storage and execution for Experiment 22. Input units are pixels / 256."""
from dataclasses import dataclass
from struct import Struct

import numpy as np
from scipy.fft import dctn

from mnist_lattice import _accumulate, _order, run
import oscillator_pack

DIMS = (784, 32, 32, 32, 32, 10)
_HEADER = Struct("<4sBB")


def frequencies():
    """A fixed radial ordering with row-major tie breaking."""
    row, col = np.indices((28, 28))
    return np.argsort((row**2 + col**2).ravel(), kind="stable")


def cosine(x):
    return dctn(x.reshape(-1, 28, 28), axes=(-2, -1), norm="ortho").reshape(-1, 784)


def _layout(widths, bits):
    if (not 2 <= bits <= 24 or widths.shape != (784,) or widths.dtype.kind not in "ui"
            or np.any((widths != 0) & ((widths < 2) | (widths > 24))) or not np.any(widths)):
        raise ValueError("Invalid precision layout")
    cols = widths[widths != 0].astype(int)
    return [cols] + [np.full(32, bits, dtype=int) for _ in range(4)]


def _limits(w):
    return (1 << (w - 1)) - 1


def pack_ring(maps, widths, bits, use_dct=False):
    """The first map has one column for each retained pixel or frequency in order."""
    widths = np.asarray(widths)
    layout = _layout(widths, bits)
    header = _HEADER.pack(b"MRG1", int(use_dct), bits) + widths.astype(np.uint8).tobytes()
    scales, rows = [], []
    for w, layer, n in zip(layout, maps, DIMS[1:], strict=True):
        if layer.shape != (n, len(w)) or not np.isfinite(layer).all():
            raise ValueError("Invalid tape dimensions or values")
        scale = np.max(abs(layer), axis=1)
        scale[scale == 0] = 1.
        scales.extend(scale)
        lim = _limits(w)
        q = np.rint(layer / scale[:, None] * lim).astype(np.int64) + lim
        shifts = np.arange(w.max())
        rows.append(((q[:, :, None] >> shifts) & 1)[:, shifts < w[:, None]].ravel())
    codes = np.packbits(np.concatenate(rows).astype(np.uint8), bitorder="little")
    return header + np.asarray(scales, dtype="<f8").tobytes() + codes.tobytes()


def _clocks(layer, n=32):
    """Wire incoming columns to the tick when each site receives that column."""
    out = np.zeros(((layer.shape[1]+n-1)//n, n, len(layer)), dtype=float)
    for i, row in enumerate(layer):
        for j in _order(n, len(row), i):
            out[j//n, (i-j) % n, i] = row[j]
    return out


@dataclass
class Ring:
    columns: np.ndarray
    use_dct: bool
    clocks: list

    def execute(self, x):
        x = cosine(x) if self.use_dct else x
        x = x[:, self.columns]
        for k, clocks in enumerate(self.clocks):
            x = _accumulate(x.T, clocks).T
            if k + 1 < len(self.clocks):
                np.maximum(x, 0, out=x)
        return x


def unpack_ring(payload):
    start = _HEADER.size + DIMS[0]
    offset = start + 8 * sum(DIMS[1:])
    if len(payload) < offset:
        raise ValueError("Truncated header")
    magic, mode, bits = _HEADER.unpack_from(payload)
    if magic != b"MRG1" or mode not in (0, 1):
        raise ValueError("Invalid format")
    widths = np.frombuffer(payload, np.uint8, DIMS[0], _HEADER.size)
    layout = _layout(widths, bits)
    scales = np.frombuffer(payload, "<f8", sum(DIMS[1:]), start)
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Invalid scales")
    length = sum(int(w.sum())*n for w, n in zip(layout, DIMS[1:]))
    if len(payload) != offset + (length + 7)//8:
        raise ValueError("Invalid bitstream length")
    stream = np.unpackbits(np.frombuffer(payload, np.uint8, offset=offset), bitorder="little")
    out = []
    pos = 0
    for w, n in zip(layout, DIMS[1:]):
        length = n*int(w.sum())
        shifts = np.arange(w.max())
        lanes = np.zeros((n, len(w), len(shifts)), dtype=np.uint8)
        lanes[:, shifts < w[:, None]] = stream[pos:pos+length].reshape(n, -1)
        lim = _limits(w)
        q = (lanes << shifts).sum(axis=2) - lim
        if np.any(abs(q) > lim):
            raise ValueError("Invalid code")
        out.append(_clocks(q * (scales[:n, None] / lim)))
        scales, pos = scales[n:], pos+length
    return Ring(np.flatnonzero(widths), bool(mode), out)


def predict(payload, x):
    """Return scores using only the supplied bytes and input, with FP64 arithmetic."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2) or x.shape[-1] != 784 or x.size == 0:
        raise ValueError("Expected flattened images")
    if payload[:4] == b"OSC1":
        return run(oscillator_pack.unpack(payload), x)
    ring = unpack_ring(payload)
    flat = x.reshape(-1, 784)
    y = np.vstack([ring.execute(flat[i:i+1024]) for i in range(0, len(flat), 1024)])
    return y.reshape(*x.shape[:-1], 10)
