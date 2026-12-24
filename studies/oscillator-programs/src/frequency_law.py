"""FLW1 factor storage and standalone radial-DCT ring execution.

The little-endian header contains magic/version, bits, three row counts and
rank. The body stores G,U,V in order, either as IEEE floats or as one float32
maximum per factor column followed by a continuous LSB-first index stream.
"""
from operator import index
from struct import Struct

import numpy as np

import packed_mnist


_HEADER = Struct("<4sBBBBI")
_DIMS = (10, 32, 32)
_BITS = (10, 12, 16, 32)


def _factors(g, u, v):
    arrays = tuple(np.asarray(x) for x in (g, u, v))
    for a, rows in zip(arrays, _DIMS):
        if (a.ndim != 2 or a.shape[0] != rows or not a.shape[1]
                or a.shape[1] != arrays[0].shape[1] or a.dtype.kind not in "iuf"):
            raise ValueError("Expected real factors (10,R), (32,R), (32,R)")
    result = tuple(a.astype(np.float64, copy=False) for a in arrays)
    if not all(np.isfinite(a).all() for a in result):
        raise ValueError("Nonfinite factor")
    return result


def maps(g, u, v):
    """Generate the five column-vector maps in radial input order."""
    g, u, v = _factors(g, u, v)
    blocks = np.einsum("br,ir,jr->bij", g, u, v, optimize=True)
    return (np.hstack(blocks[:6]), blocks[6], blocks[7], blocks[8], blocks[9, :10])


def pack(g, u, v, bits):
    """Serialize just the three factors, including every scale and dimension."""
    try:
        bits = index(bits)
    except TypeError as exc:
        raise ValueError("Expected an integer precision") from exc
    if bits not in _BITS:
        raise ValueError("Use 10, 12, 16 or 32 bits")
    factors = _factors(g, u, v)
    rank = factors[0].shape[1]
    if rank >= 2**32:
        raise ValueError("Rank exceeds uint32")
    header = _HEADER.pack(b"FLW1", bits, *_DIMS, rank)
    if bits >= 16:
        with np.errstate(over="ignore"):
            values = np.vstack(factors).astype("<f2" if bits == 16 else "<f4")
        if not np.isfinite(values).all():
            raise ValueError("Factors exceed IEEE precision range")
        return header + values.tobytes()

    maxima = np.stack([np.abs(a).max(axis=0) for a in factors])
    with np.errstate(over="ignore", under="ignore"):
        scales = maxima.astype("<f4")
    if not np.isfinite(scales).all() or ((scales == 0) & (maxima != 0)).any():
        raise ValueError("Column maximum exceeds float32 scale range")
    limit = (1 << (bits - 1)) - 1
    codes = []
    for a, scale in zip(factors, scales):
        normalized = a / np.where(scale == 0, 1, scale)
        codes.append(np.rint(normalized.clip(-1, 1) * limit) + limit)
    indices = np.vstack(codes).astype(np.uint16).reshape(-1, 1)
    lanes = (indices >> np.arange(bits, dtype=np.uint16)) & 1
    stream = np.packbits(lanes.astype(np.uint8), bitorder="little")
    return header + scales.tobytes() + stream.tobytes()


def unpack(raw):
    """Validate an FLW1 payload and decode three float64 arrays."""
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise ValueError("Expected factor bytes")
    raw = bytes(raw)
    if len(raw) < _HEADER.size:
        raise ValueError("Truncated header")
    magic, bits, ng, nu, nv, rank = _HEADER.unpack_from(raw)
    if (magic != b"FLW1" or bits not in _BITS or (ng, nu, nv) != _DIMS
            or not rank):
        raise ValueError("Invalid FLW1 header")
    count = sum(_DIMS) * rank
    offset = _HEADER.size + (12 * rank if bits < 16 else 0)
    length = count * bits
    if len(raw) != offset + (length + 7) // 8:
        raise ValueError("Incorrect factor payload length")
    if bits >= 16:
        a = np.frombuffer(raw, "<f2" if bits == 16 else "<f4", count, offset)
        return _factors(*np.split(a.reshape(-1, rank), [ng, ng + nu]))

    scales = np.frombuffer(raw, "<f4", 3 * rank, _HEADER.size).reshape(3, rank)
    if not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("Invalid column scales")
    if length % 8 and raw[-1] >> (length % 8):
        raise ValueError("Nonzero final padding")
    stream = np.frombuffer(raw, np.uint8, offset=offset)
    lanes = np.unpackbits(stream, count=length, bitorder="little").reshape(count, bits)
    indices = (lanes << np.arange(bits, dtype=np.uint16)).sum(axis=1, dtype=np.int32)
    limit = (1 << (bits - 1)) - 1
    codes = (indices - limit).reshape(-1, rank)
    factors = []
    for a, scale in zip(np.split(codes, [ng, ng + nu]), scales):
        if (np.abs(a).max(axis=0) != limit * (scale > 0)).any():
            raise ValueError("Invalid code or inconsistent column maximum")
        factors.append((a / limit) * scale)
    return tuple(factors)


def predict(raw, x):
    """Evaluate flattened images already in pixel/256 units, with FP64 arithmetic."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2) or x.shape[-1] != 784 or not x.size:
        raise ValueError("Expected flattened images")
    weights = maps(*unpack(raw))
    ring = packed_mnist.Ring(columns=packed_mnist.frequencies()[:192], use_dct=True,
                            clocks=[packed_mnist._clocks(w) for w in weights])
    flat = x.reshape(-1, 784)
    y = np.vstack([ring.execute(flat[i:i+1024]) for i in range(0, len(flat), 1024)])
    return y.reshape(*x.shape[:-1], 10)


def stream(raw, x):
    """Generate only the 32 (or 10) coefficients required by the current tick.

    The circular read pointer moves one site per tick. The decoder uses no
    materialized connection matrix or cache of generated interactions.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2) or x.shape[-1] != 784 or not x.size:
        raise ValueError("Expected flattened images")
    g, u, v = unpack(raw)
    modes = packed_mnist.cosine(x.reshape(-1, 784))[:, packed_mnist.frequencies()[:192]].T

    def accumulate(b, signal, acc):
        site = np.arange(len(acc))
        for tick in range(32):
            source = (site - tick) % 32
            weight = np.einsum("r,ir,ir->i", g[b], u[:len(acc)], v[source])
            acc += weight[:, None] * signal[source]

    state = np.zeros((32, modes.shape[1]))
    for b in range(6):
        accumulate(b, modes[32*b:32*b+32], state)
    for b in range(6, 10):
        np.maximum(state, 0, out=state)
        out = np.zeros((10 if b == 9 else 32, modes.shape[1]))
        accumulate(b, state, out)
        state = out
    return state.T.reshape(*x.shape[:-1], 10)
