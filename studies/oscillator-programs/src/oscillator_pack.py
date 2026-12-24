"""Self-contained OSC1 tapes. All fields are little endian.

The header stores magic/version, bit width, dimension count and uint32
dimensions. IEEE tapes then store raw float32/64 values. Quantized tapes
store one float64 absolute gain maximum per block, followed by a single
LSB-first stream of fixed-width codes with zero padding only at the end.
"""
from operator import index
from struct import Struct

import numpy as np

from mnist_lattice import Program, _angles, _blocks, _validate


_HEADER = Struct("<4sBI")
_MAGIC = b"OSC1"
_WIDTHS = (*range(4, 25), 32, 64)


def _gains(dims):
    offset = 0
    for _, _, d, m in _blocks(dims):
        k = min(d, m)
        first = offset + _angles(d, k)
        yield slice(first, first + k)
        offset += d * m


def pack(program, bits):
    """Return all metadata, scales and indices as a single bytes object."""
    try:
        bits = index(bits)
    except TypeError as exc:
        raise ValueError("Expected an integer bit width") from exc
    if bits not in _WIDTHS:
        raise ValueError("Use 4 through 24, 32 or 64 bits")
    dims = tuple(map(index, program.dims))
    if max(dims) >= 2**32:
        raise ValueError("Dimension exceeds uint32")
    header = _HEADER.pack(_MAGIC, bits, len(dims)) + np.asarray(dims, "<u4").tobytes()
    with np.errstate(over="ignore"):
        values = program.values.astype("<f4" if bits == 32 else "<f8")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite or unrepresentable tape value")
    if bits >= 32:
        return header + values.tobytes()

    # All entries except gains are angles. Preserve both endpoints of
    # [-pi, pi], reducing out-of-range equivalent rotations periodically.
    normalized = values / np.pi
    scales = []
    for section in _gains(dims):
        gain = values[section]
        scale = np.abs(gain).max()
        scales.append(scale)
        normalized[section] = gain / scale if scale else 0
    outside = np.abs(normalized) > 1
    reduced = np.remainder(values[outside], 2 * np.pi)
    normalized[outside] = np.where(reduced > np.pi, reduced - 2*np.pi, reduced) / np.pi
    limit = (1 << (bits - 1)) - 1
    codes = (np.rint(normalized * limit) + limit).astype(np.uint32)
    lanes = (codes[:, None] >> np.arange(bits, dtype=np.uint32)) & 1
    stream = np.packbits(lanes.astype(np.uint8), bitorder="little")
    return header + np.asarray(scales, "<f8").tobytes() + stream.tobytes()


def unpack(payload):
    """Validate an OSC1 payload and return an executable Program."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise ValueError("Expected a byte string")
    payload = bytes(payload)
    if len(payload) < _HEADER.size:
        raise ValueError("Truncated header")
    magic, bits, ndims = _HEADER.unpack_from(payload)
    start = _HEADER.size + ndims * 4
    if magic != _MAGIC or bits not in _WIDTHS or ndims < 3 or start > len(payload):
        raise ValueError("Invalid OSC1 header")
    dims = tuple(map(int, np.frombuffer(payload, "<u4", ndims, _HEADER.size)))
    _validate(dims)
    count = sum(d * m for d, m in zip(dims, dims[1:]))
    blocks = (dims[0] + dims[1] - 1) // dims[1] + len(dims) - 2
    offset = start + (8 * blocks if bits < 32 else 0)
    length = bits * count
    if len(payload) != offset + (length + 7) // 8:
        raise ValueError("Incorrect payload length")
    if bits >= 32:
        return Program(dims, np.frombuffer(payload, "<f4" if bits == 32 else "<f8",
                                           count, offset).copy())
    scales = np.frombuffer(payload, "<f8", blocks, start)
    if not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("Invalid block scales")
    if length % 8 and payload[-1] >> (length % 8):
        raise ValueError("Nonzero final padding")
    stream = np.frombuffer(payload, np.uint8, offset=offset)
    lanes = np.unpackbits(stream, count=length, bitorder="little").reshape(count, bits)
    codes = (lanes << np.arange(bits, dtype=np.uint32)).sum(axis=1, dtype=np.uint32)
    limit = (1 << (bits - 1)) - 1
    if (codes > 2 * limit).any():
        raise ValueError("Reserved quantization code")
    normalized = (codes.astype(np.float64) - limit) / limit
    values = normalized * np.pi
    for section, scale in zip(_gains(dims), scales, strict=True):
        gain = normalized[section]
        if np.abs(gain).max() != int(scale > 0):
            raise ValueError("Gain indices disagree with the block maximum")
        values[section] = gain * scale
    return Program(dims, values)
