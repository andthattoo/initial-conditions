"""Lossless binary storage for the literal integer tapes and rational row scales.

Each row records its maximum bit length and maximum significant width (after
removing powers of two). Each nonzero magnitude has a known leading one.
Store only its remaining significant bits plus a sign. Lower bits omitted by
the row width are provably zero. Exponent offsets and all scale numerators
and denominators use unsigned base-128 integers in a separate XZ stream.
The SHA-256 trailer detects corruption. It does not authenticate the sender.
"""
from fractions import Fraction
from hashlib import sha256
import lzma
from struct import Struct

from mnist_lattice import ExactProgram


# Magic/version, number of maps, input width, site count, outputs, XZ byte length.
_HEADER = Struct("<4s5I")
_MAGIC = b"LR01"
_DIGEST = 32


def _put(stream, x):
    while x >= 128:
        stream.append(128 | (x & 127))
        x >>= 7
    stream.append(x)


def _get(stream):
    value = shift = 0
    for b in stream:
        value |= (b & 127) << shift
        if b < 128:
            return value
        shift += 7
    raise ValueError("Truncated metadata")


def pack(p: ExactProgram) -> bytes:
    """Encode the program itself, including intermediate scales used by maps()."""
    side, data = bytearray(), bytearray()
    for tape, factors in zip(p.tapes, p.scales, strict=True):
        for row, scale in zip(tape, factors, strict=True):
            _put(side, scale.numerator)
            _put(side, scale.denominator)
            peak = max(abs(v).bit_length() for v in row)
            width = max(((u // (u & -u)).bit_length() for u in map(abs, row) if u), default=0)
            _put(side, peak)
            _put(side, width)
            word = size = 0
            for v in row:
                length = abs(v).bit_length()
                _put(side, peak - length)
                if length:
                    bits = min(width, length)
                    magnitude = abs(v) >> (length - bits)
                    code = ((magnitude ^ (1 << (bits - 1))) << 1) | int(v < 0)
                    word = (word << bits) | code
                    size += bits
            data.extend(word.to_bytes((size + 7) // 8, "little"))
    meta = lzma.compress(side, format=lzma.FORMAT_XZ, preset=6)
    header = _HEADER.pack(_MAGIC, len(p.tapes), p.dims[0], p.width, p.dims[-1], len(meta))
    raw = header + meta + data
    return raw + sha256(raw).digest()


def unpack(payload: bytes) -> ExactProgram:
    """Recover the literal tapes in clock order without any floating-point step."""
    if len(payload) < _HEADER.size + _DIGEST:
        raise ValueError("Truncated packed ring")
    raw, digest = payload[:-_DIGEST], payload[-_DIGEST:]
    if sha256(raw).digest() != digest:
        raise ValueError("Packed ring checksum mismatch")
    magic, stages, inputs, sites, outputs, size = _HEADER.unpack_from(raw)
    end = _HEADER.size + size
    if (magic != _MAGIC or stages < 2 or not inputs or not 0 < outputs <= sites
            or end > len(raw)):
        raise ValueError("Invalid packed ring header")
    try:
        decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=64 << 20)
        meta = decoder.decompress(raw[_HEADER.size:end], max_length=64 << 20)
    except lzma.LZMAError as exc:
        raise ValueError("Invalid compressed metadata") from exc
    if not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid metadata length")
    total = inputs * sites + (stages - 2) * sites * sites + outputs * sites
    if total > len(meta):
        raise ValueError("Dimensions exceed recorded exponent count")
    stream = iter(meta)
    cursor = end
    tapes, scales = [], []
    for stage in range(stages):
        cols = inputs if stage == 0 else sites
        rows = outputs if stage == stages - 1 else sites
        tape, factors = [], []
        for _ in range(rows):
            num, den = _get(stream), _get(stream)
            if not num or not den:
                raise ValueError("Nonpositive row scale")
            factors.append(Fraction(num, den))
            peak, width = _get(stream), _get(stream)
            lengths = [peak - _get(stream) for _ in range(cols)]
            if min(lengths) < 0 or max(lengths) != peak or width > peak or bool(width) != bool(peak):
                raise ValueError("Invalid row exponents")
            bits_left = sum(min(width, length) for length in lengths)
            stop = cursor + (bits_left + 7) // 8
            if stop > len(raw):
                raise ValueError("Truncated significands")
            word = int.from_bytes(raw[cursor:stop], "little")
            if word.bit_length() > bits_left:
                raise ValueError("Nonzero row padding")
            cursor = stop
            row = []
            for length in lengths:
                if not length:
                    row.append(0)
                    continue
                bits = min(width, length)
                bits_left -= bits
                code = (word >> bits_left) & ((1 << bits) - 1)
                magnitude = ((1 << (bits - 1)) | (code >> 1)) << (length - bits)
                row.append(-magnitude if code & 1 else magnitude)
            tape.append(tuple(row))
        tapes.append(tuple(tape))
        scales.append(tuple(factors))
    if cursor != len(raw) or next(stream, None) is not None:
        raise ValueError("Trailing packed ring data")
    return ExactProgram(tuple(tapes), tuple(scales))
