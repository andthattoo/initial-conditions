"""Lossless storage of little-endian FP32 gain words. No floating-point operations.

GLA1 uses a 32-bit binary arithmetic coder for each word's exponent, top
fraction bit and sign. The remaining 22 fraction bits are concatenated
verbatim, least significant bit first. For three contiguous programs the
sign model uses the signs at the same coordinate in preceding programs.
GLR1 stores raw words when coding would expand them. Both formats have
an eight-byte header and a four-byte CRC32 trailer covering header and body.
"""
from struct import Struct
from zlib import crc32

import numpy as np


_HEADER = Struct("<4sI")  # codec/version, number of 32-bit words
_MASK = (1 << 32) - 1
_SHIFTS = np.arange(22, dtype=np.uint32)


def _code(symbols, encoded=None):
    """Encode ten-bit symbols, or decode them in place when encoded is supplied."""
    reading = encoded is not None
    if reading and len(encoded) < 4:
        raise ValueError("Truncated arithmetic stream")
    state = int.from_bytes(encoded[:4], "big") if reading else 0
    pos = 4
    low, high = 0, _MASK
    out = bytearray()
    # The binary prefix tree uses contexts 1..511. Seven more contexts
    # cover a sign conditioned on zero, one or two preceding program signs.
    counts = [[1, 1] for _ in range(520)]
    stride = len(symbols) // 3 if len(symbols) % 3 == 0 else len(symbols)
    for i, symbol in enumerate(symbols):
        prefix = 1
        for shift in range(9, -1, -1):
            if shift:
                key = prefix
            else:
                history = 1
                for j in range(i % stride, i, stride):
                    history = 2 * history + (symbols[j] & 1)
                key = 512 + history
            pair = counts[key]
            split = low + (high - low) * pair[0] // (pair[0] + pair[1])
            bit = int(state > split) if reading else (symbol >> shift) & 1
            if bit:
                low = split + 1
            else:
                high = split
            pair[bit] += 2  # symmetric half-count prior
            prefix = 2 * prefix + bit
            # Emit (or consume) a byte once both ends share it.
            while (low ^ high) < (1 << 24):
                if reading:
                    if pos == len(encoded):
                        raise ValueError("Truncated arithmetic stream")
                    state = ((state << 8) & _MASK) | encoded[pos]
                    pos += 1
                else:
                    out.append(low >> 24)
                low = (low << 8) & _MASK
                high = ((high << 8) & _MASK) | 255
        if reading:
            symbols[i] = prefix - 1024
    if reading:
        if pos != len(encoded) or state != low:
            raise ValueError("Invalid arithmetic stream ending")
        return
    out.extend(low.to_bytes(4, "big"))
    return bytes(out)


def pack(raw: bytes) -> bytes:
    """Pack complete FP32 words, including signed zeros and any NaN payloads."""
    if len(raw) % 4:
        raise ValueError("Expected complete little-endian FP32 words")
    words = np.frombuffer(raw, dtype="<u4")
    symbols = (((words >> 22) & 511) * 2 + (words >> 31)).tolist()
    planes = ((words[:, None] >> _SHIFTS) & 1).astype(np.uint8)
    body = _code(symbols) + np.packbits(planes, bitorder="little").tobytes()
    magic = b"GLA1"
    if len(body) >= len(raw):
        magic, body = b"GLR1", bytes(raw)
    content = _HEADER.pack(magic, len(words)) + body
    return content + crc32(content).to_bytes(4, "little")


def unpack(payload: bytes) -> bytes:
    """Check integrity and restore the exact original bytes."""
    if len(payload) < _HEADER.size + 4:
        raise ValueError("Truncated gain archive")
    if crc32(payload[:-4]) != int.from_bytes(payload[-4:], "little"):
        raise ValueError("Gain archive checksum mismatch")
    magic, n = _HEADER.unpack_from(payload)
    body = payload[_HEADER.size:-4]
    if magic == b"GLR1":
        if len(body) != 4 * n:
            raise ValueError("Incorrect raw word count")
        return bytes(body)
    if magic != b"GLA1" or not n:
        raise ValueError("Unknown gain format or invalid count")
    split = len(body) - (22*n + 7) // 8
    if split < 4 or len(body) >= 4*n:
        raise ValueError("Invalid coded length")
    used = (22*n) % 8
    if used and body[-1] >> used:
        raise ValueError("Nonzero final padding")
    symbols = [0] * n
    _code(symbols, body[:split])
    heads = np.asarray(symbols, dtype=np.uint32)
    stream = np.frombuffer(body, dtype=np.uint8, offset=split)
    bits = np.unpackbits(stream, bitorder="little", count=22*n).reshape(n, 22)
    low = (bits << _SHIFTS).sum(axis=1, dtype=np.uint32)
    words = low | ((heads >> 1) << 22) | ((heads & 1) << 31)
    return words.astype("<u4", copy=False).tobytes()
