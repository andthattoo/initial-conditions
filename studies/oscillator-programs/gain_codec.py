"""Compact three-gain archives. Decoding requires only NumPy and the standard library."""
import heapq
import struct
import zlib

import numpy as np

SHAPE = (3, 10, 96)
HEADER = struct.Struct("<4sBBH")
MAGIC = b"GC26"
FLOAT, LINEAR, PREDICT, BOOK, SEPARATE, RANK = range(6)


def bits_write(codes, bits):
    x = np.asarray(codes, np.uint32).ravel()
    if not 1 <= bits <= 24 or (x >= 2**bits).any():
        raise ValueError("Invalid bit width or index")
    return np.packbits((x[:, None] >> np.arange(bits, dtype=np.uint32)) & 1,
                       bitorder="little").tobytes()


def bits_read(data, count, bits):
    if not 1 <= bits <= 24 or len(data) != (count*bits+7)//8:
        raise ValueError("Invalid bitstream length")
    bits_array = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")
    if bits_array[count*bits:].any():
        raise ValueError("Nonzero padding")
    matrix = bits_array[:count*bits].reshape(count, bits).astype(np.uint32)
    return matrix @ (1 << np.arange(bits, dtype=np.uint32))


def finish(body):
    return body + struct.pack("<I", zlib.crc32(body))


def encode_book(x, bits):
    """Ward merging on sorted gains. Charge for the entire learned lookup table."""
    k = 1 << bits
    if not 2 <= bits <= 10 or k > x.size:
        raise ValueError("Codebook size")
    # Cluster keys are starting positions in the sorted list, and ends are exclusive.
    n = len(x)
    sums = np.r_[0., np.cumsum(np.sort(x), dtype=float)]
    right = list(range(1, n+1))
    left = list(range(-1, n))
    heap = []

    def queue(i):
        if i < 0 or right[i] == n:
            return
        j = right[i]
        end = right[j]
        dx = (sums[j]-sums[i])/(j-i) - (sums[end]-sums[j])/(end-j)
        heapq.heappush(heap, (dx*dx*(j-i)*(end-j)/(end-i), i, j, end))

    for start in range(n-1):
        queue(start)
    for _ in range(n-k):
        while True:
            _, i, j, end = heapq.heappop(heap)
            if right[i] == j and right[j] == end:
                break
        right[i], right[j], left[end] = end, -1, i
        queue(left[i])
        queue(i)
    levels = np.array([(sums[j]-sums[i])/(j-i) for i, j in enumerate(right) if j > i], "<f2")
    rounded = np.sort(levels.astype(float))
    idx = np.searchsorted((rounded[:-1]+rounded[1:])/2, x)
    return rounded.astype("<f2").tobytes()+bits_write(idx, bits)


def layout(mask):
    return [(None, row, mask[row]) for row in range(10) if mask[row].any()] + [
        (t, row, ~mask[row]) for t in range(3) for row in range(10) if not mask[row].all()]


def encode(g, mode=LINEAR, bits=12, mask=None, rank=0):
    g = np.asarray(g, dtype="<f4")
    if g.shape != SHAPE or not np.isfinite(g).all():
        raise ValueError("Expected three finite gain matrices")
    if mask is None:
        mask = np.zeros((10, 96), bool)
    if mask.shape != (10, 96) or mask.dtype != bool:
        raise ValueError("Expected boolean mask of shape (10,96)")
    if mask.any() and (mode not in (FLOAT, LINEAR) or not np.all(g[:, mask] == g[0, mask])):
        raise ValueError("Invalid or incompatible sharing mask")
    if mode == RANK:
        if rank not in (1, 2) or bits != 32:
            raise ValueError("Expected a rank-one or rank-two task approximation")
        u, s, v = np.linalg.svd(g.reshape(3, -1).astype(float), full_matrices=False)
        factors = np.r_[(u[:, :rank]*s[:rank]).ravel(), v[:rank].ravel()]
        return finish(HEADER.pack(MAGIC, mode, bits, rank)+factors.astype("<f4").tobytes())
    header = HEADER.pack(MAGIC, mode, bits, int(mask.sum()))
    if mode in (BOOK, SEPARATE):
        values = g.reshape(1 if mode == BOOK else 3, -1)
        return finish(header+b"".join(encode_book(a, bits) for a in values))
    if mask.any():
        header += np.packbits(mask).tobytes()
    if mode == PREDICT:
        # Encode the initialization seed and fitted projections. No program is needed to decode.
        seed = 24014
        z = np.random.default_rng(seed).standard_normal((10, 96)).astype(np.float32)
        alpha = (g*z).sum(2)/(z*z).sum(1)
        header += struct.pack("<I", seed)+alpha.astype("<f4").tobytes()
        g = g-alpha[:, :, None]*z
    groups = [g[0 if t is None else t, row, cols] for t, row, cols in layout(mask)]
    if mode == FLOAT and bits in (16, 32):
        return finish(header+np.concatenate(groups).astype("<f2" if bits == 16 else "<f4").tobytes())
    if mode not in (LINEAR, PREDICT) or not 2 <= bits <= 22:
        raise ValueError("Unknown gain format")
    limit = (1 << (bits-1))-1
    scales = np.array([np.max(abs(x))/limit if x.any() else 1 for x in groups], dtype="<f4")
    codes = np.concatenate([np.clip(np.rint(x/sc), -limit, limit)+limit
                            for x, sc in zip(groups, scales)])
    return finish(header+scales.tobytes()+bits_write(codes, bits))


def decode(blob):
    if len(blob) < HEADER.size+4 or zlib.crc32(blob[:-4]) != struct.unpack("<I", blob[-4:])[0]:
        raise ValueError("Damaged gain archive")
    magic, mode, bits, n = HEADER.unpack_from(blob)
    if magic != MAGIC or n > 960:
        raise ValueError("Invalid gain header")
    body = blob[HEADER.size:-4]
    if mode == RANK:
        if n not in (1, 2) or bits != 32 or len(body) != 4*963*n:
            raise ValueError("Bad rank factors")
        vals = np.frombuffer(body, "<f4")
        g = (vals[:3*n].reshape(3, n) @ vals[3*n:].reshape(n, 960)).reshape(SHAPE)
    elif mode in (BOOK, SEPARATE):
        if n or not 2 <= bits <= (10 if mode == BOOK else 9):
            raise ValueError("Bad codebook header")
        size = 1 << bits
        count = 2880 if mode == BOOK else 960
        stride = 2*size + count*bits//8
        if len(body) != stride*(2880//count):
            raise ValueError("Bad codebook length")
        parts = []
        for start in range(0, len(body), stride):
            levels = np.frombuffer(body, "<f2", count=size, offset=start)
            idx = bits_read(body[start+2*size:start+stride], count, bits)
            parts.append(levels[idx])
        g = np.concatenate(parts).reshape(SHAPE)
    else:
        mask = np.zeros((10, 96), bool)
        if n:
            mask = np.unpackbits(np.frombuffer(body[:120], np.uint8)).reshape(10, 96).astype(bool)
            if mask.sum() != n or mode not in (FLOAT, LINEAR):
                raise ValueError("Invalid sharing mask")
            body = body[120:]
        spec = layout(mask)
        count = 2880-2*n
        if mode == PREDICT:
            if len(body) < 124:
                raise ValueError("Truncated predictor")
            z = np.random.default_rng(struct.unpack_from("<I", body)[0]).standard_normal((10, 96))
            alpha = np.frombuffer(body, "<f4", count=30, offset=4).reshape(3, 10, 1)
            body = body[124:]
        if mode == FLOAT and bits in (16, 32):
            values = np.frombuffer(body, "<f2" if bits == 16 else "<f4")
            if values.size != count:
                raise ValueError("Bad float archive")
            scales = np.ones(len(spec), np.float32)
        elif mode in (LINEAR, PREDICT) and 2 <= bits <= 22:
            scales = np.frombuffer(body, "<f4", count=len(spec))
            if not np.all(scales > 0):
                raise ValueError("Bad scales")
            values = bits_read(body[4*len(spec):], count, bits).astype(np.float32)-((1 << (bits-1))-1)
        else:
            raise ValueError("Unknown gain format")
        g = np.empty(SHAPE, np.float32)
        offset = 0
        for (t, row, cols), sc in zip(spec, scales):
            end = offset+int(cols.sum())
            g[slice(None) if t is None else t, row, cols] = values[offset:end]*sc
            offset = end
        if mode == PREDICT:
            g += alpha*z.astype(np.float32)
    if not np.isfinite(g).all():
        raise ValueError("Nonfinite gains")
    return g.astype("<f4").tobytes()
