"""On-demand prototype lookup for a bit-packed Experiment 02 lattice.

Only the token value table is changed. Each head block is independently
encoded. All table metadata, centroids and scales live inside one uint8 array.
"""
import struct
import zlib
from functools import lru_cache

import numpy as np

HEADER = struct.Struct("<4sHH4B")
MAGIC = b"LBV1"
LOSSLESS = b"LBZ1"


def pack_rows(indices, bits):
    x = np.asarray(indices)
    if not 1 <= bits <= 8 or x.ndim != 2 or x.shape[1]*bits % 8:
        raise ValueError("Expected byte-aligned rows and 1 to 8 bits per entry")
    if np.any(x < 0) or np.any(x >= 2**bits):
        raise ValueError("Index outside codebook")
    planes = (x.astype(np.uint8)[..., None] >> np.arange(bits, dtype=np.uint8)) & 1
    return np.packbits(planes.reshape(len(x), -1), axis=-1, bitorder="little")


@lru_cache(maxsize=32)
def _offsets(width, bits):
    i = np.arange(width)*bits
    return i//8, (i%8).astype(np.uint16)


def unpack_rows(packed, bits, width):
    """Expand only requested rows. A code can straddle two bytes."""
    if bits == 8:
        return packed
    byte, shift = _offsets(width, bits)
    u = packed.astype(np.uint16)
    u = np.concatenate((u, np.zeros_like(u[..., :1])), axis=-1)
    return (((u[..., byte] | (u[..., byte+1] << 8)) >> shift) & ((1<<bits)-1)).astype(np.uint8)


def _assign(x, scales, centers):
    boundaries = (centers[:-1]+centers[1:]) / 2
    return np.searchsorted(boundaries, x/scales[:,None]).astype(np.uint8)


def quantize(x, bits):
    """Scalar Lloyd iterations shared across a head, with one gain per token."""
    x = np.asarray(x, dtype=np.float64)
    k = 1 << bits
    scales = np.maximum(np.sqrt(np.mean(x*x, axis=1)), 1e-6)
    # Start near the normal distribution's high-rate point density.
    from statistics import NormalDist
    normal = NormalDist()
    centers = np.array([normal.inv_cdf((i+.5)/k) for i in range(k)])*1.6
    for _ in range(24):
        ix = _assign(x, scales, centers)
        num = np.bincount(ix.ravel(), weights=(x*scales[:,None]).ravel(), minlength=k)
        den = np.bincount(ix.ravel(), weights=np.broadcast_to(scales[:,None]**2, x.shape).ravel(),
                          minlength=k)
        np.divide(num, den, out=centers, where=den>0)
        centers.sort()
        levels = centers[_assign(x, scales, centers)]
        # Least-squares projection onto this row's current quantized direction.
        scales = np.maximum((x*levels).sum(1)/np.maximum((levels**2).sum(1), 1e-20), 1e-6)
    centers = centers.astype("<f2")
    scales = scales.astype("<f2")
    if not (np.isfinite(centers).all() and np.isfinite(scales).all()):
        raise ValueError("Table exceeds FP16 storage range")
    ix = _assign(x, scales.astype(float), centers.astype(float))
    # Even-sized codebooks need not include zero. Represent a zero vector exactly.
    scales[~np.any(x, axis=1)] = 0
    return centers, scales, pack_rows(ix, bits)


def encode_head(x, bits):
    if bits in (16,32):
        return x.astype("<f2" if bits == 16 else "<f4").tobytes()
    if bits == 0:
        return b""
    if bits not in range(1,9):
        raise ValueError("Unsupported bit depth")
    return b"".join(a.tobytes() for a in quantize(x, bits))


class PackedTable:
    """Immutable row-addressable [token, head, channel] array without a dense cache."""
    def __init__(self, payload):
        if payload.ndim != 1 or payload.dtype != np.uint8 or payload.size < HEADER.size:
            raise ValueError("Expected packed value table")
        magic, n, width, *bits = HEADER.unpack_from(payload)
        if magic != MAGIC or n < 1 or width < 1 or width%8:
            raise ValueError("Invalid prototype table")
        self.packed = payload
        self.packed.flags.writeable = False
        self.shape = (n,4,width)
        self.bits = tuple(bits)
        self.heads = []
        offset = HEADER.size

        def take(dtype, size):
            nonlocal offset
            a = np.frombuffer(payload, dtype=dtype, count=size, offset=offset)
            offset += a.nbytes
            return a

        for b in bits:
            if b in (16,32):
                self.heads.append(take("<f2" if b==16 else "<f4", n*width).reshape(n,width))
            elif 1 <= b <= 8:
                self.heads.append((take("<f2", 1<<b), take("<f2", n),
                                   take("u1", n*width*b//8).reshape(n,-1)))
            elif b == 0:
                self.heads.append(None)
            else:
                raise ValueError("Unknown format")
        if offset != payload.nbytes:
            raise ValueError("Trailing packed data")

    @property
    def nbytes(self):
        return self.packed.nbytes

    def __getitem__(self, rows):
        n, h, width = self.shape
        idx = np.arange(n)[rows]
        result = np.empty((*np.shape(idx), h, width), dtype=np.float32)
        for j, (bits, block) in enumerate(zip(self.bits, self.heads)):
            if bits == 0:
                result[..., j, :] = 0
            elif bits in (16, 32):
                result[..., j, :] = block[idx]
            else:
                centers, scales, packed = block
                ii = unpack_rows(packed[idx], bits, width)
                result[..., j, :] = centers[ii].astype(np.float32) * scales[idx][...,None].astype(np.float32)
        return result


def pack(table, bits, cache=None):
    """Optional build-time cache must belong to this particular source table."""
    n, h, width = table.shape
    if len(bits)!=4 or h!=4 or width%8:
        raise ValueError("Expected four heads of byte-aligned width")
    blocks = [HEADER.pack(MAGIC, n, width, *bits)]
    cache = {} if cache is None else cache
    for i, b in enumerate(bits):
        if (i,b) not in cache:
            cache[i,b] = encode_head(table[:,i], b)
        blocks.append(cache[i,b])
    return PackedTable(np.frombuffer(b"".join(blocks), dtype=np.uint8))


def exact_pack(table, chunk=32):
    """Transpose byte planes and DEFLATE short blocks without changing any bit."""
    n,h,width = table.shape
    if h!=4 or table.dtype!=np.float32 or not 1<=chunk<=255:
        raise ValueError("Expected a float32 four-head table")
    payload = [HEADER.pack(LOSSLESS,n,width,chunk,0,0,0)]
    for i in range(0,n,chunk):
        x = np.ascontiguousarray(table[i:i+chunk].transpose(1,0,2),dtype="<f4")
        block = zlib.compress(x.view(np.uint8).reshape(-1,4).T.tobytes(), level=9)
        payload.extend((struct.pack("<I",len(block)),block))
    return ExactTable(np.frombuffer(b"".join(payload), dtype=np.uint8))


def rescale(original, packed, mode):
    """Keep the original row norm or its component along the original direction.

    Only the existing FP16 per-row scale changes. No targets or logits are used.
    """
    if mode not in ("norm","projection"):
        raise ValueError(mode)
    if not all(1<=b<=8 for b in packed.bits):
        raise ValueError("Requires quantized heads")
    dense = packed[:].astype(float)
    blocks = [packed.packed[:HEADER.size].tobytes()]
    for i, (centers,scales,codes) in enumerate(packed.heads):
        ref = original[:,i].astype(float)
        candidate = dense[:,i]
        power = np.sum(ref**2,axis=1)
        if mode=="norm":
            gain = np.sqrt(power / np.maximum(np.sum(candidate**2,axis=1),1e-20))
        else:
            gain = power / np.maximum(np.sum(ref*candidate,axis=1),1e-20)
        new = (gain*scales).astype("<f2")
        if not np.isfinite(new).all():
            raise ValueError("Nonfinite adjusted scales")
        blocks.extend((centers.tobytes(), new.tobytes(), codes.tobytes()))
    return PackedTable(np.frombuffer(b"".join(blocks), dtype=np.uint8))


class ExactTable:
    """Lossless baseline. Decode only the blocks covering the requested rows."""
    def __init__(self, payload):
        magic,n,width,chunk,*rest = HEADER.unpack_from(payload)
        if magic != LOSSLESS or not chunk or not width or not n or any(rest):
            raise ValueError("Invalid lossless table header")
        self.packed = payload
        self.packed.flags.writeable = False
        self.shape = (n,4,width)
        self.chunk = chunk
        self.blocks = []
        at = HEADER.size
        for i in range(0, n, chunk):
            size, = struct.unpack_from("<I",payload,at)
            at += 4
            self.blocks.append(payload[at:at+size])
            at += size
        if at != payload.nbytes:
            raise ValueError("Incorrect block sizes")

    @property
    def nbytes(self):
        return self.packed.nbytes

    def __getitem__(self, rows):
        n,h,width = self.shape
        ix = np.asarray(np.arange(n)[rows])
        indices = ix.reshape(-1)
        tiles = indices//self.chunk
        out = np.empty((len(indices),h,width),dtype=np.float32)
        for j in np.unique(tiles):
            size = min(self.chunk,n-j*self.chunk)
            expected = 4*size*h*width
            z = zlib.decompressobj()
            raw = z.decompress(self.blocks[j], expected+1)
            if len(raw)!=expected or not z.eof or z.unused_data:
                raise ValueError("Incorrect decompressed length")
            f = np.frombuffer(raw,dtype=np.uint8).reshape(4,-1).T.copy().view("<f4")
            keep = tiles == j
            out[keep] = f.reshape(h,size,width).transpose(1,0,2)[indices[keep]%self.chunk]
        return out.reshape(*ix.shape,h,width)


def save_packed(memory, table, filename):
    if table.shape != memory.table.shape:
        raise ValueError("Incompatible readout")
    from dataclasses import replace
    replace(memory,table=table).save(filename)


def unpack_table(payload):
    if payload[:4].tobytes()==b"LBX1":
        from exact_values import ExactSpectrum
        return ExactSpectrum(payload)
    if payload[:4].tobytes()==b"LBH1":
        from value_laws import ValueLaw
        return ValueLaw(payload)
    return (ExactTable if payload[:4].tobytes()==LOSSLESS else PackedTable)(payload)


def load_packed(filename):
    """Load only the packed artifact. No original table or Qwen is required."""
    from phase_memory import Memory
    m = Memory.load(filename)
    if not isinstance(m.table,(ExactTable,PackedTable)):
        raise ValueError("Expected a packed memory file")
    return m
