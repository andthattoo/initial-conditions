"""Two distinct orders of compression and phase compilation for Experiment 27."""
from hashlib import sha256
import struct
import zlib

import numpy as np

from compile_phase import compile_state, OUT, TASKS
import gain_codec

SOURCE = OUT.parent/"gains_26"/"archives"/"joint8.bin"
EXPECTED = "e5551316a5da12c2b180b510ff084b1ab604afb3421c703e90eddb4edaca1500"


def pack_states(states):
    values = np.asarray(states, dtype="<f4")
    if values.shape != (3, 5, 2, 96) or not np.isfinite(values).all():
        raise ValueError("Expected three complete oscillator states")
    # Cluster coordinates of the oscillator states, with no labels or image access.
    head = struct.pack("<4sBBH", b"PH27", 5, 3, 256)
    body = head + gain_codec.encode_book(values.ravel(), 8)
    return body+struct.pack("<I", zlib.crc32(body))


def build():
    states = np.stack([np.fromfile(OUT/(t+".state"), "<f4").reshape(5, 2, 96) for t in TASKS])
    (OUT/"states8.phs").write_bytes(pack_states(states))
    archive = SOURCE.read_bytes()
    if sha256(archive).hexdigest() != EXPECTED:
        raise ValueError("Wrong compressed source")
    expanded = gain_codec.decode(archive)
    folder = OUT/"from_joint8"
    folder.mkdir(exist_ok=True)
    for task, matrix in zip(TASKS, np.frombuffer(expanded, "<f4").reshape(3, 10, 96)):
        (folder/(task+".state")).write_bytes(compile_state(matrix).tobytes())


if __name__ == "__main__":
    build()
