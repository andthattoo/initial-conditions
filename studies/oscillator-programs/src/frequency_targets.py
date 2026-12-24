"""Inputs and coefficient targets for Experiment 23. No private DNN is loaded."""
from pathlib import Path

import numpy as np

from mnist_lattice import ExactProgram, _accumulate
from mnist_teacher import OUT as SOURCE, load_data
from packed_mnist import cosine, frequencies, unpack_ring

OUT = Path("results/mnist_23")
REFERENCE = Path("results/mnist_22/budget_100.bin")
ORDER = frequencies()[:192]
N = 50000


def frequency_blocks(weights):
    """Split the first map into six 32-mode bands, and pad the readout."""
    a, b, c, d, e = weights
    return np.stack([*np.hsplit(a, 6), b, c, d, np.pad(e, ((0, 22), (0, 0)))])


def baseline():
    """Recover the actual quantized maps from the Experiment 22 clocks."""
    ring = unpack_ring(REFERENCE.read_bytes())
    if not ring.use_dct or not np.array_equal(ring.columns, np.sort(ORDER)):
        raise ValueError("Expected the 192-frequency artifact")
    maps = [_accumulate(np.eye(len(block)*32), block) for block in ring.clocks]
    maps[0] = maps[0][:, np.searchsorted(ring.columns, ORDER)]
    return frequency_blocks(maps)


def targets(x, weights):
    """Stage outputs from the original full-input rational ring in FP32 or FP64."""
    result = []
    for k, w in enumerate(weights):
        x = x @ w.T
        if k != len(weights)-1:
            np.maximum(x, 0, out=x)
        result.append(x)
    return np.concatenate(result, axis=1)


def conditioned(features, original, maps, ridge=.01):
    """Refit only the first map with a spectral penalty for poorly sampled directions."""
    z = features.astype(float)
    gram = z.T @ z
    penalty = np.eye(192) * (ridge*np.trace(gram)/192)
    first = np.linalg.solve(gram + penalty, z.T @ (original @ maps[0].T)).T
    return frequency_blocks([first, *maps[1:]])


def data():
    x = load_data()[0]
    maps = tuple(w.astype(float) for w in ExactProgram.load(SOURCE / "exact_ring.json").maps())
    train = x[:N].astype(np.float32)/256.
    freq = cosine(train)[:, ORDER].copy()
    outputs = targets(train, tuple(w.astype(np.float32) for w in maps))
    w = conditioned(freq, train, maps)
    return train, freq, outputs, w, maps, x[N:]
