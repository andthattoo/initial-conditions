"""Offline change from ten gain rows to five half-integer oscillator pairs."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

OUT = Path("results/phase_27")
TASKS = ("mnist", "fashion", "kmnist")
SOURCE = Path("results/shared_25/programs.bin")
EXPECTED = "dfd25ecb9ce712dad49e0145e0efaaa41f0a4da3590365e8da15d8245cf34db7"


def transform():
    theta = (2*np.arange(5)+1)*np.pi/10
    angle = theta[:, None]*np.arange(10)
    return np.stack((np.cos(angle), -np.sin(angle)), 1)


def compile_state(g):
    g = np.asarray(g, dtype=np.float64)
    if g.shape != (10, 96) or not np.isfinite(g).all():
        raise ValueError("Expected a finite 10 by 96 matrix")
    return ((transform() @ g)/5.).astype("<f4")


def compile_all(folder=OUT):
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Wrong source bundle")
    folder.mkdir(parents=True, exist_ok=True)
    for task, g in zip(TASKS, np.frombuffer(raw, "<f4").reshape(3, 10, 96)):
        dest = folder/(task+".state")
        dest.write_bytes(compile_state(g).tobytes())
        print(dest, dest.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    compile_all(parser.parse_args().out)
