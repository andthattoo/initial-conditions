"""What errors would random examples miss if the last adaptive round were omitted?"""
from dataclasses import replace
import json

import numpy as np

from adaptive_teacher import OUT, SEEDS
from evaluate_adaptive import SAMPLES, TEST_SEED
from recursive_relu_lattice import ExactProgram


def early_program(program, scan):
    """Retain the first three rounds' entries using the identical row scales.

    The circular tape at site i reads input column j at step (i-j) mod n.
    This reproduces the same zero-fill convention at an earlier stopping point.
    """
    cutoff = scan["rounds"][2]
    selected = scan["selected_patches"][:cutoff["patches"]]
    known = np.asarray([p["m3"] for p in selected]).T @ np.asarray([p["m2"] for p in selected])
    if np.count_nonzero(known) != cutoff["covered"]:
        raise ArithmeticError("Inconsistent early coverage")
    tapes = list(program.tapes)
    tapes[2] = tuple(tuple(a if known[i, (i-t) % program.width] else 0
                            for t, a in enumerate(row)) for i, row in enumerate(tapes[2]))
    return replace(program, tapes=tuple(tapes))


def compare(early, final, points):
    mismatches = 0
    peak = 0.
    err, norm = 0., 0.
    for x in points:
        y = final.run(x)
        pred = early.run(x)
        mismatches += int(y != pred)
        difference = np.asarray([float(a-b) for a, b in zip(pred, y)])
        target = np.asarray(y, dtype=float)
        peak = max(peak, float(np.max(abs(difference))))
        err += float(difference @ difference)
        norm += float(target @ target)
    return dict(inputs=len(points), differing_vectors=mismatches, max_abs=peak,
                relative=(err / norm)**.5 if norm else None)


def evaluate(folder):
    scan = json.loads((folder / "scan.json").read_text())
    final = ExactProgram.load(folder / "exact_ring.json")
    early = early_program(final, scan)
    cutoff = scan["rounds"][2]
    random = np.random.default_rng(TEST_SEED).standard_normal((SAMPLES, final.width))
    challenge = [p["x"] for p in scan["selected_patches"][cutoff["patches"]:]]
    return dict(before=cutoff, after=scan["rounds"][-1], fresh=compare(early, final, random),
                targeted=compare(early, final, challenge))


if __name__ == "__main__":
    for seed in SEEDS:
        folder = OUT / str(seed)
        results = evaluate(folder)
        print(seed, results, flush=True)
        (folder / "ablation.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
