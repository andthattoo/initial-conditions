"""Audit exported MNIST lattices against exact teacher logits, then measure execution."""
import argparse
from fractions import Fraction
import json
from math import gcd
from pathlib import Path

import numpy as np

from evaluate_fourth import compare_factors
from evaluate_recursive_relu import exact_matrix, read
from exact_ring import _dyadic_layer
from mnist_lattice import ExactProgram, Program, run
from mnist_queries import GRID, Queries
from recursive_relu_teacher import forward
from mnist_teacher import INPUTS, OUTPUTS, OUT, WIDTH, load_data

PIXEL_SCALE = 256
TEST_SEED = 21005


def teacher_integers(weights, inputs):
    """Evaluate integer inputs with the exact real values of all stored FP64 maps.

    Each layer has a single positive power-of-two denominator, which commutes
    with ReLU. The data scale is handled separately, after integer evaluation.
    """
    state = np.asarray(inputs, dtype=object)
    denominator = 1
    for i, w in enumerate(weights):
        matrix, shift = _dyadic_layer(w)
        state = state @ matrix.T
        denominator <<= shift
        if i < len(weights) - 1:
            state = np.maximum(state, 0)
    return state, denominator


def compare_scores(teacher, lattice):
    """Count scalar differences exactly before any floating-point conversion."""
    ref, dr = teacher
    out, do = lattice
    if ref.shape != out.shape or min(dr, do) <= 0:
        raise ArithmeticError("Incompatible score shapes or denominators")
    shared = gcd(dr, do)
    return int(np.count_nonzero(ref * (do // shared) != out * (dr // shared)))


def tick_checks(p, weights, images, reference, audit):
    """Cross-check single-input execution on signed probes and real pixels."""
    rng = np.random.default_rng(TEST_SEED)
    dim = images.shape[1]
    signed = rng.integers(-512, 512, size=(16, dim)).astype(object)
    probes = np.vstack((signed, np.zeros(dim, dtype=object), -np.ones(dim, dtype=object)))
    expected, den = teacher_integers(weights, probes)
    errors = 0
    for x, y in zip(probes, expected, strict=True):
        got = np.asarray(p.run(x), dtype=object)
        errors += int(np.count_nonzero(got * den != y))
    indices = np.linspace(0, len(images)-1, min(4, len(images)), dtype=int)
    raw, den = reference
    image_errors = 0
    for i in indices:
        x = images[i].astype(object) * Fraction(1, PIXEL_SCALE)
        got = np.asarray(p.run(x), dtype=object)
        image_errors += int(np.count_nonzero(got * (den * PIXEL_SCALE) != raw[i]))
    if errors or image_errors:
        raise ArithmeticError("Single-input tick execution disagrees with exact teacher")
    audit.update(off_distribution_cases=len(probes), off_distribution_mismatches=errors,
                 tick_image_indices=indices.tolist(), tick_image_mismatches=image_errors,
                 tick_tests=(len(probes)+len(indices))*raw.shape[1], ring_ticks=p.ticks)


def evaluate(folder, images, labels):
    """Use only the query count from the scan. Verify factors from the saved ring."""
    p = ExactProgram.load(folder / "exact_ring.json")
    program = Program.load(folder / "oscillator.npz")
    queries = read(folder / "scan.json")["queries"]
    with np.load(folder / "teacher.npz", allow_pickle=False) as pack:
        weights = [pack[k] for k in "ABCDE"]
    n, inputs = weights[0].shape
    outputs = len(weights[-1])
    if (images.dtype != np.uint8 or images.ndim != 2 or not len(images)
            or images.shape[1] != inputs or labels.shape != (len(images),)
            or np.any(labels < 0) or np.any(labels >= outputs)):
        raise ValueError("Expected flattened uint8 images and one valid label per image")

    audit = compare_factors(p.maps(), [exact_matrix(w) for w in weights])
    teacher = teacher_integers(weights, images)
    lattice = p.test_batch(images)
    errors = compare_scores(teacher, lattice)
    if errors:
        raise ArithmeticError(f"{errors} exact scalar scores disagree")
    audit.update(examples=len(images), tests=teacher[0].size, mismatches=errors,
                 ring_bytes=(folder / "exact_ring.json").stat().st_size)
    tick_checks(p, weights, images, teacher, audit)

    # A common positive denominator leaves argmax unchanged. Resolve ties
    # directly on integer numerators so rounded display scores cannot decide.
    predictions = dict(labels=labels)
    for name, (raw, den) in (("teacher", teacher), ("lattice", lattice)):
        predictions[name] = np.argmax(raw, axis=1)
        predictions[name + "_logits"] = np.asarray(raw / (den * PIXEL_SCALE), dtype=np.float64)
    truth, recovered = predictions["teacher"], predictions["lattice"]
    report = dict(samples=len(images), inputs=inputs, width=n, outputs=outputs,
                  pixel_scale=PIXEL_SCALE, test_seed=TEST_SEED, queries=queries,
                  certificate=audit, teacher_correct=int(np.sum(truth == labels)),
                  lattice_correct=int(np.sum(recovered == labels)),
                  teacher_accuracy=float(np.mean(truth == labels)),
                  lattice_accuracy=float(np.mean(recovered == labels)),
                  disagreements=int(np.sum(truth != recovered)),
                  agreement=float(np.mean(truth == recovered)),
                  scalars=program.scalars, period=program.period,
                  bytes=(folder / "oscillator.npz").stat().st_size)
    ref = predictions["teacher_logits"]
    norm = np.linalg.norm(ref)
    if not norm:
        raise ArithmeticError("Zero reference norm for relative errors")
    x = images / PIXEL_SCALE
    for name, dtype in (("fp64", np.float64), ("fp32", np.float32)):
        output = run(program, x, dtype=dtype)
        if output.shape != ref.shape or not np.isfinite(output).all():
            raise ArithmeticError("Invalid floating lattice output")
        pred = np.argmax(output, axis=1)
        predictions[name] = pred
        report["relative_" + name] = float(np.linalg.norm(output - ref) / norm)
        report["max_abs_" + name] = float(np.max(abs(output - ref)))
        report[name + "_accuracy"] = float(np.mean(pred == labels))
        report[name + "_agreement"] = float(np.mean(pred == truth))
        report[name + "_disagreements"] = int(np.sum(pred != truth))
    return report, predictions


def probe_summary(folder):
    """Measure the precision and input domain used by the recorded policy."""
    q = Queries.load(folder / "observations.json.gz")
    seen = set()
    in_cube, peak = 0, 0
    for (key, pixel, step), _ in q.rows:
        seen.add((tuple(key), pixel, step))
        lo, hi = min(min(key), step), max(max(key), step)
        in_cube += int(lo >= 0 and hi <= GRID)
        peak = max(peak, -lo, hi)
    return dict(records=len(q.rows), unique=len(seen), in_unit_cube=in_cube,
                max_abs_coordinate=peak/GRID, grid=GRID, response_denominator=str(q.scale))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=OUT)
    folder = parser.parse_args().folder
    _, _, test, labels = load_data()
    if test.shape != (10000, INPUTS):
        raise ValueError("Expected the complete MNIST test split")
    report, predictions = evaluate(folder, test, labels)
    if report["width"] != WIDTH or report["outputs"] != OUTPUTS:
        raise ValueError("Unexpected MNIST network dimensions")
    report["protocol"] = probe_summary(folder)
    if report["protocol"]["records"] != report["queries"]:
        raise ArithmeticError("Inconsistent query count")
    with np.load(folder / "teacher.npz", allow_pickle=False) as pack:
        weights = [pack[k] for k in "ABCDE"]
    dense = np.concatenate([forward(weights, x / PIXEL_SCALE) for x in np.array_split(test, 10)])
    ref = predictions["teacher_logits"]
    report["dense_fp64_disagreements"] = int(np.sum(dense.argmax(1) != predictions["teacher"]))
    report["dense_fp64_max_abs"] = float(np.max(abs(dense - ref)))
    sorted_scores = np.sort(ref, axis=1)
    report["min_test_margin"] = float(np.min(sorted_scores[:, -1] - sorted_scores[:, -2]))
    metrics = json.dumps(report, indent=2, allow_nan=False)
    np.savez_compressed(folder / "test_predictions.npz", **predictions)
    (folder / "metrics.json").write_text(metrics + "\n", encoding="utf-8")
    print(f"{report['certificate']['tests']} exact scalar checks, "
          f"{report['teacher_correct']}/{report['samples']} correct, "
          f"{report['disagreements']} disagreements, FP64 {report['relative_fp64']:.5g}, "
          f"FP32 {report['relative_fp32']:.5g}", flush=True)


if __name__ == "__main__":
    main()
