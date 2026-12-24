"""Audit already-exported programs. Only this stage compares private weights."""
from fractions import Fraction
import json

import numpy as np

from exact_relu_ring import ExactProgram
from linear_lattice import Program
from observe_relu import OUT, WIDTH, MODES, predict, relative, rational_oracle
from relu_identify import run, transcript_points


SAMPLES, TEST_SEED = 4096, 16003


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def exact_matrix(m):
    return np.array([[Fraction(float(v)) for v in row] for row in m], dtype=object)


def match_units(a, b, first, second):
    """Match the full incoming row and outgoing column of every recovered unit."""
    n = len(a)
    matches = []
    for j in range(n):
        choices = []
        for i in range(n):
            scale = max(abs(b[:, i]))
            if (scale > 0 and np.array_equal(second[:, j] * scale, b[:, i])
                    and np.array_equal(first[j], scale * a[i])):
                choices.append(i)
        if len(choices) != 1:
            raise ArithmeticError("Ambiguous or unmatched hidden unit")
        matches.append(choices[0])
    if len(set(matches)) != n:
        raise ArithmeticError("Non-bijective correspondence")
    return matches


def certificate(directory, weights, info):
    program = ExactProgram.load(directory / "exact_ring.json")
    first, second = program.maps()
    a, b = [exact_matrix(w) for w in weights]
    order = match_units(a, b, first, second)
    odd = np.array_equal(second @ first, b @ a)
    if not odd:
        raise ArithmeticError("Unmatched linear product")

    # Check that every response used for exact extraction was an exact
    # mathematical value, including the ordinary FP64 fixed-point trial.
    query = rational_oracle(*weights)
    observations = read(directory / "observations.json")["rows"]
    bad_observations = sum(tuple(Fraction(s) for s in y) != query(np.array(x))
                           for x, y in observations)
    if bad_observations:
        raise ArithmeticError("An exact observation was rounded")

    endpoints = np.array(transcript_points(info), dtype=object)
    knots, boundary = [[], []], []
    for i, leaf in enumerate(info["intervals"]):
        side = leaf["side"]
        p, q = endpoints[side:side + 2]
        alpha, beta = first[i] @ p, first[i] @ q
        t = alpha / (alpha - beta)
        if not Fraction(leaf["lo"]) < t < Fraction(leaf["hi"]):
            raise ArithmeticError("Uncertified breakpoint")
        x = p + t * (q - p)
        if a[order[i]] @ x != 0:
            raise ArithmeticError("Wrong boundary in teacher")
        knots[side].append(dict(unit=i + 1, t=float(t), lo=leaf["lo"], hi=leaf["hi"]))
        boundary.append(x)

    rng = np.random.default_rng(TEST_SEED + 1)
    random = rng.integers(-(2**16), 2**16, (64, WIDTH)).astype(object)
    # Include the 32 exact boundary hits and the common origin.
    inputs = [*random, *boundary, np.zeros(WIDTH, dtype=object)]
    errors = 0
    for x in inputs:
        actual = np.asarray(program.run(x), dtype=object)
        expected = b @ np.maximum(a @ x, Fraction(0))
        errors += int(np.count_nonzero(actual != expected))
    if errors:
        raise ArithmeticError(f"{errors} exact scalar outputs disagreed")
    return dict(matched_units=len(order), recovered_to_teacher=order, tests=len(inputs) * WIDTH,
                mismatches=errors, examples=len(inputs), random_inputs=len(random),
                exact_boundaries=len(boundary), bad_observations=bad_observations,
                ring_bytes=(directory / "exact_ring.json").stat().st_size,
                odd_product=bool(odd), ring_ticks=program.ticks), knots


def segments(weights, info, knots):
    """Display samples generated only after recovery, never used for identification."""
    t = np.linspace(0, 1, 401)[:, None]
    result = []
    for side, name in enumerate(("u → v", "v → −u")):
        p, q = np.array(info["endpoints"][side:side + 2])
        y = predict(*weights, p + t * (q-p))
        result.append(dict(name=name, values=y.tolist(), knots=knots[side]))
    return result


def main():
    training = read(OUT / "training.json")
    with np.load(OUT / "teacher.npz", allow_pickle=False) as pack:
        weights, task = pack["weights"], pack["task"]
    rng = np.random.default_rng(TEST_SEED)
    fresh = rng.standard_normal((SAMPLES, WIDTH))
    ref = predict(*weights, fresh)
    controls = rng.standard_normal((SAMPLES, WIDTH))
    linear = np.linalg.lstsq(controls, predict(*weights, controls), rcond=None)[0]
    basis = predict(*weights, np.eye(WIDTH))
    report = dict(width=WIDTH, samples=SAMPLES, seed=TEST_SEED,
                  teacher_task_error=relative(ref, predict(*task, fresh)),
                  teacher_condition=[float(np.linalg.cond(w)) for w in weights],
                  linear_error=relative(fresh @ linear, ref),
                  basis_linear_error=relative(fresh @ basis, ref))
    for mode in MODES:
        folder = OUT / mode
        metadata = training["observations"][mode]
        if "error" in metadata:
            report[mode] = dict(queries=metadata["queries"], error=None, failure=metadata["error"])
            continue
        scan = read(folder / "scan.json")
        if scan["queries"] != metadata["queries"]:
            raise ValueError("Transcript and scan disagree")
        p = Program.load(folder / "oscillator.npz")
        teacher = np.rint(weights * 256) / 256 if mode == "fixed" else weights
        y = predict(*teacher, fresh)
        output = run(p, fresh)
        fit = dict(queries=scan["queries"], attempts=scan["attempt"], depth=scan["depth"],
                   interval_counts=scan["counts"], scalars=p.scalars, ticks=p.period,
                   bytes=(folder / "oscillator.npz").stat().st_size,
                   error=relative(output, y), max_abs=float(np.max(abs(output - y))),
                   fp32_execution=relative(run(p, fresh, dtype=np.float32), y),
                   disabled_gate=relative(run(p, fresh, rectify=False), y),
                   compared_to_original=relative(output, ref))
        if mode in ("exact", "fixed"):
            proof, knots = certificate(folder, teacher, scan)
            fit.update(proof)
            if fit["error"] > 1e-12:
                raise ArithmeticError("Unexpected oscillator roundoff")
            if mode == "exact":
                report["segments"] = segments(weights, scan, knots)
        if mode == "float32":
            fit["error_against_fp32"] = relative(output, predict(
                *weights.astype(np.float32), fresh.astype(np.float32)))
        report[mode] = fit
        print(f"{mode}: {fit['queries']} observations, relative error {fit['error']:.5g}, "
              f"without ReLU {fit['disabled_gate']:.4g}, matches {fit.get('matched_units', '-')}")
    print(f"Linear control {report['linear_error']:.5g}")
    (OUT / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")


if __name__ == "__main__":
    main()
