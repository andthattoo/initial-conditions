"""Evaluate already-exported two-ReLU lattices. Private weights enter the audit here."""
from fractions import Fraction
import json

import numpy as np

from deep_relu_identify import GRID, Observations
from deep_relu_lattice import ExactProgram, run
from deep_relu_teacher import OUT, WIDTH, api, forward, relative
from linear_lattice import Program
from relu_identify import solve_exact


SAMPLES, TEST_SEED = 4096, 17005


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def exact_matrix(m):
    return np.array([[Fraction(float(v)) for v in row] for row in m], dtype=object)


def match_rows(found, original):
    """Match positive rays bijectively and return recovered/original scales."""
    def norm(row):
        scale = max(abs(row))
        if not scale:
            raise ValueError("Zero hidden direction")
        return tuple(v / scale for v in row)
    keys = [norm(row) for row in original]
    order = [keys.index(norm(row)) for row in found]
    if sorted(order) != list(range(len(original))):
        raise ArithmeticError("Non-bijective ray correspondence")
    factors = [max(abs(row)) / max(abs(original[i])) for row, i in zip(found, order)]
    return order, factors


def compare_factors(recovered, original):
    first, middle, last = recovered
    a, b, c = original
    rows, alpha = match_rows(first, a)
    cols, beta = match_rows(last.T, c.T)
    for j, t in enumerate(cols):
        for i, s in enumerate(rows):
            if middle[j, i] * alpha[i] * beta[j] != b[t, s]:
                raise ArithmeticError(f"Different middle coefficient {j}, {i}")
    return dict(first_matched=len(rows), second_matched=len(cols), middle_matched=middle.size,
                first_order=rows, second_order=cols)


def boundary_inputs(a, b):
    """One exact first-boundary and second-boundary input per hidden unit."""
    n = len(a)
    h = np.full((n, 2*n), Fraction(1), dtype=object)
    for j, row in enumerate(b):
        h[j, j] = Fraction(0)
        pos = sum(t for t in row if t > 0)
        neg = -sum(t for t in row if t < 0)
        if not pos or not neg:
            raise ValueError("Second hyperplane does not cut the positive orthant")
        h[:, n+j] = [neg if value > 0 else pos for value in row]
        if row @ h[:, n+j] != 0:
            raise ArithmeticError("Wrong boundary")
    # Use one square right hand side per solve.
    return np.concatenate([solve_exact(a, h[:, :n]), solve_exact(a, h[:, n:])], axis=1).T


def audit_observations(directory, weights, info, order):
    """Check all exact response vectors and post-hoc hidden signs at anchors."""
    obs = Observations.load(directory / "observations.json.gz")
    oracle = api(weights, "exact")
    if len(obs.rows) != info["queries"]:
        raise ArithmeticError("Wrong number of observations")
    for x, y in obs.rows:
        z, den = oracle(x, GRID)
        if any(s * den != t * obs.scale for s, t in zip(y, z, strict=True)):
            raise ArithmeticError("Rounded or corrupt observation")
    if info["retries"]:
        raise ValueError("Anchor indexing requires an accepted first stencil")
    first = info["first_queries"]
    anchors = [x for x, _ in obs.rows[first::2*WIDTH+1]]
    a, b = [exact_matrix(w) for w in weights[:2]]
    h = np.asarray(anchors, dtype=object) @ a.T
    z = h @ b.T
    if not np.all(h > 0) or not np.array_equal(z[:, order] > 0, info["masks"]):
        raise ArithmeticError("Inferred hidden gate mismatch")
    return dict(checked_queries=len(obs.rows),
                distinct_queries=len({tuple(x) for x, _ in obs.rows}),
                gates_checked=z.size, first_positive=True)


def certificate(directory, weights, info):
    p = ExactProgram.load(directory / "exact_ring.json")
    original = [exact_matrix(w) for w in weights]
    audit = compare_factors(p.maps(), original)
    audit.update(audit_observations(directory, weights, info, audit["second_order"]))
    rng = np.random.default_rng(TEST_SEED + 1)
    examples = rng.integers(-(2**16), 2**16, (64, WIDTH)).astype(object)
    boundaries = boundary_inputs(*original[:2])
    inputs = [*examples, *boundaries, np.zeros(WIDTH, dtype=object)]
    errors = 0
    for x in inputs:
        actual = np.asarray(p.run(x), dtype=object)
        expected = forward(original, x)
        errors += int(np.count_nonzero(actual != expected))
    if errors:
        raise ArithmeticError(f"{errors} exact scalar outputs disagree")
    audit.update(examples=len(inputs), tests=len(inputs)*WIDTH, mismatches=errors,
                 random_cases=len(examples), boundary_cases=len(boundaries), ring_ticks=p.ticks,
                 ring_bytes=(directory / "exact_ring.json").stat().st_size)
    return audit


def main():
    with np.load(OUT / "teacher.npz", allow_pickle=False) as pack:
        weights, task = pack["weights"], pack["task"]
    rng = np.random.default_rng(TEST_SEED)
    fresh = rng.standard_normal((SAMPLES, WIDTH))
    ref = forward(weights, fresh)
    controls = rng.standard_normal((SAMPLES, WIDTH))
    linear = np.linalg.lstsq(controls, forward(weights, controls), rcond=None)[0]
    report = dict(width=WIDTH, samples=SAMPLES, seed=TEST_SEED,
                  teacher_task_error=relative(ref, forward(task, fresh)),
                  teacher_condition=np.linalg.cond(weights).tolist(),
                  linear_error=relative(fresh @ linear, ref),
                  odd_linearity_error=relative(ref - forward(weights, -fresh),
                      fresh @ (forward(weights, np.eye(WIDTH)) - forward(weights, -np.eye(WIDTH)))))
    for mode in ("exact", "float64", "fixed"):
        folder = OUT / mode
        scan = read(folder / "scan.json")
        program = Program.load(folder / "oscillator.npz")
        teacher = np.rint(weights * 32) / 32 if mode == "fixed" else weights
        y = forward(teacher, fresh)
        output = run(program, fresh)
        scan.update(error=relative(output, y), max_abs=float(np.max(abs(output - y))),
                    fp32_execution=relative(run(program, fresh, dtype=np.float32), y),
                    against_original=relative(output, ref), scalars=program.scalars,
                    ticks=program.period, bytes=(folder / "oscillator.npz").stat().st_size,
                    no_first=relative(run(program, fresh, gates=(False, True)), y),
                    no_second=relative(run(program, fresh, gates=(True, False)), y),
                    neither=relative(run(program, fresh, gates=(False, False)), y))
        if mode in ("exact", "fixed"):
            scan.update(certificate(folder, teacher, scan))
            if scan["error"] > 1e-12:
                raise ArithmeticError("Oscillator disagrees with certified map")
        report[mode] = scan
        print(f"{mode}: {scan['queries']} observations, error {scan['error']:.5g}, "
              f"exact tests {scan.get('tests', '-')}, mismatches {scan.get('mismatches', '-')}", flush=True)
    (OUT / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")


if __name__ == "__main__":
    main()
