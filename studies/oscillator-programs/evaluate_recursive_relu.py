"""Evaluate already-exported three-ReLU lattices. Private weights enter the audit here."""
from fractions import Fraction
import json

import numpy as np

from deep_relu_identify import GRID, Observations
from recursive_relu_lattice import ExactProgram, run
from recursive_relu_teacher import OUT, WIDTH, api, forward, relative
from linear_lattice import Program
from relu_identify import solve_exact


SAMPLES, TEST_SEED = 4096, 18005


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


def compare_factors(recovered, original, coverage):
    """Match positive input rows and output columns. Audit any unobserved edges."""
    first, second, third, last = recovered
    a, b, c, d = original
    order_a, alpha = match_rows(first, a)
    order_d, delta = match_rows(last.T, d.T)
    unscaled_b = np.empty_like(second)
    for i, t in enumerate(order_a):
        unscaled_b[:, t] = second[:, i] * alpha[i]
    order_b, beta = match_rows(unscaled_b, b)
    invisible = []
    matched = 0
    for j, t in enumerate(order_d):
        missing = [k for k, count in enumerate(coverage[j]) if not count]
        # Prove a chain of single deletions, using the updated row at each
        # step. Removing positive entries first tightens subsequent bounds.
        current = c[t].copy()
        for k in sorted(missing, key=lambda k: -current[order_b[k]]):
            s = order_b[k]
            if third[j, k] != 0:
                raise ArithmeticError("Nonzero fill at unobserved coefficient")
            from recursive_relu_bound import prove_invisible
            proof = prove_invisible(b, current, s)
            current[s] = Fraction(0)
            invisible.append(dict(teacher_row=t, teacher_col=s, teacher_value=float(c[t, s]),
                                  recovered_row=j, recovered_col=k, proof=proof))
        for k, s in enumerate(order_b):
            if k in missing:
                continue
            if third[j, k] * beta[k] * delta[j] != c[t, s]:
                raise ArithmeticError(f"Different third coefficient {j}, {k}")
            else:
                matched += 1
    return dict(first_matched=len(order_a), second_matched=len(order_b),
                third_matched=len(order_d), third_coefficients=matched,
                first_order=order_a, second_order=order_b, third_order=order_d,
                invisible=invisible)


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


def third_boundaries(rows, original):
    """Use observed interior points to bracket switches, then solve on exact chords.

    All-positive first preactivations stay positive along the chord. The second
    gates partition it into intervals where each third preactivation is linear.
    Floating point only selects candidates. Every boundary is checked exactly.
    """
    a, b, c, _ = original
    # Positive homogeneity lets us use integer x numerators without dividing by GRID.
    x = np.asarray([point for point, _ in rows], dtype=np.int64)
    h = x @ a.astype(float).T
    inside = np.all(h > 0, axis=1)
    x = x[inside]
    q = np.maximum(h[inside] @ b.astype(float).T, 0) @ c.astype(float).T
    boundaries = []
    for j, row in enumerate(c):
        lo, hi = np.argmin(q[:, j]), np.argmax(q[:, j])
        if not q[lo, j] < 0 < q[hi, j]:
            continue
        left, right = x[[lo, hi]].astype(object)
        h0, h1 = a @ left, a @ right
        if min(min(h0), min(h1)) <= 0:
            raise ArithmeticError("Third boundary chord exits first region")
        z0, z1 = b @ h0, b @ h1
        cuts = sorted({u / (u - v) for u, v in zip(z0, z1) if u * v < 0})
        start, f0 = Fraction(0), row @ np.maximum(z0, 0)
        if not f0 < 0 < row @ np.maximum(z1, 0):
            raise ArithmeticError("Unbracketed third boundary")
        for stop in [*cuts, Fraction(1)]:
            f1 = row @ np.maximum(z0 + stop * (z1 - z0), 0)
            if f1 >= 0:
                t = start - f0 * (stop - start) / (f1 - f0)
                probe = left + t * (right - left)
                if row @ np.maximum(b @ (a @ probe), 0) != 0:
                    raise ArithmeticError("Failed exact third boundary check")
                boundaries.append(probe)
                break
            start, f0 = stop, f1
    return boundaries


def audit_observations(directory, weights, original, info, audit):
    """Check all exact response vectors and post-hoc signs at selected patches."""
    obs = Observations.load(directory / "observations.json.gz")
    oracle = api(weights, "exact")
    if not obs.exact or obs.width != WIDTH or len(obs.rows) != info["queries"]:
        raise ArithmeticError("Incompatible observations")
    for x, y in obs.rows:
        z, den = oracle(x, GRID)
        if any(s * den != t * obs.scale for s, t in zip(y, z, strict=True)):
            raise ArithmeticError("Rounded or corrupt observation")
    patches = info["selected_patches"]
    a, b, c, _ = original
    anchors = exact_matrix([p["x"] for p in patches])
    h = anchors @ a.T
    z = h @ b.T
    q = np.maximum(z, 0) @ c.T
    m2 = (z[:, audit["second_order"]] > 0).astype(int)
    m3 = (q[:, audit["third_order"]] > 0).astype(int)
    if not np.all(h > 0):
        raise ArithmeticError("Patch outside positive first region")
    for mask, key in [(m2, "m2"), (m3, "m3")]:
        if not np.array_equal(mask, [p[key] for p in patches]):
            raise ArithmeticError(f"Inferred gate mismatch for {key}")
    if not np.array_equal(m3.T @ m2, info["coverage"]):
        raise ArithmeticError("Incorrect coactivation counts")
    audit.update(checked_queries=len(obs.rows), distinct_queries=len({tuple(x) for x, _ in obs.rows}),
                 patches_checked=len(patches), gates_checked=m2.size + m3.size, first_positive=True)
    return third_boundaries(obs.rows, original)


def certificate(directory, weights, info):
    p = ExactProgram.load(directory / "exact_ring.json")
    original = [exact_matrix(w) for w in weights]
    audit = compare_factors(p.maps(), original, info["coverage"])
    third = audit_observations(directory, weights, original, info, audit)
    rng = np.random.default_rng(TEST_SEED + 1)
    examples = rng.integers(-(2**16), 2**16, (64, WIDTH)).astype(object)
    boundaries = boundary_inputs(*original[:2])
    inputs = [*examples, *boundaries, *third, np.zeros(WIDTH, dtype=object)]
    errors = 0
    for x in inputs:
        actual = np.asarray(p.run(x), dtype=object)
        expected = forward(original, x)
        errors += int(np.count_nonzero(actual != expected))
    if errors:
        raise ArithmeticError(f"{errors} exact scalar outputs disagree")
    audit.update(examples=len(inputs), tests=len(inputs)*WIDTH, mismatches=errors,
                 random_cases=len(examples), boundary_cases=len(boundaries)+len(third),
                 first_boundaries=WIDTH, second_boundaries=WIDTH, third_boundaries=len(third),
                 zero_cases=1, ring_ticks=p.ticks,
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
                  linear_error=relative(fresh @ linear, ref))
    for mode in ("exact", "float64"):
        folder = OUT / mode
        scan = read(folder / "scan.json")
        program = Program.load(folder / "oscillator.npz")
        output = run(program, fresh)
        scores = dict(queries=scan["queries"], relative_fp64=relative(output, ref),
                      relative_fp32=relative(run(program, fresh, dtype=np.float32), ref),
                      max_abs=float(np.max(abs(output - ref))), scalars=program.scalars,
                      period=program.period, bytes=(folder / "oscillator.npz").stat().st_size)
        for label, gates in [("no_first", (False, True, True)), ("no_second", (True, False, True)),
                             ("no_third", (True, True, False)), ("no_gates", (False, False, False))]:
            scores[label] = relative(run(program, fresh, gates=gates), ref)
        if mode == "exact":
            report["certificate"] = certificate(folder, weights, scan)
            if scores["relative_fp64"] > 1e-12:
                raise ArithmeticError("Oscillator disagrees with certified map")
        report[mode] = scores
        print(f"{mode}: {scores['queries']} observations, error {scores['relative_fp64']:.5g}",
              flush=True)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")


if __name__ == "__main__":
    main()
