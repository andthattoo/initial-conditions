"""Audit an already exported four-ReLU program against the private teacher."""
import argparse
from functools import partial
import json
from math import gcd
from pathlib import Path

import numpy as np

from adaptive_bound import prove_row
from deep_relu_identify import GRID, Observations
from evaluate_recursive_relu import SAMPLES, boundary_inputs, exact_matrix, match_rows, read
from exact_ring import _dyadic_layer
from fourth_bound import prove_deep_dead, prove_deep_row
from fourth_teacher import OUT, api, forward, relative
from linear_lattice import Program
from recursive_relu_lattice import ExactProgram, run

TEST_SEED = 20005


def undo_columns(matrix, order, scales):
    """Express a recovered map in the teacher's input coordinates."""
    result = np.empty_like(matrix)
    result[:, order] = matrix * np.asarray(scales, dtype=object)
    return result


def match_outputs(last, e):
    """Match observed rays. Pair zero slots with unused columns only for the audit."""
    absent = np.flatnonzero(~np.any(last, axis=0)).tolist()
    if not absent:
        return (*match_rows(last.T, e.T), absent)

    def key(col):
        scale = max(abs(col))
        if not scale:
            raise ArithmeticError("Zero teacher output direction")
        return tuple(v / scale for v in col)

    rays = {key(col) for col in last.T if any(col)}
    unused = [i for i, col in enumerate(e.T) if key(col) not in rays]
    if len(unused) != len(absent):
        raise ArithmeticError("Non-bijective output correspondence")
    completed = last.copy()
    completed[:, absent] = e[:, unused]
    return (*match_rows(completed.T, e.T), absent)


def changed_row(layer, recovered_index, teacher_index, row, reference, prove):
    """Verify simultaneous changes, in teacher units, independently of scan masks."""
    missing = np.flatnonzero(row != reference).tolist()
    if not missing:
        return None
    values = row[missing].tolist()
    proof = prove(reference, missing, replacements=values)
    if not proof.get("verified"):
        raise ArithmeticError("Unverified row replacements")
    return dict(layer=layer, teacher_row=teacher_index, recovered_row=recovered_index,
                teacher_columns=missing, teacher_values=[float(reference[k]) for k in missing],
                replacements=[float(v) for v in values], proof=proof)


def match_third(third, b, c):
    """Find a bijection of partially observed rows, proving every omitted edge.

    A nonzero recovered entry fixes the scale. Sparse supports can admit
    several candidates, so only proof-checked pairs participate in matching.
    """
    candidates = []
    for j, row in enumerate(third):
        support = np.flatnonzero(row).tolist()
        if not support:
            raise ArithmeticError(f"No nonzero entry to orient third row {j}")
        k = support[0]
        options = {}
        failure = None
        for i, reference in enumerate(c):
            if row[k] * reference[k] <= 0:
                continue
            scale = row[k] / reference[k]
            if any(row[t] != scale * reference[t] for t in support):
                continue
            try:
                record = changed_row(3, j, i, row / scale, reference, partial(prove_row, b))
            except ValueError as exc:
                # A failed bound rules out this particular certificate.
                failure = exc
                continue
            options[i] = (scale, record)
        if not options:
            raise ArithmeticError(f"No verified match for third row {j}") from failure
        candidates.append(options)

    # A bipartite augmenting path handles repeated sparse support patterns.
    owners = {}

    def assign(j, seen):
        for i in candidates[j]:
            if i in seen:
                continue
            seen.add(i)
            if i not in owners or assign(owners[i], seen):
                owners[i] = j
                return True
        return False

    for j in sorted(range(len(c)), key=lambda j: len(candidates[j])):
        if not assign(j, set()):
            raise ArithmeticError("Non-bijective third-row correspondence")
    order = [i for i, j in sorted(owners.items(), key=lambda pair: pair[1])]
    factors, records = zip(*(candidates[j][i] for j, i in enumerate(order)))
    return order, list(factors), [item for item in records if item is not None]


def compare_factors(recovered, original):
    """Certify equality after arbitrary permutations, positive scales and proved omissions."""
    first, second, third, fourth, last = recovered
    a, b, c, d, e = original
    if a.ndim != 2 or e.ndim != 2 or not a.size or not e.size:
        raise ValueError("Expected nonempty input and output maps")
    n = len(a)
    shapes = ((n, a.shape[1]), (n, n), (n, n), (n, n), (e.shape[0], n))
    if any(tuple(w.shape for w in maps) != shapes for maps in (original, recovered)):
        raise ValueError("Expected matching input, hidden and output dimensions")
    order_a, alpha = match_rows(first, a)
    order_b, beta = match_rows(undo_columns(second, order_a, alpha), b)
    order_e, delta, absent = match_outputs(last, e)
    order_c, gamma, invisible = match_third(undo_columns(third, order_b, beta), b, c)
    # The preceding certificate equates the entire gated third state after
    # rescaling, so the fourth-stage proofs may now use the original C.
    unscaled = undo_columns(fourth, order_c, gamma)
    dead = []
    for j, t in enumerate(order_e):
        if j in absent:
            if any(fourth[j]):
                raise ArithmeticError("Absent output ray requires a zero fourth row")
            proof = prove_deep_dead(b, c, d[t])
            if not proof.get("verified"):
                raise ArithmeticError("Unverified dead fourth unit")
            dead.append(dict(teacher_row=t, recovered_row=j, proof=proof))
            continue
        change = changed_row(4, j, t, unscaled[j] * delta[j], d[t],
                             partial(prove_deep_row, b, c))
        if change:
            invisible.append(change)
    changed_c = sum(len(r["teacher_columns"]) for r in invisible if r["layer"] == 3)
    changed_d = sum(len(r["teacher_columns"]) for r in invisible if r["layer"] == 4)
    return dict(first_matched=n, second_matched=n, third_matched=n, fourth_matched=n-len(dead),
                third_coefficients=n*n-changed_c, fourth_coefficients=(n-len(dead))*n-changed_d,
                first_order=order_a, second_order=order_b, third_order=order_c, fourth_order=order_e,
                replaced_coefficients=changed_c+changed_d, dead=dead, invisible=invisible)


def bracket_zero(left, right, score):
    """Seek an exact switch on an integer chord using homogeneity and bisection."""
    lo, hi = score(left), score(right)
    if not lo < 0 < hi:
        return None
    for _ in range(80):
        # The secant hits the exact root as soon as the bracket is linear.
        x = hi * left - lo * right
        common = gcd(*x)
        if common and score(x) == 0:
            return x // common
        # Both endpoints have the same implicit denominator. Double it.
        middle = left + right
        value = score(middle)
        if value == 0:
            return middle if any(middle) else None
        if value < 0:
            left, lo, right, hi = middle, value, 2 * right, 2 * hi
        else:
            left, lo, right, hi = 2 * left, 2 * lo, middle, value
    return None


def deep_boundaries(rows, weights):
    """Use floats to pick candidate brackets and exact dyadic signs to certify zeros."""
    inputs = np.asarray([x for x, _ in rows], dtype=np.int64)
    values = inputs.astype(float)
    integer = [_dyadic_layer(w)[0] for w in weights[:-1]]
    groups = []
    for stage, w in enumerate(weights[:-1]):
        values = values @ w.T
        if stage >= 2:
            probes = []
            for j in range(len(w)):
                column = values[:, j]
                lo, hi = np.argmin(column), np.argmax(column)
                if not column[lo] < 0 < column[hi]:
                    continue

                def score(x):
                    for layer in integer[:stage]:
                        x = np.maximum(layer @ x, 0)
                    return integer[stage][j] @ x

                probe = bracket_zero(*inputs[[lo, hi]].astype(object), score)
                if probe is not None:
                    if score(probe) != 0:
                        raise ArithmeticError("Failed exact boundary check")
                    probes.append(probe)
            groups.append(probes)
        values = np.maximum(values, 0)
    return groups


def audit_observations(folder, weights, queries, audit):
    obs = Observations.load(folder / "observations.json.gz")
    oracle = api(weights, "exact")
    if (not obs.exact or not obs.rows or obs.width != len(weights[0])
            or len(obs.rows) != queries or obs.scale <= 0):
        raise ArithmeticError("Incompatible observations")
    for x, y in obs.rows:
        z, den = oracle(x, GRID)
        if any(s * den != t * obs.scale for s, t in zip(y, z, strict=True)):
            raise ArithmeticError("Rounded or corrupt observation")
    audit.update(checked_queries=len(obs.rows), distinct_queries=len({tuple(x) for x, _ in obs.rows}))
    return deep_boundaries(obs.rows, weights)


def certificate(folder, weights, info):
    p = ExactProgram.load(folder / "exact_ring.json")
    original = [exact_matrix(w) for w in weights]
    audit = compare_factors(p.maps(), original)
    third, fourth = audit_observations(folder, weights, info["queries"], audit)
    rng = np.random.default_rng(TEST_SEED + 1)
    n = p.width
    examples = rng.integers(-(2**16), 2**16, (64, n)).astype(object)
    boundaries = boundary_inputs(*original[:2])
    inputs = [*examples, *boundaries, *third, *fourth, np.zeros(n, dtype=object)]
    errors = 0
    for x in inputs:
        actual = np.asarray(p.run(x), dtype=object)
        expected = forward(original, x)
        errors += int(np.count_nonzero(actual != expected))
    if errors:
        raise ArithmeticError(f"{errors} exact scalar outputs disagree")
    audit.update(examples=len(inputs), tests=len(inputs)*n, mismatches=errors,
                 random_cases=len(examples), boundary_cases=len(boundaries)+len(third)+len(fourth),
                 first_boundaries=n, second_boundaries=n, third_boundaries=len(third),
                 fourth_boundaries=len(fourth), zero_cases=1, ring_ticks=p.ticks,
                 ring_bytes=(folder / "exact_ring.json").stat().st_size)
    return audit


def evaluate(folder):
    scan = read(folder / "scan.json")
    program = Program.load(folder / "oscillator.npz")
    with np.load(folder / "teacher.npz", allow_pickle=False) as pack:
        weights, task = pack["weights"], pack["task"]
    audit = certificate(folder, weights, scan)
    rng = np.random.default_rng(TEST_SEED)
    n = len(weights[0])
    fresh = rng.standard_normal((SAMPLES, n))
    ref = forward(weights, fresh)
    controls = rng.standard_normal((SAMPLES, n))
    linear = np.linalg.lstsq(controls, forward(weights, controls), rcond=None)[0]
    output = run(program, fresh)
    scores = dict(width=n, samples=SAMPLES, test_seed=TEST_SEED, queries=scan["queries"],
                  certificate=audit, teacher_task_error=relative(ref, forward(task, fresh)),
                  teacher_condition=np.linalg.cond(weights).tolist(),
                  linear_error=relative(fresh @ linear, ref),
                  relative_fp64=relative(output, ref),
                  relative_fp32=relative(run(program, fresh, dtype=np.float32), ref),
                  max_abs=float(np.max(abs(output - ref))), scalars=program.scalars,
                  period=program.period, bytes=(folder / "oscillator.npz").stat().st_size)
    for k, label in enumerate(("first", "second", "third", "fourth")):
        gates = tuple(i != k for i in range(4))
        scores["no_" + label] = relative(run(program, fresh, gates=gates), ref)
    scores["no_gates"] = relative(run(program, fresh, gates=(False,) * 4), ref)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=OUT)
    folder = parser.parse_args().folder
    scores = evaluate(folder)
    (folder / "metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    audit = scores["certificate"]
    print(f"{audit['fourth_matched']} rays, {audit['third_coefficients']} C and "
          f"{audit['fourth_coefficients']} D coefficients, {audit['tests']} exact tests, "
          f"FP64 {scores['relative_fp64']:.5g}, FP32 {scores['relative_fp32']:.5g}", flush=True)


if __name__ == "__main__":
    main()
