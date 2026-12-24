"""Post-extraction audit and execution measurements for the adaptive scans."""
import argparse
import json

import numpy as np

from adaptive_bound import prove_dead, prove_row
from adaptive_teacher import OUT, SEEDS
from evaluate_recursive_relu import (
    SAMPLES, audit_observations, boundary_inputs, exact_matrix, match_rows, read,
)
from linear_lattice import Program
from recursive_relu_lattice import ExactProgram, run
from recursive_relu_teacher import WIDTH, forward, relative

TEST_SEED = 19005


def match_outputs(last, d):
    """Match the observed positive rays, allowing a single zero placeholder."""
    zero = np.flatnonzero(~np.any(last, axis=0)).tolist()
    if not zero:
        return (*match_rows(last.T, d.T), None)
    if len(zero) != 1:
        raise ArithmeticError("Expected at most one absent output ray")
    j = zero[0]
    # Complete the permutation only for auditing masks. The missing direction
    # never enters either saved program, and needs its own dead-unit proof.
    def key(col):
        scale = max(abs(col))
        if not scale:
            raise ArithmeticError("Zero teacher output direction")
        return tuple(v / scale for v in col)

    rays = {key(col) for col in last.T if any(col)}
    unused = [i for i, col in enumerate(d.T) if key(col) not in rays]
    if len(unused) != 1:
        raise ArithmeticError("Non-bijective output correspondence")
    completed = last.copy()
    completed[:, j] = d[:, unused[0]]
    return (*match_rows(completed.T, d.T), j)


def compare_factors(recovered, original, coverage):
    """Undo positive scales and permutations, then prove all changes jointly per row."""
    first, second, third, last = recovered
    a, b, c, d = original
    order_a, alpha = match_rows(first, a)
    order_d, delta, absent = match_outputs(last, d)
    unscaled_b = np.empty_like(second)
    for i, t in enumerate(order_a):
        unscaled_b[:, t] = second[:, i] * alpha[i]
    order_b, beta = match_rows(unscaled_b, b)
    coverage = np.asarray(coverage)
    if absent is not None and coverage.shape == (len(c) - 1, len(b)):
        coverage = np.insert(coverage, absent, 0, axis=0)
    if coverage.shape != c.shape or (coverage < 0).any():
        raise ValueError("Invalid coverage matrix")

    invisible, dead = [], []
    matched = 0
    for j, t in enumerate(order_d):
        if j == absent:
            if any(third[j]) or any(coverage[j]):
                raise ArithmeticError("Absent output ray has coefficients or claimed coverage")
            proof = prove_dead(b, c[t])
            if not proof.get("verified"):
                raise ArithmeticError("Unverified dead unit")
            dead.append(dict(teacher_row=t, recovered_row=j, proof=proof))
            continue
        edges = []
        for k, s in enumerate(order_b):
            replacement = third[j, k] * beta[k] * delta[j]
            if coverage[j, k]:
                if replacement != c[t, s]:
                    raise ArithmeticError(f"Different observed third coefficient {j}, {k}")
                matched += 1
            else:
                edges.append((s, k, replacement))
        if edges:
            edges.sort()
            missing = [s for s, _, _ in edges]
            values = [v for _, _, v in edges]
            proof = prove_row(b, c[t], missing, replacements=values)
            if not proof.get("verified"):
                raise ArithmeticError("Unverified row replacements")
            invisible.append(dict(teacher_row=t, recovered_row=j, teacher_columns=missing,
                                  recovered_columns=[k for _, k, _ in edges],
                                  teacher_values=[float(c[t, s]) for s in missing],
                                  replacements=[float(v) for v in values], proof=proof))
    return dict(first_matched=len(order_a), second_matched=len(order_b),
                third_matched=len(order_d)-len(dead), third_coefficients=matched,
                first_order=order_a, second_order=order_b, third_order=order_d,
                replaced_coefficients=sum(len(r["teacher_columns"]) for r in invisible),
                dead=dead, invisible=invisible)


def padded_scan(info, audit):
    """Include the dead (always closed) gate if scan arrays list only visible rays."""
    n = len(audit["third_order"])
    if not audit["dead"]:
        return info
    j = audit["dead"][0]["recovered_row"]
    coverage = info["coverage"]
    if len(coverage) == n - 1:
        coverage = np.insert(coverage, j, 0, axis=0).tolist()
    patches = []
    for p in info["selected_patches"]:
        m3 = p["m3"]
        if len(m3) == n - 1:
            m3 = m3[:j] + [0] + m3[j:]
        patches.append(dict(p, m3=m3))
    return dict(info, coverage=coverage, selected_patches=patches)


def certificate(folder, weights, info):
    p = ExactProgram.load(folder / "exact_ring.json")
    original = [exact_matrix(w) for w in weights]
    audit = compare_factors(p.maps(), original, info["coverage"])
    third = audit_observations(folder, weights, original, padded_scan(info, audit), audit)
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
                 ring_bytes=(folder / "exact_ring.json").stat().st_size)
    return audit


def evaluate(folder):
    scan = read(folder / "scan.json")
    program = Program.load(folder / "oscillator.npz")
    with np.load(folder / "teacher.npz", allow_pickle=False) as pack:
        weights, task = pack["weights"], pack["task"]
    audit = certificate(folder, weights, scan)
    rng = np.random.default_rng(TEST_SEED)
    fresh = rng.standard_normal((SAMPLES, WIDTH))
    ref = forward(weights, fresh)
    controls = rng.standard_normal((SAMPLES, WIDTH))
    linear = np.linalg.lstsq(controls, forward(weights, controls), rcond=None)[0]
    output = run(program, fresh)
    scores = dict(width=WIDTH, samples=SAMPLES, test_seed=TEST_SEED, queries=scan["queries"],
                  certificate=audit, teacher_task_error=relative(ref, forward(task, fresh)),
                  teacher_condition=np.linalg.cond(weights).tolist(),
                  linear_error=relative(fresh @ linear, ref),
                  relative_fp64=relative(output, ref),
                  relative_fp32=relative(run(program, fresh, dtype=np.float32), ref),
                  max_abs=float(np.max(abs(output - ref))), scalars=program.scalars,
                  period=program.period, bytes=(folder / "oscillator.npz").stat().st_size)
    for label, gates in [("no_first", (False, True, True)), ("no_second", (True, False, True)),
                         ("no_third", (True, True, False)), ("no_gates", (False, False, False))]:
        scores[label] = relative(run(program, fresh, gates=gates), ref)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", nargs="*", type=int, help="Teacher seeds (default both)")
    for seed in parser.parse_args().seeds or SEEDS:
        folder = OUT / str(seed)
        scores = dict(seed=seed, **evaluate(folder))
        (folder / "metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
        audit = scores["certificate"]
        print(f"{seed}  {audit['third_matched']} rays, {audit['third_coefficients']} coefficients, "
              f"{audit['tests']} exact tests, FP64 {scores['relative_fp64']:.5g}, "
              f"FP32 {scores['relative_fp32']:.5g}", flush=True)


if __name__ == "__main__":
    main()
