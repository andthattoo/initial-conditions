"""Experiment 15. Train a linear teacher, then extract and verify local programs."""
import argparse
import json
from pathlib import Path

import numpy as np

import exact_ring
from linear_lattice import (Program, best_circulant, conservative, extract, half_period,
                            from_observations, run, stationary_grid, tick)


OUT = Path("results/linear_15")
WIDTH, DEPTH, SEED = 32, 8, 15001
NTRAIN, NTEST = 1024, 4096
SPANS = (1, 2, 4, 8)


def teacher(layers, x):
    """The teacher is a sequence of learned maps, without bias or activation."""
    y = x
    for w in layers:
        y = y @ w.T
    return y


def relative(y, reference):
    norm = np.linalg.norm(reference)
    if norm == 0:
        return float(np.linalg.norm(y))
    return float(np.linalg.norm(y - reference) / norm)


def train(seed=SEED, output_scale=0.5):
    """Full-batch gradient descent on a known dense noiseless regression task."""
    rng = np.random.default_rng(seed)
    n = WIDTH
    def orthogonal():
        return np.linalg.qr(rng.standard_normal((n, n)))[0]

    target = (orthogonal() * np.geomspace(.20, 1.80, n)) @ orthogonal().T
    inputs = rng.standard_normal((NTRAIN, n))
    labels = inputs @ target.T
    weights = np.stack([orthogonal() for _ in range(DEPTH)])
    weights[-1] *= output_scale
    # Full-batch loss is quadratic in the end-to-end map. The two sufficient
    # statistics below give its exact gradient without replaying the dataset.
    xx = inputs.T @ inputs / NTRAIN
    yx = labels.T @ inputs / NTRAIN
    history = []
    rate = .045
    for step in range(5001):
        products = [np.eye(n)]
        for w in weights:
            products.append(w @ products[-1])
        if step % 100 == 0:
            err = relative(teacher(weights, inputs), labels)
            history.append([step, err])
            if err < 1e-10 or step == 5000:
                break
        # Differentiate 0.5 * mean_i ||f(x_i) - y_i||_2^2.
        grad = products[-1] @ xx - yx
        for i in reversed(range(DEPTH)):
            update = grad @ products[i].T
            grad = weights[i].T @ grad
            weights[i] -= rate * update
    if not np.isfinite(weights).all():
        raise ArithmeticError(f"Teacher failed to fit the regression task: {history[-1]}")
    return weights, target, dict(seed=seed, train_size=NTRAIN, learning_rate=rate, output_scale=output_scale,
                                 steps=step, train_relative_error=history)


def grouped(layers, span):
    """Expose only the callable for each group. Each one needs n basis queries."""
    if span < 1 or len(layers) % span:
        raise ValueError("Span must divide the teacher depth")
    programs = []
    for i in range(0, len(layers), span):
        blocks = layers[i:i + span]
        programs.append(extract(lambda x: teacher(blocks, x), layers.shape[-1]))
    return Program.chain(programs)


def measure(layers, inputs, folder):
    n = layers.shape[-1]
    eye = np.eye(n)
    reference = teacher(layers, eye).T
    output = teacher(layers, inputs)
    groups = []
    for span in SPANS:
        p = grouped(layers, span)
        file = folder / f"span{span}.npz"
        p.save(file)
        p = Program.load(file)
        operator = run(p, eye).T
        responses = run(p, inputs)
        error = relative(operator, reference)
        sample_error = relative(responses, output)
        fp32 = relative(run(p, eye, dtype=np.float32).T, reference)
        # Compare *each* compiled group boundary against the corresponding
        # end-to-end teacher prefix. The interior of a group is unconstrained.
        basis, tape = eye, p.tape()
        boundaries = []
        size = p.period // p.count
        for i in range(p.period):
            basis, tape = tick(basis, tape)
            if (i + 1) % size == 0:
                end = span * ((i + 1) // size)
                boundaries.append(relative(basis, teacher(layers[:end], eye)))
        groups.append(dict(span=span, programs=p.count, ticks=p.period, scalars=p.scalars,
                           queries=n * p.count, operator_error=error, sample_error=sample_error,
                           float32_error=fp32, max_abs_operator_error=float(np.max(abs(operator - reference))),
                           boundary_errors=boundaries, max_boundary_error=max(boundaries),
                           bytes=file.stat().st_size))
        print(f"span {span}: {p.period} ticks, operator {error:.3e}, samples {sample_error:.3e}, fp32 {fp32:.3e}")
        if max(error, sample_error, *boundaries) > 1e-12 or fp32 > 1e-4:
            raise ArithmeticError("Unexpected extraction error")
    return reference, groups


def passive_checks(layers, reference, fresh):
    """Fit from independent observations and from one self-fed trajectory."""
    n = len(reference)
    seed = SEED + 2
    inputs = np.random.default_rng(seed).standard_normal((2*n, n))
    trajectory = [inputs[0]]
    for _ in range(2*n):
        trajectory.append(teacher(layers, trajectory[-1]))
    trace = np.stack(trajectory)
    cases = {"independent": (inputs, teacher(layers, inputs)),
             "self_fed": (trace[:-1], trace[1:])}
    rows = []
    test = teacher(layers, fresh)
    for name, (x, y) in cases.items():
        for count in (n // 2, n, 2*n):
            p, rank, s = from_observations(x[:count], y[:count])
            # Emulate recording the same trace in float32. Inference and
            # extraction stay in float64 to isolate observation precision.
            recorded, _, _ = from_observations(x[:count].astype("f4"), y[:count].astype("f4"))
            result = dict(observations=count, source=name, rank=rank,
                          rounded_operator_error=relative(run(recorded, np.eye(n)).T, reference),
                          condition=float(s[0]/s[-1]) if count >= n and s[-1] > 0 else None,
                          observed_error=relative(run(p, x[:count]), y[:count]),
                          operator_error=relative(run(p, np.eye(n)).T, reference),
                          sample_error=relative(run(p, fresh), test))
            rows.append(result)
            if name == "independent" and count >= n and result["operator_error"] > 1e-10:
                raise ArithmeticError("Unexpected error with independent full-rank inputs")
    return dict(seed=seed, results=rows)


def control_checks(program, reference, inputs):
    n = len(reference)
    eye = np.eye(n)
    u, sigma, vt = np.linalg.svd(reference)
    circ = best_circulant(reference)
    ortho = u @ vt
    # No learned gain in this control. A single shared scalar is allowed
    # in the second version. These bounds hold even with nonlocal rotations.
    best_scale = float(sigma.mean())
    simple = Program(program.right, np.sign(program.gain), program.left)
    no_scale = run(simple, eye).T
    grid = stationary_grid(program, eye).T
    exact_rot, _, scale, drift = conservative(program, eye)
    y, _, _, sample_drift = conservative(program, inputs)
    checks = dict(grid_operator_error=relative(grid, reference),
                  grid_sites=(program.period + 1) * n,
                  singular_values=sigma.tolist(),
                  orthogonal_floor=relative(ortho, reference),
                  shared_scale_floor=relative(best_scale * ortho, reference),
                  no_gain_magnitude_error=relative(no_scale, reference),
                  conservative_operator_error=relative(exact_rot.T, reference),
                  conservative_sample_error=relative(y, inputs @ reference.T),
                  conservative_energy_drift=max(drift, sample_drift),
                  conservative_readout_scale=scale)
    if max(checks["grid_operator_error"], checks["conservative_operator_error"],
           checks["conservative_sample_error"], checks["conservative_energy_drift"],
           abs(checks["no_gain_magnitude_error"] - checks["orthogonal_floor"])) > 1e-12:
        raise ArithmeticError("Unexpected grid or conservative result")
    return relative(circ, reference), checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    layers, target, training = train()
    if training["train_relative_error"][-1][1] >= 1e-10:
        raise ArithmeticError("Regression target not reached")
    path = folder / "teacher.npz"
    np.savez(path, layers=layers, task=target)
    with np.load(path, allow_pickle=False) as pack:
        layers = pack["layers"]
    x = np.random.default_rng(SEED + 1).standard_normal((NTEST, WIDTH))
    training.update(test_seed=SEED + 1, test_error=relative(teacher(layers, x), x @ target.T),
                    teacher_bytes=path.stat().st_size, teacher_weight_bytes=layers.nbytes)
    print(f"Teacher fit in {training['steps']} steps, test error {training['test_error']:.3e}")
    # Reproduce the first, slower training run. Check whether a worse fit
    # to the target is still faithfully extracted by the same local law.
    slow, _, initial = train(output_scale=1.)
    other = grouped(slow, DEPTH)
    initial.update(test_error=relative(teacher(slow, x), x @ target.T),
                   extraction_error=relative(run(other, x), teacher(slow, x)))
    if initial["extraction_error"] > 1e-12:
        raise ArithmeticError("Could not extract the first teacher")
    print(f"Initial run: teacher error {initial['test_error']:.3e}, extraction error {initial['extraction_error']:.3e}")
    reference, groups = measure(layers, x, folder)
    p = Program.load(folder / f"span{DEPTH}.npz")
    floor, checks = control_checks(p, reference, x)
    passive = passive_checks(layers, reference, x)
    exact = exact_ring.certify(layers, folder)
    print(f"Static grid {checks['grid_operator_error']:.3e}, conservative {checks['conservative_operator_error']:.3e}")
    print(f"Exact ring verified {exact['basis_coefficients']} coefficients and {exact['example_values']} extra outputs")
    demo = dict(states=run(p, x[0], trace=True).tolist(),
                target=teacher(layers, x[:1])[0].tolist(), gain_tick=half_period(WIDTH) + 1)
    results = dict(width=WIDTH, depth=DEPTH, probes=WIDTH, samples=NTEST,
                   teacher_scalars=layers.size, dense_scalars=reference.size,
                   tape_slots=sum(a.size for a in p.tape()), training=training,
                   initial_fit=initial, groups=groups, ring_floor=floor, checks=checks, exact=exact,
                   exact_mismatches=exact["basis_mismatches"], passive=passive, demo=demo)
    (folder / "evaluation.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
