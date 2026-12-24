"""Train a private teacher and record only external I/O for experiment 16."""
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from exact_ring import _dyadic_layer
from relu_identify import capture

OUT = Path("results/relu_16")
WIDTH, SEED, TRAIN, STEPS = 32, 16001, 4096, 1200
MODES = ("exact", "float64", "float32", "fixed")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")


def predict(a, b, x):
    return np.maximum(x @ a.T, 0) @ b.T


def relative(y, reference):
    return float(np.linalg.norm(y - reference) / np.linalg.norm(reference))


def train():
    """Train both matrices from independent initializations by full-batch Adam."""
    rng = np.random.default_rng(SEED)
    def orthogonal():
        return np.linalg.qr(rng.standard_normal((WIDTH, WIDTH)))[0]

    truth = np.stack([orthogonal(), orthogonal()])
    x = rng.standard_normal((TRAIN, WIDTH))
    labels = predict(*truth, x)
    weights = np.stack([orthogonal(), orthogonal()])
    m = np.zeros_like(weights)
    v = np.zeros_like(weights)
    progress = []
    for step in range(1, STEPS + 1):
        a, b = weights
        hidden = np.maximum(x @ a.T, 0)
        error = hidden @ b.T - labels
        if step == 1 or (step - 1) % 100 == 0:
            progress.append([step - 1, float(np.linalg.norm(error) / np.linalg.norm(labels))])
        grad = np.stack([((error @ b) * (hidden > 0)).T @ x, error.T @ hidden]) / len(x)
        m = .9 * m + .1 * grad
        v = .999 * v + .001 * grad**2
        lr = .008 * (.51 + .49 * np.cos(np.pi * step / STEPS))
        weights -= lr * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)
    progress.append([STEPS, relative(predict(*weights, x), labels)])
    return weights, truth, dict(seed=SEED, train=TRAIN, steps=STEPS, relative_error=progress)


def rational_oracle(a, b):
    """Exact outputs of stored IEEE dyadic weights, with no intermediate rounding."""
    p, e = _dyadic_layer(a)
    q, d = _dyadic_layer(b)
    def query(x):
        z, h = _dyadic_layer(np.asarray(x))
        values = q @ np.maximum(p @ z, 0)
        return tuple(Fraction(v, 1 << (e + d + h)) for v in values)
    return query


def floating_oracle(a, b, dtype):
    first, second = a.astype(dtype), b.astype(dtype)
    def query(x):
        return predict(first, second, x.astype(dtype))
    return query


def observe(weights, folder):
    a, b = weights
    info = {}
    for mode in MODES:
        folder_mode = folder / mode
        folder_mode.mkdir(exist_ok=True, parents=True)
        if mode == "exact":
            query = rational_oracle(a, b)
            protocol = "exact"
        elif mode == "fixed":
            # A second, fixed-point teacher. The API still performs ordinary
            # binary64 matrix-vector products. Treat the observed values exactly.
            fixed = np.rint(weights * 256) / 256
            query = floating_oracle(*fixed, np.float64)
            protocol = "exact"
        else:
            query = floating_oracle(a, b, np.dtype(mode))
            protocol = mode
        queries = 0
        def counted(x):
            nonlocal queries
            queries += 1
            return query(x)
        try:
            trace = capture(counted, WIDTH, protocol)
        except ValueError as exc:
            if mode != "float32":
                raise
            info[mode] = dict(queries=queries, error=str(exc))
            print(mode, "scan failed:", exc)
            continue
        save(folder_mode / "observations.json", trace)
        info[mode] = dict(queries=queries)
        print(mode, queries, "external vector observations")
    return info


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    weights, truth, info = train()
    np.savez(OUT / "teacher.npz", weights=weights, task=truth)
    print("Final training error", info["relative_error"][-1][1])
    info["observations"] = observe(weights, OUT)
    save(OUT / "training.json", info)


if __name__ == "__main__":
    main()
