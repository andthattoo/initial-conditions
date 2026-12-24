"""Private training and external-response APIs for experiment 18."""
from pathlib import Path
import json

import numpy as np

from exact_ring import _dyadic_layer

OUT = Path("results/relu_18")
WIDTH, SEED, TRAIN, STEPS = 32, 18001, 4096, 1800


def forward(weights, x):
    for w in weights[:-1]:
        x = np.maximum(x @ w.T, 0)
    return x @ weights[-1].T


def relative(y, target):
    return float(np.linalg.norm(y - target) / np.linalg.norm(target))


def train(seed=SEED):
    rng = np.random.default_rng(seed)

    def maps():
        return np.stack([np.linalg.qr(rng.standard_normal((WIDTH, WIDTH)))[0] for _ in range(4)])

    task = maps()
    x = rng.standard_normal((TRAIN, WIDTH))
    labels = forward(task, x)
    weights = maps()
    m = np.zeros_like(weights)
    v = np.zeros_like(weights)
    history = []
    for step in range(1, STEPS + 1):
        a, b, c, d = weights
        h = np.maximum(x @ a.T, 0)
        z = np.maximum(h @ b.T, 0)
        q = np.maximum(z @ c.T, 0)
        y = q @ d.T
        if (step - 1) % 100 == 0:
            history.append([step - 1, relative(y, labels)])
        r = (y - labels) / TRAIN
        dq = (r @ d) * (q > 0)
        dr = (dq @ c) * (z > 0)
        dh = (dr @ b) * (h > 0)
        grad = np.stack((dh.T @ x, dr.T @ h, dq.T @ z, r.T @ q))
        m = .9 * m + .1 * grad
        v = .999 * v + .001 * grad**2
        lr = .006 * (.51 + .49 * np.cos(np.pi * step / STEPS))
        weights -= lr * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)
    history.append([STEPS, relative(forward(weights, x), labels)])
    return weights, task, dict(train=TRAIN, steps=STEPS, seed=seed, relative_error=history)


def api(weights, mode):
    """Integer vector inputs, with an explicit positive denominator.

    The exact API returns an integer vector and a common denominator for its
    output. It evaluates the real map of the stored binary64 coefficients.
    """
    if mode == "exact":
        layers = [_dyadic_layer(w) for w in weights]
        def query(numerator, denominator):
            x = np.asarray(numerator, dtype=object)
            for i, (w, exponent) in enumerate(layers):
                x = w @ x
                if i + 1 < len(layers):
                    x = np.maximum(x, 0)
                denominator <<= exponent
            return x.tolist(), denominator
    elif mode == "float64":
        def query(numerator, denominator):
            return forward(weights, np.asarray(numerator, dtype=float) / denominator).tolist(), 1
    else:
        raise ValueError(mode)
    return query


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    weights, task, data = train()
    np.savez(OUT / "teacher.npz", weights=weights, task=task)
    (OUT / "training.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print("Teacher training relative error", data["relative_error"][-1][1])
