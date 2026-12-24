"""Private training and external-response APIs for experiment 20."""
from pathlib import Path
import json

import numpy as np

from recursive_relu_teacher import api, forward, relative

OUT = Path("results/relu_20")
WIDTH, SEED, TRAIN, STEPS = 32, 20001, 4096, 1800


def train(seed=SEED):
    rng = np.random.default_rng(seed)

    def maps():
        return np.stack([np.linalg.qr(rng.standard_normal((WIDTH, WIDTH)))[0] for _ in range(5)])

    task = maps()
    x = rng.standard_normal((TRAIN, WIDTH))
    labels = forward(task, x)
    weights = maps()
    m = np.zeros_like(weights)
    v = np.zeros_like(weights)
    history = []
    for step in range(1, STEPS + 1):
        a, b, c, d, e = weights
        h = np.maximum(x @ a.T, 0)
        z = np.maximum(h @ b.T, 0)
        q = np.maximum(z @ c.T, 0)
        u = np.maximum(q @ d.T, 0)
        y = u @ e.T
        if (step - 1) % 100 == 0:
            history.append([step - 1, relative(y, labels)])
        r = (y - labels) / TRAIN
        du = (r @ e) * (u > 0)
        dq = (du @ d) * (q > 0)
        dr = (dq @ c) * (z > 0)
        dh = (dr @ b) * (h > 0)
        grad = np.stack((dh.T @ x, dr.T @ h, dq.T @ z, du.T @ q, r.T @ u))
        m = .9 * m + .1 * grad
        v = .999 * v + .001 * grad**2
        lr = .006 * (.51 + .49 * np.cos(np.pi * step / STEPS))
        weights -= lr * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)
    history.append([STEPS, relative(forward(weights, x), labels)])
    return weights, task, dict(train=TRAIN, steps=STEPS, seed=seed, relative_error=history)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    weights, task, data = train()
    np.savez(OUT / "teacher.npz", weights=weights, task=task)
    (OUT / "training.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print("Teacher training relative error", data["relative_error"][-1][1])
