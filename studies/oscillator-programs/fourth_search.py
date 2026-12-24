"""Choose further inputs using only the prefix inferred from the transcript."""
import numpy as np

from adaptive_discover import concentrated
from recursive_relu_scan import interior_point, chord, sparse_targets
from deep_relu_scan import normalize
from fourth_scan import bits


def optimize(b, c, initial, score, steps=220):
    """Reward a linear combination of third gates on the nonnegative unit sphere."""
    h = initial.copy()
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    for k in range(steps):
        z = h @ b.T
        v = np.maximum(z, 0) @ c.T
        grad = (((v > 0) * score) @ c * (z > 0)) @ b
        grad -= np.sum(grad * h, axis=1, keepdims=True) * h
        h = np.maximum(h + (.1 / (1 + k*.15)) * grad /
                       np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-12), .00001)
        h /= np.linalg.norm(h, axis=1, keepdims=True)
    return h


def pulses(b, c, rng, stage):
    """Form approximate third-axis pulses, one multi-start search per axis."""
    n = len(b)
    starts = sparse_targets(b) if stage == 0 else np.asarray(list(concentrated(b, rng, stage)))
    starts = np.vstack((starts, rng.exponential(size=(n, n))**2))
    w = np.repeat(-np.exp(rng.uniform(-2, 1, (n, n))), len(starts), axis=0)
    if stage == 0:
        w[:] = -.25
    ii = np.arange(len(w)), np.repeat(np.arange(n), len(starts))
    w[ii] = 1.
    h = np.tile(starts, (n, 1))
    # Initial search also rewards motion towards a currently closed target.
    for k in range(35):
        z = h @ b.T
        v = np.maximum(z, 0) @ c.T
        mask = v > 0
        mask[ii] = True
        grad = ((mask * w) @ c * (z > 0)) @ b
        h = np.maximum(h + .025 * grad / (1 + k*.1), .00001)
        h /= np.linalg.norm(h, axis=1, keepdims=True)
    h = optimize(b, c, h, w)
    v = np.maximum(np.maximum(h @ b.T, 0) @ c.T, 0)
    value = np.sum(v * w, axis=1)
    idx = np.argsort(-value.reshape(n, -1), axis=1)
    return h.reshape(n, -1, n)[np.arange(n)[:, None], idx[:, :5]].reshape(-1, n)


def output_search(query, a, g, c, rays, rounds=5):
    ia = np.linalg.inv(a.astype(float))
    b = g.astype(float) @ ia
    n = len(b)
    rng = np.random.default_rng(20005)
    samples, stats = [], []
    for stage in range(rounds):
        points = pulses(b, c, rng, stage)
        x = np.stack([interior_point(ia, h) for h in points])
        y = np.stack([query(p) for p in x])
        samples.extend(zip(x, y))
        y = y.astype(float) / float(query.scale)
        for k in range(8):
            e = np.stack(list(rays), axis=1).astype(float)
            dist = np.linalg.norm(y - (y @ np.linalg.pinv(e).T) @ e.T, axis=1)
            if k == 0:
                peak = float(dist.max())
            if dist.max() < 1e-9:
                break
            j = dist.argmax()
            for event in chord(query, x[j], x[dist.argmin()], 10):
                if bits(event[-1]) < 90:
                    rays[tuple(normalize(event[-1], True))] = event
            y[j] = 0.
        stats.append(dict(stage=stage, peak=peak, rays=len(rays), queries=query.count))
        print(stats[-1], flush=True)
        if len(rays) == n:
            break
    return samples, stats
