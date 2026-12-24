"""Descriptive gain-space geometry for Experiment 26. No examples are loaded."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np


TASKS = ("mnist", "fashion", "kmnist")
SEEDS = (24014, 25001, 25002)


def _initial(seed):
    """Recreate the original fresh spatial initialization with FP32 rounding."""
    z = np.random.default_rng(seed).standard_normal((10, 96)).astype(np.float32)
    return (z * np.float32(np.sqrt(2 / (32 * 96)))).astype("<f4")


def _load(root):
    root = Path(root)
    info = json.loads((root / "selection.json").read_text())
    bundle = (root / "programs.bin").read_bytes()
    if (info["programs_order"] != list(TASKS) or info["primary_seed"] != SEEDS[0]
            or len(bundle) != 3 * 3840 or sha256(bundle).hexdigest() != info["programs_sha256"]):
        raise ValueError("Unexpected primary programs or order")
    runs = {(r["task"], r["seed"]): r for r in info["runs"]}
    initial = np.stack([_initial(s) for s in SEEDS])
    arrays = {}
    hashes = {}
    for i, task in enumerate(TASKS):
        for j, seed in enumerate(SEEDS[:1] if i == 0 else SEEDS):
            folder = root / task / f"deskew_smooth_shift_sign_96_fresh_{seed}"
            raw = bundle[i*3840:(i+1)*3840] if j == 0 else (folder / "g.bin").read_bytes()
            digest = sha256(raw).hexdigest()
            if len(raw) != 3840 or digest != runs[task, seed]["gains_sha256"]:
                raise ValueError("Unexpected gain payload")
            if i:
                protocol = json.loads((folder / "protocol.json").read_text())
                if (protocol["task"] != task or protocol["seed"] != seed
                        or protocol["gains_sha256"] != digest
                        or protocol["initial_sha256"] != sha256(initial[j].tobytes()).hexdigest()):
                    raise ValueError("Inconsistent gain or initialization metadata")
            arrays[i, j] = np.frombuffer(raw, "<f4").reshape(10, 96)
            hashes[f"{task}_{seed}"] = digest
    primary = np.stack([arrays[i, 0] for i in range(3)])
    extras = np.stack([[arrays[i, j] for j in (1, 2)] for i in (1, 2)])
    return primary, extras, initial, hashes


def _divide(a, b):
    return np.divide(a, b, where=b != 0, out=np.full(np.shape(a), np.nan))


def _json(a):
    # Undefined zero-vector cosines are null, never evidence of orthogonality.
    return np.where(np.isfinite(a), a, None).tolist()


def _similarity(x, y):
    """All pairs of gain matrices. Row axis comes first in row_cosines."""
    nx, ny = np.linalg.norm(x, axis=2), np.linalg.norm(y, axis=2)
    norms = nx.T[:, :, None] * ny.T[:, None, :]
    products = np.einsum("ard,brd->rab", x, y)
    rows = _divide(products, norms).clip(-1, 1)
    raw = _divide(products.sum(0), np.outer(np.linalg.norm(nx, axis=1),
                                           np.linalg.norm(ny, axis=1))).clip(-1, 1)
    counts = (norms > 0).sum(0)
    normalized = _divide(np.nansum(rows, axis=0), counts)
    return raw, normalized, rows


def _energy(a):
    s = np.linalg.svd(a, compute_uv=False)
    power = s**2
    fractions = power / power.sum() if power.sum() else power
    ranks = {}
    for threshold in (90, 95, 99):
        rank = np.searchsorted(fractions.cumsum(), threshold/100) + 1 if s[0] else 0
        ranks[str(threshold)] = int(rank)
    return dict(shape=list(a.shape), singular_values=s.tolist(),
                energy_fractions=fractions.tolist(), energy_ranks=ranks)


def _geometry(a):
    raw, normalized, rows = _similarity(a, a)
    tasks = a.reshape(3, -1)
    delta = tasks - tasks[:1]
    energy = dict(task_stack=_energy(tasks),
                  centered_task_stack=_energy(delta - delta.mean(axis=0)),
                  stacked_rows=_energy(a.reshape(30, 96)),
                  by_task={t: _energy(matrix) for t, matrix in zip(TASKS, a)})
    return dict(cosine=_json(raw), row_normalized_cosine=_json(normalized),
                row_cosines=_json(rows), energy=energy)


def _residual(g, start):
    # Fit one coefficient through the origin per row, retaining any orthogonal part.
    denom = np.sum(start**2, axis=-1)
    if (denom == 0).any():
        raise ValueError("Initialization rows must have nonzero norm")
    alpha = np.sum(g * start, axis=-1) / denom
    residual = g - alpha[..., None] * start
    norms = np.linalg.norm(g, axis=-1)
    tiny = np.linalg.norm(residual, axis=-1) <= 64 * np.finfo(float).eps * norms
    residual[tiny] = 0
    return residual, alpha


def _initial_report(g, start, alpha):
    raw, normalized, rows = _similarity(g[None], start[None])
    projected = np.sum((alpha[:, None] * start)**2)
    return dict(cosine=_json(raw[0, 0]), row_normalized_cosine=_json(normalized[0, 0]),
                row_cosines=_json(rows[:, 0, 0]), coefficients=alpha.tolist(),
                projected_energy_fraction=_json(_divide(projected, np.sum(g**2))))


def _mean(values):
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else None


def _seed_control(groups):
    result = {}
    for i, j in combinations(range(3), 2):
        x, y = groups[i], groups[j]
        matched = np.eye(len(x), len(y), dtype=bool)
        raw, normalized, _ = _similarity(x, y)
        comparison = dict(matched_pairs=int(matched.sum()),
                          mismatched_pairs=int((~matched).sum()))
        for key, values in [("cosine", raw), ("row_normalized_cosine", normalized)]:
            comparison[key] = dict(values=_json(values), matched_mean=_mean(values[matched]),
                                   mismatched_mean=_mean(values[~matched]))
        result[f"{TASKS[i]}_{TASKS[j]}"] = comparison
    for i in (1, 2):
        raw, normalized, _ = _similarity(groups[i], groups[i])
        pairs = np.triu_indices(3, 1)
        result[f"{TASKS[i]}_repeats"] = dict(
            cosine=_json(raw[pairs]), row_normalized_cosine=_json(normalized[pairs]),
            mean_cosine=_mean(raw[pairs]), mean_row_normalized_cosine=_mean(normalized[pairs]))
    return result


def _permutation(x, y, rng, count):
    """Shuffle the second residual independently within each row."""
    flat = np.linalg.norm(x) * np.linalg.norm(y)
    norms = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    overlap = norms > 0
    if not overlap.any():
        return dict(cosine=None, row_normalized_cosine=None)
    scores = np.empty((2, count))
    for start in range(0, count, 128):
        n = min(count - start, 128)
        shuffled = rng.permuted(np.broadcast_to(y, (n, *y.shape)), axis=2)
        dot = np.einsum("nrd,rd->nr", shuffled, x)
        scores[0, start:start+n] = dot.sum(axis=1) / flat
        scores[1, start:start+n] = (dot[:, overlap] / norms[overlap]).mean(axis=1)
    raw, normalized, _ = _similarity(x[None], y[None])

    def summarize(observed, draws):
        return dict(observed=float(observed[0, 0]), mean=float(draws.mean()),
                    q025=float(np.quantile(draws, 0.025)), q975=float(np.quantile(draws, 0.975)))

    return dict(cosine=summarize(raw, scores[0]),
                row_normalized_cosine=summarize(normalized, scores[1]))


def analyze_matrices(primary, extras, initial, *, permutations=2048, seed=26001):
    """Primary (3,10,96), extras (2 tasks,2 additional seeds,10,96), initial by seed."""
    primary, extras, initial = [np.asarray(a, dtype=float) for a in (primary, extras, initial)]
    if (primary.shape != (3, 10, 96) or initial.shape != primary.shape
            or extras.shape != (2, 2, 10, 96)
            or not all(np.isfinite(a).all() for a in (primary, extras, initial))
            or not isinstance(permutations, int) or permutations < 1):
        raise ValueError("Expected finite gains, matching initializations and a positive draw count")
    groups = [primary[:1], *(np.concatenate((primary[i:i+1], extras[i-1])) for i in (1, 2))]
    residuals, reports = [], {}
    for task, group in zip(TASKS, groups):
        r, alpha = _residual(group, initial[:len(group)])
        residuals.append(r)
        reports[task] = {str(SEEDS[j]): _initial_report(g, initial[j], alpha[j])
                         for j, g in enumerate(group)}
    residual = np.stack([r[0] for r in residuals])
    rng = np.random.default_rng(seed)
    control = {f"{TASKS[i]}_{TASKS[j]}": _permutation(residual[i], residual[j], rng, permutations)
               for i, j in combinations(range(3), 2)}
    metadata = dict(
        tasks=list(TASKS), seeds=list(SEEDS), primary_seed=SEEDS[0],
        primary_shape=list(primary.shape), permutations=permutations, permutation_seed=seed,
        rows="The 10×3×3 row cosines follow the patch map, eight spatial maps and readout.",
        cosine="Flattened gains. Row-normalized cosine averages jointly nonzero row cosines.",
        residual="Subtract each row's least-squares projection onto its own initial vector.",
        seed_order="Cross-task rows and columns follow seeds above. MNIST has only the first seed. "
                   "Repeat pairs are (0,1), (0,2), (1,2) by seed index.",
        energy="Ranks retain 90%, 95% or 99% of squared singular values.",
        control="Permute columns of the second primary residual independently within each row.",
        limitations="Three primary tasks allow at most two centered task directions. "
                    "Seed pairs reuse runs. Permutation intervals describe shuffled gains only.")
    return dict(metadata=metadata, primary=dict(raw=_geometry(primary), residual=_geometry(residual)),
                initialization=reports, permutation_control=control,
                seed_control=dict(raw=_seed_control(groups), residual=_seed_control(residuals)))


def analyze(root=Path("results/shared_25"), *, permutations=2048, seed=26001):
    """Use only the stored gains, provenance metadata and reconstructed initializers."""
    primary, extras, initial, hashes = _load(root)
    result = analyze_matrices(primary, extras, initial, permutations=permutations, seed=seed)
    result["metadata"]["gains_sha256"] = hashes
    result["metadata"]["initial_sha256"] = {
        str(s): sha256(a.tobytes()).hexdigest() for s, a in zip(SEEDS, initial)}
    return result


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, allow_nan=False))
