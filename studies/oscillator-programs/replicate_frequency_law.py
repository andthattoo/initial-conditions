"""Fixed configurations across seeds and a follow-up test of positive layer rescaling."""
import json

import numpy as np
import torch

from fit_frequency_law import augmented, fit, solve_modes
from frequency_law import pack, predict, unpack
from frequency_targets import N, ORDER, OUT, SOURCE, data
from mnist_teacher import load_data


def balance(g, u, v):
    """Make stage RMS mixing amplitudes equal, leaving the full map unchanged."""
    rms = np.sqrt(np.array([np.mean(g[:6]**2), *(np.mean(row**2) for row in g[6:])]))
    if (rms <= 0).any():
        raise ValueError("Degenerate law")
    gain = np.exp(np.mean(np.log(rms))) / rms
    # Six bands share a single preactivation so their gain counts once.
    return g * np.repeat(gain, [6, 1, 1, 1, 1])[:, None], u, v


def recheck(device):
    report = json.loads((OUT / "metrics.json").read_text())
    folder = OUT / "replicas"
    folder.mkdir(exist_ok=True, parents=True)
    raw, z, y, refit, original, _ = data()
    _, _, test, labels = load_data()
    x = test/256.
    with np.load(SOURCE / "test_predictions.npz") as a:
        teacher = a["teacher"]
        ref = a["teacher_logits"]
    rows = []
    for trial in range(5):
        seed = 23000+10*trial
        if trial:
            ax, ay = augmented(raw, z, y, original, ORDER, device, seed=seed+3)
        for rank, bits in ((96, 12), (80, 16)):
            if trial:
                initial = solve_modes(refit, rank, seed+1)
                clean = fit(initial, z, y, seed+2, steps=7000, device=device)
                factors = fit(clean, ax, ay, seed+4, steps=9000, device=device, invariant=N)
                base = pack(*factors, bits)
                half = pack(*factors, 16)
            else:
                def saved(b):
                    r = next(r for r in report["rows"] if r["stage"] == "Augmented"
                             and r["rank"] == rank and r["bits"] == b)
                    return (OUT / r["file"]).read_bytes()
                base, half = saved(bits), saved(16)
            f = unpack(half)
            for mode, payload in (("primary", base), ("plain10", pack(*f, 10)),
                                  ("balanced10", pack(*balance(*f), 10))):
                path = folder / f"r{rank}_{trial}_{mode}.flw"
                path.write_bytes(payload)
                scores = predict(path.read_bytes(), x)
                pred = scores.argmax(1)
                rows.append(dict(file=path.name, trial=trial, seed=seed, mode=mode,
                                 rank=rank, bits=bits if mode == "primary" else 10,
                                 bytes=len(payload), accuracy=float(np.mean(pred == labels)),
                                 changes=int(np.sum(pred != teacher)),
                                 relative=float(np.linalg.norm(scores-ref)/np.linalg.norm(ref))))
            print(trial, rank, [r["accuracy"] for r in rows[-3:]], flush=True)
        if trial:
            del ax, ay
    summaries = []
    for rank in (96, 80):
        for mode in ("primary", "plain10", "balanced10"):
            group = [r for r in rows if r["rank"] == rank and r["mode"] == mode]
            acc = np.array([r["accuracy"] for r in group])
            summary = dict(rank=rank, mode=mode, bytes=group[0]["bytes"], bits=group[0]["bits"],
                           mean=float(acc.mean()), std=float(acc.std(ddof=1)),
                           worst=float(acc.min()), best=float(acc.max()),
                           teacher_or_better=int(np.sum(acc >= report["teacher_accuracy"])),
                           reference_or_better=int(np.sum(acc >= report["reference_accuracy"])),
                           mean_changes=float(np.mean([r["changes"] for r in group])))
            summaries.append(summary)
            print(summary, flush=True)
    (OUT / "replication.json").write_text(json.dumps(
        dict(summaries=summaries, rows=rows), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    recheck("cuda" if torch.cuda.is_available() else "cpu")
