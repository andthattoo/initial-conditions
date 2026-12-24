"""Experiment 25. Change only the 960 gains of the MNIST spatial classifier."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

import fixed_basis
import shared_data
import train_g_only as original

BASE = Path("results/mnist_24")
OUT = Path("results/shared_25")
TASKS = ("fashion", "kmnist")
SEEDS = (24014, 25001, 25002)
UV = "05f08c9a2e778e95d5ed9e53176f5bc2f34a7d824dfa61a869feef48c947894f"
REFERENCE_G = "610440eb64d90e5435b312b0feb006b27b1b0b766369bb1650c693f2dc2635bd"
RECIPE = dict(arch="deskew_smooth_shift", kind="sign", rank=96, init="fresh",
              steps=17500, batch=192, lr=.039, augmentation=.75, warp=.5,
              warmup_steps=5, train=50000, validation=10000, trained=960,
              basis_values=6144, basis_hash=UV)


def name(seed):
    return f"deskew_smooth_shift_sign_96_fresh_{seed}"


def check_run(run, seed):
    for k, expected in dict(RECIPE, seed=seed, name=name(seed)).items():
        if run.get(k) != expected:
            raise ValueError(f"{k} differs from the reference protocol")
    best = max(run["history"], key=lambda a: (a["correct"], -a["loss"]))
    if best["step"] != run["selected_step"] or best["correct"] != run["validation_correct"]:
        raise ValueError("Invalid checkpoint selection")


def digest(payload):
    return sha256(payload).hexdigest()


def reference():
    key = json.loads((BASE/"selection.json").read_text())["single"]
    if key != name(SEEDS[0]):
        raise ValueError("Different MNIST single-view selection")
    path = BASE/key
    check_run(json.loads((path/"run.json").read_text()), SEEDS[0])
    if digest((path/"g.bin").read_bytes()) != REFERENCE_G:
        raise ValueError("MNIST gains changed")
    return path


def initialize(seed):
    g, scale, u, v = original.setup(RECIPE["kind"], 96, "fresh", seed, RECIPE["arch"])
    if fixed_basis.digest(u, v) != UV:
        raise ValueError("Unexpected fixed patterns")
    return (g*scale).astype("<f4").tobytes()


def fit(data, task, seed, root=OUT):
    if task not in TASKS:
        raise ValueError(task)
    ref = reference()
    r = RECIPE
    start = initialize(seed)
    print("Training", task, seed, flush=True)
    run = original.train(data, r["arch"], r["kind"], r["rank"], r["init"], seed,
                         r["steps"], r["batch"], r["lr"], r["augmentation"],
                         r["warp"], folder=root/task)
    check_run(run, seed)
    raw = (root/task/name(seed)/"g.bin").read_bytes()
    if len(raw) != 3840 or raw in (start, (ref/"g.bin").read_bytes()):
        raise ValueError("Expected a newly trained 960-gain matrix")
    return dict(seed=seed, task=task, initial_sha256=digest(start), gains_sha256=digest(raw),
                reference=ref.name, train_curve_sha256=digest((root/task/name(seed)/"run.json").read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    for seed in args.seeds:
        for task in args.tasks:
            data, hashes = shared_data.training_split(task, args.device)
            metadata = fit(data, task, seed, args.out)
            metadata["train_archives"] = hashes
            path = args.out/task/name(seed)/"protocol.json"
            path.write_text(json.dumps(metadata, indent=2)+"\n")
            del data


if __name__ == "__main__":
    main()
