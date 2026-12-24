"""Freeze Experiment 25 programs before scoring the official test sets."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

import evaluate_g_only as original
import fixed_basis
from replay_shared_g import replay
import shared_data
import spatial_g
import switch_g
from train_g_only import DATA, DIGEST, make_maps
from train_shared_g import (OUT, RECIPE, SEEDS, TASKS, UV, check_run, digest, initialize,
                            name, reference)


def raw_g(path):
    payload = (path/"g.bin").read_bytes()
    if len(payload) != switch_g.SIZE or not np.isfinite(np.frombuffer(payload, "<f4")).all():
        raise ValueError(f"Bad gains in {path}")
    return payload


def path_for(root, task, seed):
    if task == "mnist" and seed == SEEDS[0]:
        return reference()
    if task not in TASKS or seed not in SEEDS:
        raise ValueError("Unexpected task or seed")
    return root/task/name(seed)


def validate_protocol(path, task, seed, hashes):
    run = json.loads((path/"run.json").read_text())
    check_run(run, seed)
    raw = raw_g(path)
    if task != "mnist":
        metadata = json.loads((path/"protocol.json").read_text())
        wanted = dict(task=task, seed=seed, initial_sha256=digest(initialize(seed)),
                      gains_sha256=digest(raw), reference=name(SEEDS[0]),
                      train_curve_sha256=digest((path/"run.json").read_bytes()),
                      train_archives=hashes)
        if metadata != wanted:
            raise ValueError(f"Protocol mismatch in {path}")
    return dict(task=task, seed=seed, primary=seed == SEEDS[0],
                selected_step=run["selected_step"], gains_sha256=digest(raw),
                validation_correct=run["validation_correct"])


def frozen_manifest(root):
    # No test arrays are read in this function.
    rows = [validate_protocol(reference(), "mnist", SEEDS[0], None)]
    for task in TASKS:
        hashes = {shared_data.FILES[i]: digest(shared_data.archive(task, i)) for i in [0, 1]}
        for seed in SEEDS:
            rows.append(validate_protocol(path_for(root, task, seed), task, seed, hashes))
    if len({r["gains_sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate models")
    packed = b"".join(raw_g(path_for(root, key, SEEDS[0])) for key in switch_g.TASKS)
    for row in rows:
        if row["primary"] and digest(switch_g.gains(packed, row["task"])) != row["gains_sha256"]:
            raise ValueError("Program order mismatch")
    manifest = dict(recipe=RECIPE, primary_seed=SEEDS[0], views=1, runs=rows,
                    programs_order=switch_g.TASKS, programs_sha256=digest(packed),
                    programs_bytes=len(packed))
    original.write(root/"selection.json", manifest)
    (root/"programs.bin").write_bytes(packed)
    return manifest


def test_data(task, device):
    if task != "mnist":
        return shared_data.load(task, test=True, device=device)
    if digest(DATA.read_bytes()) != DIGEST:
        raise ValueError("MNIST checksum mismatch")
    with np.load(DATA, allow_pickle=False) as ds:
        return (torch.tensor(ds["x_test"], device=device),
                torch.tensor(ds["y_test"], dtype=torch.long, device=device),
                {DATA.name: DIGEST})


class Lattice:
    """One graph and one pair of factors for all tasks."""
    def __init__(self, device):
        u, v = spatial_g.basis(RECIPE["kind"], RECIPE["rank"], RECIPE["arch"])
        if fixed_basis.digest(u, v) != UV:
            raise ValueError("Changed basis")
        self.u, self.v = [torch.tensor(t, device=device) for t in (u, v)]
        self.forward = spatial_g.forward_fn(RECIPE["arch"], device)

    @torch.no_grad()
    def score(self, images, payload):
        g = torch.tensor(np.frombuffer(payload, "<f4").copy(), device=self.u.device)
        weights = make_maps(g.reshape(10, 96), self.u, self.v)
        return torch.cat([self.forward(batch, weights) for batch in images.split(512)])


def summarize(rows, task):
    scores = [r["single"]["correct"] / 100 for r in rows if r["task"] == task]
    return dict(n=len(scores), mean_pct=mean(scores), sd_pp=stdev(scores) if len(scores) > 1 else None)


@torch.no_grad()
def evaluate(root, device):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    lattice = Lattice(device)
    manifest = frozen_manifest(root)
    packed = (root/"programs.bin").read_bytes()
    if digest(packed) != manifest["programs_sha256"]:
        raise ValueError("Changed gain bundle")
    test_hashes = {}
    results = []
    for task in switch_g.TASKS:
        pixels, y, test_hashes[task] = test_data(task, device)
        if len(y) != 10000:
            raise ValueError("Unexpected test length")
        images = spatial_g.prepare(pixels.float()[:, None]/256., RECIPE["arch"])
        for row in manifest["runs"]:
            if row["task"] != task:
                continue
            seed = row["seed"]
            payload = (switch_g.gains(packed, task) if row["primary"] else
                       raw_g(path_for(root, task, seed)))
            if digest(payload) != row["gains_sha256"]:
                raise ValueError("Changed gains after selection")
            scores = lattice.score(images, payload)
            result = dict(row, single=original.metrics(scores, y),
                          replay=replay(pixels, y, payload, scores, device))
            if row["primary"]:
                g = torch.tensor(np.frombuffer(payload, "<f4").copy(), device=device).view(10, 96)
                nine = original.views(images, (g, lattice.u, lattice.v), RECIPE["arch"], "nine")
                result["nine"] = original.metrics(nine, y)
            print(task, seed, "single", result["single"]["correct"], "nine",
                  result.get("nine", {}).get("correct"), "replay changes",
                  result["replay"]["decision_changes"], flush=True)
            results.append(result)
    if fixed_basis.digest(lattice.u.cpu().numpy(), lattice.v.cpu().numpy()) != UV:
        raise ValueError("Basis changed during inference")
    report = dict(recipe=RECIPE, programs_sha256=manifest["programs_sha256"],
                  labels=switch_g.LABELS, test_archives=test_hashes,
                  summary={key: summarize(results, key) for key in switch_g.TASKS}, runs=results)
    original.write(root/"metrics.json", report)
    if any(row["replay"]["decision_changes"] for row in results):
        raise RuntimeError("Independent decoder disagreed. See metrics.json")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = cli.parse_args()
    print(evaluate(args.root, args.device)["summary"])
