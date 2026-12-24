"""Rebuild Experiment 24 models from the gains, evaluate and audit held-out results."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import fixed_basis
import predict_digit_g
import spatial_g
from train_g_only import DATA, DIGEST, OUT, basis_for, flat_forward, make_maps, splits


def restore(path, device):
    run = json.loads((path / "run.json").read_text())
    raw = (path / "g.bin").read_bytes()
    rank = run["rank"]
    if len(raw) != 4*10*rank or run["trained"] != 10*rank or 10*rank >= 1000:
        raise ValueError("Invalid gain budget or file length")
    g = np.frombuffer(raw, "<f4").copy().reshape(10, rank)
    u, v = basis_for(run["kind"], rank, run["arch"])
    if not np.all(np.isfinite(g)) or fixed_basis.digest(u, v) != run["basis_hash"]:
        raise ValueError("Bad gains or wrong basis")
    if run["name"] != path.name:
        raise ValueError("Wrong result directory")
    return run, [torch.tensor(t, device=device) for t in (g, u, v)]


def translated(x, dy, dx):
    y = F.pad(x, (1, 1, 1, 1))
    return y[:, :, 1+dy:29+dy, 1+dx:29+dx]


@torch.no_grad()
def views(x, arrays, arch, policy):
    """Average pre-softmax scores of one model. Neighbors use zero fill."""
    f = flat_forward(x.device) if arch == "flat" else spatial_g.forward_fn(arch, x.device)
    blocks = make_maps(*arrays)

    def infer(batch):
        return f(batch, blocks)

    if policy == "single":
        offsets = [(0, 0)]
    elif policy == "nine":
        offsets = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    else:
        raise ValueError(policy)
    return sum(torch.cat([infer(b) for b in (translated(x, i, j) if i or j else x).split(512)])
               for i, j in offsets) / len(offsets)


def metrics(scores, y):
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    correct = int((scores.argmax(1) == y).sum())
    return dict(correct=correct, total=len(y), loss=float(F.cross_entropy(scores, y)))


def validate(paths, data, device):
    raw, y = data
    rows = []
    for path in paths:
        run, arrays = restore(path, device)
        arch = run["arch"]
        x = spatial_g.prepare(raw, arch)
        for policy in (["single"] if arch == "flat" else ["single", "nine"]):
            result = metrics(views(x, arrays, arch, policy), y)
            if policy == "single":
                result["training_checkpoint_correct"] = run["validation_correct"]
            inherited = run["basis_values"] if run["kind"] == "learned" else 0
            row = dict(name=run["name"], arch=arch, kind=run["kind"], policy=policy,
                       gains=run["trained"], inherited=inherited,
                       sha256=sha256((path / "g.bin").read_bytes()).hexdigest(),
                       validation=result)
            rows.append(row)
            print(path.name, policy, "validation", result["correct"], flush=True)
    return rows


def select(rows, single=False):
    eligible = [r for r in rows if r["inherited"] == 0 and
                (not single or r["policy"] == "single")]
    return max(eligible, key=lambda r: (r["validation"]["correct"], -r["validation"]["loss"]))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Freeze selection then run official test")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--pattern", default="*")
    parser.add_argument("--root", type=Path, default=OUT)
    args = parser.parse_args()
    device = args.device
    # Use FP32 throughout independent evaluation, including cuDNN convolutions.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.test and args.pattern != "*":
        parser.error("Use a separate --root for test evaluation of a subset")
    paths = sorted(p.parent for p in args.root.glob(args.pattern+"/run.json"))
    rows = validate(paths, splits(device)[2:], device)
    if not args.test:
        return
    chosen = select(rows)
    single = select(rows, single=True)
    selection = dict(data_sha256=DIGEST, rows=rows,
                     winner=[chosen["name"], chosen["policy"]], single=single["name"])
    write(args.root / "selection.json", selection)
    with np.load(DATA, allow_pickle=False) as ds:
        pixels = torch.tensor(ds["x_test"], device=device)
        x = pixels.float()[:, None]/256.
        y = torch.tensor(ds["y_test"], device=device, dtype=torch.long)
    for row in rows:
        path = args.root / row["name"]
        run, arrays = restore(path, device)
        if sha256((path / "g.bin").read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("G changed after selection")
        arch, policy = row["arch"], row["policy"]
        images = spatial_g.prepare(x, arch)
        scores = views(images, arrays, arch, policy)
        row["test"] = metrics(scores, y)
        if row is chosen or row is single or arch == "flat":
            if arch == "flat":
                ref = torch.tensor(fixed_basis.predict(x.flatten(1).cpu().numpy(),
                                   *[a.cpu().numpy() for a in arrays]), device=device)
            else:
                ref = predict_digit_g.predict(pixels, (path / "g.bin").read_bytes(),
                                              arch=arch, kind=row["kind"], device=device,
                                              views=1 if policy == "single" else 9)
            row["replay"] = dict(**metrics(ref, y), max_diff=float((scores-ref).abs().max()),
                                 decision_changes=int((scores.argmax(1) != ref.argmax(1)).sum()))
        print(path.name, policy, "test", row["test"]["correct"], flush=True)
    write(args.root / "metrics.json", selection)
    if any(row.get("replay", {}).get("decision_changes") for row in rows):
        raise RuntimeError("Independent replay changed predictions. See metrics.json")


if __name__ == "__main__":
    main()
