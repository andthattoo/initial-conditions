"""Evaluate compression of the three fixed Experiment 25 programs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import evaluate_shared_g as bench
import gain_codec as codec
import gain_geometry
import lossless_gain
from replay_shared_g import replay
import shared_data
import spatial_g
import switch_g
from tie_gains import ARCH, OUT, SOURCE_SHA, datasets, digest, mask_for, project, source
from train_shared_g import UV


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def restore(blob):
    if blob.startswith(codec.MAGIC):
        return codec.decode(blob)
    return lossless_gain.unpack(blob)


def candidates(g):
    yield "exact", lossless_gain.pack(g.tobytes()), dict(family="lossless")
    yield "fp16", codec.encode(g, codec.FLOAT, 16), dict(family="float", bits=16)
    for k in (1, 2):
        yield (f"rank{k}", codec.encode(g, codec.RANK, 32, rank=k),
               dict(family="task_svd", rank=k, factors=k*963))
    for mode, label, widths in [(codec.LINEAR, "row", range(4, 21)),
                                (codec.PREDICT, "seed", range(5, 19)),
                                (codec.BOOK, "joint", range(4, 11)),
                                (codec.SEPARATE, "separate", range(4, 10))]:
        for bits in widths:
            blob = codec.encode(g, mode, bits)
            yield label+str(bits), blob, dict(family=label, bits=bits)


def refits(root, g, original):
    for path in sorted((root/"fits").glob("*/run.json")):
        fit = json.loads(path.read_text())
        if fit["source_sha256"] != SOURCE_SHA or fit["basis_sha256"] != UV:
            raise ValueError(f"Incorrect source in {path}")
        n = fit["count"]
        mask = mask_for(g, n, fit["random_mask"])
        params, indices = project(g, mask)
        if len(params) != fit["free"]:
            raise ValueError("Parameter count mismatch")
        if n:
            untrained = params[indices]
            yield (path.parent.name+"_projection", codec.encode(untrained, codec.FLOAT, 32, mask),
                   dict(family="projection", shared=n, free=len(params)))
        # Retain the best nonzero checkpoint by worst validation change across tasks.
        def order(row):
            delta = [v-b for v, b in zip(row["correct"], original)]
            return min(delta), sum(delta), -sum(row["loss"])
        best = max((a for a in fit["history"] if a["step"]), key=order)
        adapted = np.fromfile(path.parent/f"step{best['step']}.bin", "<f4").reshape(codec.SHAPE)
        for bits in (32, 16, 12, 10, 9, 8, 7, 6):
            mode = codec.FLOAT if bits >= 16 else codec.LINEAR
            blob = codec.encode(adapted, mode, bits, mask)
            info = dict(family="refit", step=best["step"], shared=n, free=len(params), bits=bits)
            yield path.parent.name+"_"+str(bits), blob, info


def batches(device, test):
    if test:
        for task in switch_g.TASKS:
            pixels, y, _ = bench.test_data(task, device)
            yield pixels, spatial_g.prepare(pixels.float()[:, None]/256., ARCH), y
    else:
        for _, _, images, y in datasets(device):
            yield None, images, y


def infer(net, data, raw):
    if len(raw) != 11520:
        raise ValueError("Expected three matrices")
    return [net.score(images, switch_g.gains(raw, task))
            for task, (_, images, _) in zip(switch_g.TASKS, data, strict=True)]


def compare(scores, base, data):
    correct, changes, errors = [], [], []
    for s, b, (_, _, y) in zip(scores, base, data, strict=True):
        if not torch.isfinite(s).all():
            raise ValueError("Invalid scores")
        correct.append(int((s.argmax(1) == y).sum()))
        changes.append(int((s.argmax(1) != b.argmax(1)).sum()))
        errors.append(float((s-b).norm()/b.norm()))
    return dict(correct=correct, changes=changes, relative_logit_l2=errors)


def select(rows, baseline):
    """Select by validation only. The per-task no-loss rule forbids offsetting losses."""
    def smallest(pool):
        return min(pool, key=lambda a: (a["bytes"], sum(a["validation"]["changes"]), a["name"]))["name"]
    faithful = [r for r in rows if sum(r["validation"]["changes"]) == 0]
    no_drop = [r for r in rows if all(a >= b for a, b in
                                    zip(r["validation"]["correct"], baseline, strict=True))]
    direct = [r for r in no_drop if r["family"] not in ("projection", "refit")]
    return dict(decision=smallest(faithful), accuracy=smallest(no_drop), direct=smallest(direct))


def validate(root, device):
    g = source()
    net = bench.Lattice(device)
    data = list(batches(device, False))
    baseline = infer(net, data, g.tobytes())
    correct = compare(baseline, baseline, data)["correct"]
    path = root/"archives"
    path.mkdir(parents=True, exist_ok=True)
    write(root/"geometry.json", gain_geometry.analyze())
    exact = lossless_gain.pack(g.tobytes())
    separate = [len(lossless_gain.pack(a.tobytes())) for a in g]
    if restore(exact) != g.tobytes():
        raise ValueError("Lossless replay failed")
    print("Validation source", correct, "exact bytes", len(exact), "separate", separate, flush=True)
    rows = []
    for name, blob, details in [*candidates(g), *refits(root, g, correct)]:
        file = path/(name+".bin")
        file.write_bytes(blob)
        raw = restore(file.read_bytes())
        decoded = np.frombuffer(raw, "<f4").reshape(codec.SHAPE)
        result = compare(infer(net, data, raw), baseline, data)
        err = float(np.linalg.norm(decoded-g)/np.linalg.norm(g))
        rows.append(dict(name=name, **details, bytes=len(blob), sha256=digest(blob),
                         relative_gain_l2=err, validation=result))
        if details.get("bits", 32) in (32, 8, 12, 16) or sum(result["changes"]) == 0:
            print(name, len(blob), result["correct"], result["changes"], flush=True)
    selection = select(rows, correct)
    print("Frozen choices", selection, flush=True)
    write(root/"selection.json", dict(source_sha256=SOURCE_SHA, basis_sha256=UV,
                                     tasks=switch_g.TASKS, source_validation=correct,
                                     exact_separate_bytes=separate, selection=selection, rows=rows))


def test(root, device):
    plan = json.loads((root/"selection.json").read_text())
    if (plan["source_sha256"] != SOURCE_SHA or plan["basis_sha256"] != UV or
            select(plan["rows"], plan["source_validation"]) != plan["selection"]):
        raise ValueError("Changed validation plan")
    net = bench.Lattice(device)
    data = list(batches(device, True))
    base = infer(net, data, source().tobytes())
    correct = compare(base, base, data)["correct"]
    if correct != [9914, 8616, 8716]:
        raise ValueError(f"Experiment 25 could not be replicated: {correct}")
    plan["source_test"] = correct
    verify = set(plan["selection"].values()) | {"exact", "row12", "row16", "row18", "row20", "fp16"}
    print("Test source", correct, flush=True)
    for row in plan["rows"]:
        key = row["name"]
        blob = (root/"archives"/(key+".bin")).read_bytes()
        if digest(blob) != row["sha256"] or len(blob) != row["bytes"]:
            raise ValueError("Changed candidate")
        raw = restore(blob)
        scores = infer(net, data, raw)
        row["test"] = compare(scores, base, data)
        if key in verify:
            checks = [replay(pixels, y, switch_g.gains(raw, task), s, device)
                      for (pixels, _, y), task, s in zip(data, switch_g.TASKS, scores, strict=True)]
            row["replay"] = [dict(decision_changes=r["decision_changes"], max_diff=r["max_diff"])
                             for r in checks]
            print(key, row["bytes"], row["test"]["correct"], row["test"]["changes"], flush=True)
    write(root/"metrics.json", plan)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--test", action="store_true", help="Score an existing frozen selection")
    args = cli.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        (test if args.test else validate)(args.root, args.device)
