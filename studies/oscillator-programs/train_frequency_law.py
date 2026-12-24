"""Experiment 23. Generate every interaction from one shared bank of separable modes."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch

from fit_frequency_law import augmented, fit, solve_modes
from frequency_law import maps, pack, predict, unpack
from frequency_targets import (N, ORDER, OUT, REFERENCE, SOURCE, baseline, data,
                               frequency_blocks, targets)
from mnist_lattice import ExactProgram
from mnist_teacher import load_data
from packed_mnist import cosine, predict as reference_run

RANKS = (16, 24, 32, 48, 64, 80, 96, 112, 128)
LIMIT = 200
STAGES = ("Direct", "Regularized", "Distilled", "Augmented")


def select(records):
    """Deployment rule fixed before testing. No labels or test statistics used."""
    aug = [r for r in records if r["stage"] == "Augmented"]
    feasible = [r for r in aug if r["val_disagreements"] <= LIMIT]

    def closest(rows):
        return min(rows, key=lambda r: (r["val_disagreements"], r["val_relative"], r["bytes"]))

    selected = min(feasible, key=lambda r: (r["bytes"], r["val_disagreements"])) if feasible else closest(aug)
    return {"selected.flw": selected["name"],
            "faithful.flw": closest(records)["name"], "augmented.flw": closest(aug)["name"]}


def normalized_error(a, b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def run(device):
    start = perf_counter()
    OUT.mkdir(exist_ok=True, parents=True)
    raw, z, y, refit, original, validation = data()
    target = baseline()
    vx = validation / 256.
    reference_val = reference_run(REFERENCE.read_bytes(), vx)
    val_num, val_den = ExactProgram.load(SOURCE / "exact_ring.json").test_batch(validation)
    val_scores = np.asarray(val_num/(val_den*256), dtype=np.float64)
    val_label = val_num.argmax(1)
    vz = cosine(vx)[:, ORDER]
    ax, ay = augmented(raw, z, y, original, ORDER, device)
    rows, payloads = [], {}

    def record(stage, rank, factors, bits):
        payload = pack(*factors, bits)
        name = f"{stage} / {rank} terms / {bits}b"
        payloads[name] = payload
        generated = maps(*unpack(payload))
        scores = targets(vz, generated)[:, -10:]
        row = dict(name=name, stage=stage, rank=rank, bits=bits,
                   scalars=74*rank, scale_count=3*rank if bits < 16 else 0,
                   bytes=len(payload), val_relative=normalized_error(scores, val_scores),
                   val_disagreements=int(np.sum(scores.argmax(1) != val_label)),
                   val_reference_changes=int(np.sum(scores.argmax(1) != reference_val.argmax(1))),
                   relative_to_regularized=normalized_error(frequency_blocks(generated), refit),
                   relative_to_original_blocks=normalized_error(frequency_blocks(generated), target))
        rows.append(row)

    for rank in RANKS:
        direct = solve_modes(target, rank, 23001)
        initial = solve_modes(refit, rank, 23001)
        record("Direct", rank, direct, 16)
        record("Regularized", rank, initial, 16)
        clean = fit(initial, z, y, 23002, steps=7000, device=device)
        invariant = fit(clean, ax, ay, 23004, steps=9000, device=device, invariant=N)
        for bits in (16, 12, 10):
            record("Distilled", rank, clean, bits)
            record("Augmented", rank, invariant, bits)
        print("Rank", rank, "validation changes", [r["val_disagreements"] for r in rows[-8:]],
              "seconds", round(perf_counter()-start, 1), flush=True)

    artifacts = select(rows)
    selected = artifacts["selected.flw"]
    for filename, name in artifacts.items():
        (OUT / filename).write_bytes(payloads[name])
    # Preserve the sweep to allow verification without repeating floating-point training.
    for index, row in enumerate(rows):
        (OUT / f"law_{index:02}.flw").write_bytes(payloads[row["name"]])
        row["file"] = f"law_{index:02}.flw"
    (OUT / "selection.json").write_text(json.dumps(artifacts, indent=2) + "\n")
    g, u, v = unpack(payloads[selected])
    np.savez(OUT / "illustration.npz", g=g, u=u, v=v, target=refit)
    print("Frozen", artifacts, flush=True)

    _, _, test, labels = load_data()
    x = test/256.
    with np.load(SOURCE / "test_predictions.npz", allow_pickle=False) as pack_ref:
        ref, teacher = pack_ref["teacher_logits"], pack_ref["teacher"]
        np.testing.assert_array_equal(labels, pack_ref["labels"])
    ref_scores = reference_run(REFERENCE.read_bytes(), x)
    ref_pred = ref_scores.argmax(1)
    for row in rows:
        scores = predict((OUT / row["file"]).read_bytes(), x)
        pred = scores.argmax(1)
        row.update(accuracy=float(np.mean(pred == labels)),
                   disagreements=int(np.sum(pred != teacher)),
                   reference_changes=int(np.sum(pred != ref_pred)),
                   relative=normalized_error(scores, ref),
                   reference_relative=normalized_error(scores, ref_scores),
                   corrected=int(np.sum((teacher != labels) & (pred == labels))),
                   introduced=int(np.sum((teacher == labels) & (pred != labels))))
        if row["name"] in artifacts.values():
            print(row, flush=True)
    report = dict(samples=len(labels), train=N, validation=len(validation),
                  selected=selected, artifacts=artifacts, rows=rows,
                  teacher_accuracy=float(np.mean(teacher == labels)),
                  reference_accuracy=float(np.mean(ref_pred == labels)),
                  reference_changes=int(np.sum(ref_pred != teacher)),
                  reference_relative=normalized_error(ref_scores, ref),
                  reference_bytes=REFERENCE.stat().st_size,
                  reference_scalars=9536, validation_limit=LIMIT,
                  device=str(device), torch=torch.__version__, ranks=list(RANKS),
                  selection="Smallest augmented program with at most 200 validation changes",
                  figure_target="Regularized preactivation refit, with all downstream maps unchanged")
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Evaluated", len(rows), "programs in", round(perf_counter()-start, 1), "seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        choices=("cpu", "cuda"))
    run(parser.parse_args().device)
