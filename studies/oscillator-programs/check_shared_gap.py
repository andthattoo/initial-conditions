"""Descriptive split check for Experiment 25. Never update weights or select models."""
import argparse
import json

import torch

from evaluate_shared_g import (Lattice, OUT, RECIPE, TASKS, digest, original, path_for,
                               raw_g, shared_data, spatial_g)


def compare(labels, scores, test):
    counts = torch.bincount(labels, minlength=10).cpu()
    correct = torch.bincount(labels[scores.argmax(1) == labels], minlength=10).cpu()
    if not counts.all():
        raise ValueError("Missing validation class")
    val = correct.double()/counts
    held = torch.tensor(test["class_correct"], dtype=torch.float64)/torch.tensor(test["class_total"])
    return dict(validation_total=counts.tolist(), validation_correct=correct.tolist(),
                validation_pct=100*int(correct.sum())/len(labels), balanced_validation_pct=100*float(val.mean()),
                balanced_test_pct=100*float(held.mean()), classes_lower_on_test=int((val > held).sum()),
                class_drop_pp=((val-held)*100).tolist())


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Lattice(args.device)
    metrics = json.loads((OUT/"metrics.json").read_text())
    rows = []
    for task in TASKS:
        (_, _, x, y), _ = shared_data.training_split(task, args.device)
        images = spatial_g.prepare(x, RECIPE["arch"])
        for row in metrics["runs"]:
            if row["task"] != task:
                continue
            raw = raw_g(path_for(OUT, task, row["seed"]))
            if digest(raw) != row["gains_sha256"]:
                raise ValueError("Gains changed")
            result = compare(y, model.score(images, raw), row["replay"])
            rows.append(dict(task=task, seed=row["seed"], **result))
            print(task, row["seed"], result["validation_pct"],
                  round(result["balanced_validation_pct"], 3),
                  round(result["balanced_test_pct"], 3), result["classes_lower_on_test"])
    original.write(OUT/"split_check.json", rows)


if __name__ == "__main__":
    main()
