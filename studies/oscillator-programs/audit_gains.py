"""Audit deployed gain archives against the reference on all three single-view test sets."""
import json
from pathlib import Path

import numpy as np
import torch

from compress_gains import batches, write
from evaluate_shared_g import Lattice
from run_compressed_g import expand
from switch_g import predict, TASKS, gains
from tie_gains import OUT, ARCH, SOURCE_SHA, digest, source
from spatial_g import basis


def pattern_ranks():
    u, v = basis("sign", 96, ARCH)
    modes = dict(patch=(u, v[:25]), hidden=(u, v), readout=(u[:10], v),
                 class_differences=(u[1:10]-u[:1], v))
    ranks = {}
    for key, (a, b) in modes.items():
        atoms = np.einsum("ir,jr->ijr", a, b).reshape(-1, 96).astype(float)
        s = np.linalg.svd(atoms, compute_uv=False)
        ranks[key] = dict(rank=int((s > 1e-8).sum()), minimum=float(s[-1]), maximum=float(s[0]))
    return ranks


def book_audit(blob):
    # For 8-bit codes the body is directly addressable as one table and three byte arrays.
    levels = np.frombuffer(blob, "<f2", count=256, offset=8)
    indices = np.frombuffer(blob, np.uint8, count=2880, offset=520).reshape(3, 960)
    if levels[indices].astype("<f4").tobytes() != expand(blob):
        raise ValueError("Inconsistent lookup")
    usage = (np.stack([np.bincount(task, minlength=256) for task in indices]) > 0).sum(axis=0)
    return dict(unique_values=int(np.unique(levels).size), levels_used_by_n=np.bincount(usage, minlength=4).tolist(),
                on_all_tasks=int((usage == 3).sum()), indices_at_common_levels=int((usage[indices] == 3).sum()),
                same_index_same_coordinate=int((indices == indices[0]).all(axis=0).sum()))


@torch.no_grad()
def audit(root, device):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    results = json.loads((root/"metrics.json").read_text())
    selected = set(results["selection"].values()) | {"exact", "row9", "row12", "row18", "seed16", "separate8"}
    original = source().tobytes()
    if digest(original) != SOURCE_SHA:
        raise ValueError("Wrong baseline")
    model = Lattice(device)
    data = list(batches(device, True))
    report = dict(ranks=pattern_ranks(), archives={})
    baseline = [model.score(x, gains(original, task)).argmax(1) for task, (_, x, _) in zip(TASKS, data)]
    for row in results["rows"]:
        key = row["name"]
        if key not in selected:
            continue
        blob = (root/"archives"/(key+".bin")).read_bytes()
        if digest(blob) != row["sha256"]:
            raise ValueError("Archive changed")
        raw = expand(blob)
        if key == "exact" and raw != original:
            raise ValueError("Lossless mismatch")
        if key == "joint8":
            report["shared_table"] = book_audit(blob)
        checks = []
        for i, (task, (pixels, x, y), before) in enumerate(zip(TASKS, data, baseline)):
            after = predict(pixels, raw, task, device).argmax(1)
            primary = model.score(x, gains(raw, task)).argmax(1)
            changed = primary != before
            corrected = int((changed & (primary == y)).sum())
            lost = int((changed & (before == y)).sum())
            if int(changed.sum()) != row["test"]["changes"][i] or int((primary == y).sum()) != row["test"]["correct"][i]:
                raise ValueError("Test replay mismatch")
            checks.append(dict(task=task, changed=int(changed.sum()), corrected=corrected, lost=lost,
                               other_wrong=int(changed.sum())-corrected-lost,
                               standalone_vs_primary=int((after != primary).sum())))
        report["archives"][key] = checks
        print(key, "changed", [c["changed"] for c in checks], "standalone",
              [c["standalone_vs_primary"] for c in checks], flush=True)
    write(root/"audit.json", report)
    print(report["shared_table"])


if __name__ == "__main__":
    audit(OUT, "cuda" if torch.cuda.is_available() else "cpu")
