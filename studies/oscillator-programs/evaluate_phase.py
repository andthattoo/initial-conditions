"""Experiment 27. Test compiled initial states and smaller direct fits."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import phase_lattice as phase
from compile_phase import EXPECTED, OUT, SOURCE, TASKS
import evaluate_shared_g as bench
from stream_phase import continuous
from switch_g import gains
from train_shared_g import UV
from fixed_basis import digest

REFERENCE = {"mnist": 9914, "fashion": 8616, "kmnist": 8716}


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def summary(logits, reference, labels):
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite scores")
    diff = (logits.double()-reference.double()).abs()
    changed = logits.argmax(1) != reference.argmax(1)
    return dict(correct=int((logits.argmax(1) == labels).sum()), n=len(labels),
                changes=int(changed.sum()), max_abs_logit=float(diff.max()),
                relative_logit_l2=float(diff.norm()/reference.double().norm()),
                changes_even=int(changed[::2].sum()), changes_odd=int(changed[1::2].sum()))


def record(pixels, state, reference, labels, stream=False, frozen=False):
    start = perf_counter()
    if stream:
        scores, end = continuous(pixels, state)
        ticks = len(pixels)*10
    else:
        fixed = phase.fixed_law(state)
        scores = torch.cat([phase.score(batch, state, frozen=frozen, fixed=fixed)[0]
                            for batch in pixels.split(128)])
        end = state
        ticks = 0 if frozen else 10
    row = summary(scores, reference, labels)
    if stream:
        expected = ((-1)**len(pixels))*state
        row.update(relative_state_drift=float((end-expected).norm()/state.norm()),
                   max_state_drift=float((end-expected).abs().max()))
    row.update(ticks_per_run=ticks, elapsed_seconds=round(perf_counter()-start, 3))
    return row


@torch.no_grad()
def run(device, fresh=False, pairs=4, quick=0):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if digest(*phase.signs()) != UV:
        raise ValueError("Fixed patterns differ from Experiment 25")
    folder = OUT/"fresh"/str(pairs) if fresh else OUT
    paths = {task: folder/(task+".state") for task in TASKS}
    checks = {k: sha256(v.read_bytes()).hexdigest() for k, v in paths.items()}
    if fresh:
        for task in TASKS:
            log = json.loads((folder/(task+".json")).read_text())
            winner = max(log["history"], key=lambda a: (a["correct"], -a["loss"]))
            if (log["pairs"] != pairs or log["task"] != task or log["selected_step"] != winner["step"]
                    or log["validation_correct"] != winner["correct"]):
                raise ValueError("Invalid training metadata")
    plan = dict(states=checks, basis=UV, source=EXPECTED, primary="stream64",
                pairs=pairs if fresh else 5, fresh=fresh)
    if not quick:
        write(folder/"selection.json", plan)
    raw = SOURCE.read_bytes()
    if sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Baseline gains changed")
    baseline = bench.Lattice(device)
    results = {}
    for task in TASKS:
        pixels, y, _ = bench.test_data(task, device)
        if quick:
            pixels, y = pixels[:quick], y[:quick]
        images = bench.spatial_g.prepare(pixels.float()[:, None]/256., "deskew_smooth_shift")
        reference = baseline.score(images, gains(raw, task))
        n = int((reference.argmax(1) == y).sum())
        if not quick and n != REFERENCE[task]:
            raise ValueError("Could not reproduce the baseline score")
        payload = paths[task].read_bytes()
        if sha256(payload).hexdigest() != checks[task]:
            raise ValueError("State file changed during evaluation")
        state = phase.initial_state(payload, device, pairs=plan["pairs"])
        tests = [("stream64", state, True, False), ("parallel32", state.float(), False, False)]
        if not fresh:
            tests.extend([("stream32", state.float(), True, False), ("frozen", state.float(), False, True),
                          ("truncated", state[:4].float(), False, False)])
        row = dict(reference=n, state_bytes=len(payload))
        for mode, start, stream, frozen in tests:
            row[mode] = record(pixels, start, reference, y, stream, frozen)
            print(task, mode, row[mode], flush=True)
        results[task] = row
    if not quick:
        write(folder/"metrics.json", dict(**plan, runs=results))
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--fresh", action="store_true")
    cli.add_argument("--pairs", type=int, default=4, choices=[4, 5])
    cli.add_argument("--quick", type=int, default=0, help="Short smoke check, no metrics written")
    args = cli.parse_args()
    run(args.device, args.fresh, args.pairs, args.quick)
