"""Audit the standalone oscillator CLI with only images and states in its working folder."""
import argparse
from hashlib import sha256
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from compile_phase import EXPECTED, OUT, SOURCE, TASKS
import evaluate_shared_g as bench
from evaluate_phase import write
import gain_codec
import pack_phase
from switch_g import gains


def standalone(folder, task, slot, device):
    locations = {"compiled": OUT/(task+".state"),
                 "from_joint8": OUT/"from_joint8"/(task+".state"),
                 "states8": OUT/"states8.phs"}
    for mode, location in locations.items():
        dest = folder/"payload"
        shutil.copyfile(location, dest)
        command = [sys.executable, "-I", "-B", "phase_lattice.py", "payload", "images.npy",
                   "--device", device, "--float32", "--batch", "128"]
        if mode == "states8":
            command.extend(("--slot", str(slot)))
        raw = subprocess.check_output(command, cwd=folder, text=True)
        predictions = np.fromstring(raw, sep=" ", dtype=np.int64)
        if predictions.shape != (10000,) or not np.all((0 <= predictions) & (predictions < 10)):
            raise ValueError("Invalid prediction stream")
        yield mode, predictions, sha256(dest.read_bytes()).hexdigest()


@torch.no_grad()
def audit(device):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    raw = SOURCE.read_bytes()
    joint = pack_phase.SOURCE.read_bytes()
    if sha256(raw).hexdigest() != EXPECTED or sha256(joint).hexdigest() != pack_phase.EXPECTED:
        raise ValueError("Unexpected baseline")
    model = bench.Lattice(device)
    packed = gain_codec.decode(joint)
    runs = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        runtime = Path(__file__).with_name("phase_lattice.py")
        shutil.copyfile(runtime, folder/"phase_lattice.py")
        for slot, task in enumerate(TASKS):
            pixels, y, _ = bench.test_data(task, device)
            x = bench.spatial_g.prepare(pixels.float()[:, None]/256., "deskew_smooth_shift")
            baseline = model.score(x, gains(raw, task)).argmax(1).cpu().numpy()
            old8 = model.score(x, gains(packed, task)).argmax(1).cpu().numpy()
            np.save(folder/"images.npy", pixels.cpu().numpy())
            runs[task] = {}
            for mode, labels, checksum in standalone(folder, task, slot, device):
                result = dict(correct=int((labels == y.cpu().numpy()).sum()),
                              changes_from_full=int((labels != baseline).sum()),
                              changes_from_joint8=int((labels != old8).sum()), sha256=checksum)
                runs[task][mode] = result
                print(task, mode, result["correct"], result["changes_from_full"],
                      result["changes_from_joint8"], flush=True)
    write(OUT/"standalone.json", dict(runtime_sha256=sha256(runtime.read_bytes()).hexdigest(),
                                     precision="float32", batch=128, runs=runs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    audit(cli.parse_args().device)
