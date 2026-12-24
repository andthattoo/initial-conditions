"""Rebuild Experiment 21 in a fresh directory with only compiler code and I/O."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results/mnist_21"


def main():
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        for name in ("linear_lattice.py", "exact_relu_ring.py", "relu_identify.py",
                     "deep_relu_scan.py", "deep_relu_lattice.py", "deep_relu_identify.py",
                     "recursive_relu_scan.py", "recursive_relu_lattice.py",
                     "recursive_relu_identify.py", "adaptive_discover.py",
                     "adaptive_identify.py", "adaptive_bound.py", "fourth_bound.py",
                     "fourth_scan.py", "fourth_masked.py", "fourth_search.py", "fourth_complete.py",
                     "fourth_exact.py", "fourth_identify.py", "mnist_queries.py", "mnist_jumps.py",
                     "mnist_switches.py", "mnist_lattice.py", "mnist_residual.py",
                     "mnist_tail.py", "mnist_identify.py"):
            shutil.copyfile(ROOT / name, folder / name)
        mode = "standalone"
        source = RESULTS
        (folder / mode).mkdir()
        shutil.copyfile(source / "observations.json.gz", folder / mode / "observations.json.gz")
        subprocess.run([sys.executable, "-B", "-E", "-s", "mnist_identify.py",
                        mode], cwd=folder, check=True)
        generated = folder / mode
        for name in ("scan.json", "exact_ring.json"):
            actual = json.loads((generated / name).read_text(encoding="utf-8"))
            expected = json.loads((source / name).read_text(encoding="utf-8"))
            if actual != expected:
                raise ArithmeticError(f"Different {mode} {name} in transcript-only replay")
        with np.load(generated / "oscillator.npz", allow_pickle=False) as fresh, \
                np.load(source / "oscillator.npz", allow_pickle=False) as saved:
            for key in ("dims", "values"):
                np.testing.assert_array_equal(fresh[key], saved[key])
        print(mode, "reproduced from observations alone", flush=True)


if __name__ == "__main__":
    main()
