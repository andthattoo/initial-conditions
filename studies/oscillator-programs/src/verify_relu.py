"""Rebuild Experiment 16 in a fresh directory with only compiler code and I/O."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results/relu_16"


def main():
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        for name in ("linear_lattice.py", "exact_relu_ring.py", "relu_identify.py"):
            shutil.copyfile(ROOT / name, folder / name)
        for mode in ("exact", "fixed", "float64", "float32"):
            source = RESULTS / mode
            shutil.copyfile(source / "observations.json", folder / "observations.json")
            subprocess.run([sys.executable, "-B", "-E", "-s", "relu_identify.py",
                            "observations.json", mode], cwd=folder, check=True)
            generated = folder / mode
            for name in ("scan.json", "exact_ring.json"):
                if name == "exact_ring.json" and mode not in ("exact", "fixed"):
                    continue
                actual = json.loads((generated / name).read_text(encoding="utf-8"))
                expected = json.loads((source / name).read_text(encoding="utf-8"))
                if actual != expected:
                    raise ArithmeticError(f"Different {mode} {name} in transcript-only replay")
            with np.load(generated / "oscillator.npz", allow_pickle=False) as fresh, \
                    np.load(source / "oscillator.npz", allow_pickle=False) as saved:
                for key in ("right", "gain", "left"):
                    np.testing.assert_array_equal(fresh[key], saved[key])
            print(mode, "reproduced from observations alone", flush=True)


if __name__ == "__main__":
    main()
