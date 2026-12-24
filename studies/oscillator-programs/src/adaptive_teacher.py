"""Reproduce the two unresolved experiment 18 teachers with the same training code."""
import json
from pathlib import Path

import numpy as np

from recursive_relu_teacher import train

OUT = Path("results/relu_19")
SEEDS = (18102, 18103)


if __name__ == "__main__":
    for seed in SEEDS:
        folder = OUT / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        weights, task, info = train(seed)
        np.savez(folder / "teacher.npz", weights=weights, task=task)
        (folder / "training.json").write_text(json.dumps(info, indent=2) + "\n")
        print(seed, "training error", info["relative_error"][-1][1])
