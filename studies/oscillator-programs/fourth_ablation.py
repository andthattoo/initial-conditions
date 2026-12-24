"""Compare the early ring and final ring on random inputs and challenge probes."""
import json

import numpy as np

from adaptive_ablation import compare
from deep_relu_identify import GRID, Observations
from evaluate_fourth import SAMPLES, TEST_SEED
from fourth_teacher import OUT
from recursive_relu_lattice import ExactProgram


def run(folder):
    scan = json.loads((folder / "scan.json").read_text())
    if scan["history"][-1]["stage"] != "challenge":
        raise ValueError("This control requires a final challenge round")
    cutoff = scan["history"][-2]
    final = ExactProgram.load(folder / "exact_ring.json")
    maps = final.maps()
    d = maps[3]
    before = np.asarray(cutoff["counts"]) == 0
    extras = np.argwhere(before & (d != 0))
    d[before] = 0
    early = ExactProgram.from_maps(*maps)
    transcript = Observations.load(folder / "observations.json.gz")
    probes = [np.array(x, dtype=float) / GRID for x, _ in transcript.rows[cutoff["queries"]:]]
    fresh = np.random.default_rng(TEST_SEED).standard_normal((SAMPLES, final.width))
    return dict(cutoff_queries=cutoff["queries"], newly_identified=extras.tolist(),
                fresh=compare(early, final, fresh), challenge=compare(early, final, probes))


if __name__ == "__main__":
    result = run(OUT)
    (OUT / "ablation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)
