"""Run the unchanged query policy on three independently trained networks."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from deep_relu_identify import Observations
from evaluate_recursive_relu import compare_factors, exact_matrix
from recursive_relu_identify import identify, observe
from recursive_relu_lattice import ExactProgram
from recursive_relu_teacher import OUT, WIDTH, api, train


def trial(seed, extended=False):
    weights, _, _ = train(seed)
    q = Observations("exact", WIDTH, oracle=api(weights, "exact"))
    result = dict(seed=seed, certified=False, stage="collection")
    try:
        observe(q, extended)
        result["stage"] = "replay"
        # Replay against just the I/O in memory. Keep the representative
        # on-disk transcripts separate and avoid 3 more large transcripts.
        replay = Observations("exact", WIDTH, rows=q.rows, scale=q.scale)
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            identify(replay, folder, extended)
            info = json.loads((folder / "scan.json").read_text())
            program = ExactProgram.load(folder / "exact_ring.json")
        result.update(stage="audit", unseen=info["unseen"],
                      patches=len(info["selected_patches"]))
        audit = compare_factors(program.maps(), [exact_matrix(m) for m in weights],
                                info["coverage"])
        result.update(stage="complete", certified=True,
                      directly_observed=audit["third_coefficients"], invisible=audit["invisible"])
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        result.update(failure=str(exc))
    result.update(queries=q.count)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true", help="Retry the two incomplete scans")
    extended = parser.parse_args().extended
    runs = []
    OUT.mkdir(exist_ok=True, parents=True)
    for seed in range(18102 if extended else 18101, 18104):
        runs.append(trial(seed, extended))
        print(runs[-1], flush=True)
    filename = "extended.json" if extended else "replications.json"
    (OUT / filename).write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n")
