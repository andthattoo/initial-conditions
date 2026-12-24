"""Run one independently trained teacher with the frozen Experiment 20 probe policy."""
import argparse
import json

import numpy as np

from deep_relu_identify import Observations
from evaluate_fourth import compare_factors, exact_matrix
from fourth_identify import observe
from fourth_teacher import OUT, WIDTH, api, train
from recursive_relu_lattice import ExactProgram


def run(seed=20002, masked=False):
    weights, _, _ = train(seed)
    q = Observations("exact", WIDTH, oracle=api(weights, "exact"))
    record = dict(seed=seed, certified=False, stage="collection")
    try:
        # Keep the second transcript in memory and persist just a summary.
        candidate, info = observe(q, masked=masked, progress=record)
        record.update(stage="audit", unseen=info["unseen"],
                      unseen_third=info["unseen_third"])
        ring = ExactProgram.from_maps(*candidate)
        proof = compare_factors(ring.maps(), [exact_matrix(w) for w in weights])
        record.update(stage="complete", certified=True, certificate=proof)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
        record.update(failure=str(error))
    if masked:
        # Independent audit of the geometrical obstruction in teacher coordinates.
        from fourth_masked import impossible
        record["teacher_obstruction"] = impossible(exact_matrix(np.eye(WIDTH)),
                                                    exact_matrix(weights[1]))
    record["queries"] = q.count
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--masked", action="store_true")
    masked = parser.parse_args().masked
    result = run(masked=masked)
    filename = "masked.json" if masked else "replication.json"
    (OUT / filename).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in result.items() if k != "certificate"})
