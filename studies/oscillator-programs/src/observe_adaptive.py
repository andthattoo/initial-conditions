"""Only the external exact-response function is exposed to the probe policy."""
import argparse

import numpy as np

from adaptive_identify import observe
from adaptive_teacher import OUT, SEEDS
from deep_relu_identify import Observations
from recursive_relu_teacher import WIDTH, api


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=SEEDS)
    folder = OUT / str(parser.parse_args().seed)
    with np.load(folder / "teacher.npz", allow_pickle=False) as pack:
        query = Observations("exact", WIDTH, oracle=api(pack["weights"], "exact"))
    observe(query)
    query.save(folder / "observations.json.gz")
    print("Recorded", query.count, "exact external responses")
