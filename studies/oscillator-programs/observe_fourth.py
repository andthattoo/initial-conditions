"""Collect an exact adaptive transcript from a private teacher."""
import numpy as np

from deep_relu_identify import Observations
from fourth_identify import observe
from fourth_teacher import OUT, WIDTH, api


if __name__ == "__main__":
    with np.load(OUT / "teacher.npz", allow_pickle=False) as pack:
        query = Observations("exact", WIDTH, oracle=api(pack["weights"], "exact"))
    _, info = observe(query)
    print("Saving", query.count, "observations", flush=True)
    query.save(OUT / "observations.json.gz")
    print("Captured", info["queries"], "exact queries")
