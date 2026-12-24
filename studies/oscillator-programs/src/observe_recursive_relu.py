"""Capture external responses. No hidden observations are written."""
import argparse

import numpy as np

from deep_relu_identify import Observations
from recursive_relu_identify import observe
from recursive_relu_teacher import OUT, WIDTH, api


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("exact", "float64"))
    mode = parser.parse_args().mode
    with np.load(OUT / "teacher.npz", allow_pickle=False) as pack:
        query = Observations(mode, WIDTH, oracle=api(pack["weights"], mode))
    observe(query)
    directory = OUT / mode
    directory.mkdir(exist_ok=True, parents=True)
    query.save(directory / "observations.json.gz")
    print("Recorded", query.count, mode, "queries")


if __name__ == "__main__":
    main()
