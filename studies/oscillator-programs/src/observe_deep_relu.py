"""Collect an adaptive external observation transcript, without sending hidden values."""
import argparse
import numpy as np

from deep_relu_teacher import OUT, api
from deep_relu_identify import Observations, linear_patches
from deep_relu_scan import find_first


def exact_recording(ordinary):
    """Preserve dyadic FP64 outputs as integers with a common scale."""
    def query(x, grid):
        y, _ = ordinary(x, grid)
        raw = [int(value * 2**64) for value in y]
        if any(z / 2**64 != v for z, v in zip(raw, y)):
            raise ValueError("Insufficient recording precision")
        return raw, 2**64
    return query


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("exact", "float64", "fixed"))
    mode = parser.parse_args().mode
    with np.load(OUT / "teacher.npz", allow_pickle=False) as pack:
        weights = pack["weights"]
    if mode == "fixed":
        fixed = np.rint(weights * 32) / 32
        oracle = exact_recording(api(fixed, "float64"))
        query = Observations("exact", weights.shape[1], oracle=oracle)
    else:
        query = Observations(mode, weights.shape[1], oracle=api(weights, mode))
    first, info = find_first(query, query.width)
    print("First switches", info, flush=True)
    points, _, retries = linear_patches(query, first)
    directory = OUT / mode
    directory.mkdir(exist_ok=True, parents=True)
    query.save(directory / "observations.json.gz")
    print(mode, "anchors", len(points), "retries", retries, "total observations", query.count)


if __name__ == "__main__":
    main()
