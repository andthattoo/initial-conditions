"""Private MNIST score API. Sparse evaluation is equivalent to zeroing all other pixels."""
import numpy as np

from exact_ring import _dyadic_layer
from mnist_queries import AXES, GRID, Queries
from mnist_teacher import OUT


def make_oracle(weights):
    layers = [_dyadic_layer(w) for w in weights]
    units = GRID << sum(p for _, p in layers)
    first = layers[0][0]
    sub = first[:, AXES].copy()

    def oracle(spec):
        key, pixel, step = spec
        v = sub @ np.asarray(key, dtype=object)
        if pixel >= 0:
            v += first[:, pixel] * step
        for w, _ in layers[1:]:
            v = w @ np.maximum(v, 0)
        return v.tolist(), units

    return oracle


def capture(folder=OUT):
    with np.load(folder / "teacher.npz", allow_pickle=False) as pack:
        weights = [pack[k] for k in "ABCDE"]
    return Queries(oracle=make_oracle(weights))


if __name__ == "__main__":
    from mnist_identify import identify

    query = capture()
    identify(query, OUT)
    query.save(OUT / "observations.json.gz")
    print("Recorded", query.count, "ten-logit responses")
