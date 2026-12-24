"""Audit lossless and approximate artifacts against the recovered Experiment 21 ring."""
import json
import lzma

import numpy as np

from compress_mnist import OUT, SOURCE, choose
import lossless_ring
import oscillator_pack
from mnist_lattice import ExactProgram, Program
from mnist_teacher import load_data
from packed_mnist import predict, unpack_ring


def main():
    report = json.loads((OUT / "metrics.json").read_text())
    source = SOURCE / "exact_ring.json"
    original = ExactProgram.load(source)
    raw = lossless_ring.pack(original)
    path = OUT / "exact_ring.lr"
    path.write_bytes(raw)
    decoded = lossless_ring.unpack(path.read_bytes())
    if decoded != original or lossless_ring.pack(decoded) != raw:
        raise ArithmeticError("Lossless roundtrip failed")
    train, _, test, labels = load_data()
    val, _ = decoded.test_batch(train[50000:])
    scores, den = decoded.test_batch(test)
    truth = scores.argmax(axis=1)
    ref = np.asarray(scores / (den*256), dtype=np.float64)
    with np.load(SOURCE / "test_predictions.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["teacher"], truth)
        np.testing.assert_array_equal(data["teacher_logits"], ref)
    exact = dict(packed_bytes=len(raw), json_bytes=source.stat().st_size,
                 xz_json_bytes=len(lzma.compress(source.read_bytes())),
                 dense_weight_bytes=report["baseline_scalars"]*8,
                 identical_program=True, identical_scores=scores.size)
    print("Exact ring", exact)
    checked = []
    # A fixed-width rotation-only comparison, distinct from the three selections.
    osc = Program.load(SOURCE / "oscillator.npz")
    (OUT / "oscillator16.bin").write_bytes(oscillator_pack.pack(osc, 16))
    for key, name in list(report["budgets"].items()) + [(None, "Oscillator / 784 / 16b")]:
        if key is not None and choose(report["rows"], int(key)) != name:
            raise ArithmeticError("Selection differs from validation rule")
        row = next(r for r in report["rows"] if r["name"] == name)
        filename = f"budget_{key}.bin" if key is not None else "oscillator16.bin"
        payload = (OUT / filename).read_bytes()
        v = predict(payload, train[50000:] / 256.)
        y = predict(payload, test / 256.)
        cls = y.argmax(axis=1)
        if (len(payload) != row["bytes"]
                or int(np.sum(v.argmax(axis=1) != val.argmax(axis=1))) != row["val_disagreements"]
                or int(np.sum(cls != truth)) != row["disagreements"]
                or float(np.mean(cls == labels)) != row["accuracy"]):
            raise ArithmeticError("Saved model disagrees with reported result")
        np.testing.assert_allclose(np.linalg.norm(y-ref)/np.linalg.norm(ref), row["relative"], rtol=1e-12)
        checked.append(dict(file=filename, budget=int(key) if key is not None else None, name=name, bytes=len(payload),
                            score_mismatches=int(np.sum(y != ref)), prediction_changes=int(np.sum(cls != truth))))
        print(checked[-1])
    # A finite set of correct decisions cannot certify all-input equivalence.
    primary = (OUT / "budget_0.bin").read_bytes()
    probes = None
    if primary[:4] == b"MRG1":
        model = unpack_ring(primary)
        omitted = np.setdiff1d(np.arange(784), model.columns)
        if not model.use_dct and len(omitted):
            points = np.eye(784, dtype=np.uint8)[omitted] * 255
            raw_scores, _ = decoded.test_batch(points)
            compressed = predict(primary, points / 256.)
            probes = dict(omitted_pixels=omitted.tolist(), images=len(omitted),
                          teacher_labels=raw_scores.argmax(1).tolist(),
                          all_compressed_scores_zero=bool((compressed == 0).all()),
                          disagreements=int(np.sum(compressed.argmax(1) != raw_scores.argmax(1))))
            print("Single-pixel challenges", probes["disagreements"], "of", len(omitted))
    (OUT / "verification.json").write_text(json.dumps(
        dict(lossless=exact, artifacts=checked, single_pixel=probes), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
