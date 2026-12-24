"""Experiment 22. Storage and structural compression of the extracted MNIST lattice."""
from pathlib import Path
import json

import numpy as np

from mnist_lattice import ExactProgram, Program
from mnist_teacher import OUT as SOURCE, load_data
import oscillator_pack
from packed_mnist import cosine, frequencies, pack_ring, predict

OUT = Path("results/mnist_22")
BUDGETS = (0, 10, 100)


def statistics(inputs, a, transform=False):
    """Second moments for matching preactivations. No labels or test examples."""
    gram = np.zeros((784, 784))
    target = np.zeros((784, len(a)))
    for k in range(0, len(inputs), 2048):
        x = inputs[k:k+2048] / 256.
        v = cosine(x) if transform else x
        gram += v.T @ v
        target += v.T @ (x @ a.T)
    return gram, target


def fitted(gram, target, mask):
    """Ridge solution to the truncated first-map problem, without a bias."""
    g = gram[mask][:, mask]
    ridge = 1.e-8 * np.trace(g) / len(g)
    return np.linalg.solve(g + ridge*np.eye(len(g)), target[mask]).T


def allocate(energy, bits):
    """Give each halving of input RMS one fewer bit, suppressing the darkest pixels."""
    if np.max(energy) <= 0 or np.min(energy) < 0:
        raise ValueError("Invalid input energy")
    relative = np.maximum(energy / np.max(energy), 2.**-80)
    widths = bits + np.rint(.5 * np.log2(relative)).astype(int)
    return np.where(widths >= 2, widths, 0)


def candidates(p, oscillator, calibration):
    maps = tuple(w.astype(float) for w in p.maps())
    a = maps[0]
    gram, target = statistics(calibration, a)
    energy = gram.diagonal()
    priority = np.argsort(-energy * np.sum(a*a, axis=0), kind="stable")
    for bits in (32, 20, 18, 17, 16, 15, 14, 13, 12, 10, 8, 6):
        yield ("Oscillator", 784, bits, oscillator_pack.pack(oscillator, bits))

    def tape(title, widths, bits, first=None, transform=False):
        if first is None:
            first = a[:, widths > 0]
        payload = pack_ring((first, *maps[1:]), widths, bits, transform)
        return title, int(np.count_nonzero(widths)), bits, payload

    for bits in (20, 18, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4):
        yield tape("Uniform ring", np.full(784, bits), bits)
        yield tape("Adaptive ring", allocate(energy, bits), bits)

    # Count and positions come from the calibration split only.
    active = np.count_nonzero(energy)
    for k in (active, 688, 656, 608, 544, 448, 320, 192, 96):
        mask = np.zeros(784, dtype=bool)
        mask[priority[:k]] = True
        yield tape("Pixel pruning", mask*20, 20)
        if k != active:
            first = fitted(gram, target, mask)
            yield tape("Pixel refit", mask*20, 20, first)
            yield tape("Pixel refit", mask*10, 10, first)
    gram, target = statistics(calibration, a, transform=True)
    order = frequencies()
    for k in (640, 512, 384, 256, 192, 128, 96, 64, 32):
        mask = np.zeros(784, dtype=bool)
        mask[order[:k]] = True
        first = fitted(gram, target, mask)
        for bits in (20, 10):
            yield tape("Cosine refit", mask*bits, bits, first, True)


def choose(rows, budget):
    valid = [r for r in rows if r["val_disagreements"] <= budget]
    return min(valid, key=lambda r: (r["bytes"], r["val_disagreements"], r["name"]))["name"]


def sweep(folder=OUT):
    folder.mkdir(exist_ok=True, parents=True)
    p = ExactProgram.load(SOURCE / "exact_ring.json")
    original = SOURCE / "oscillator.npz"
    oscillator = Program.load(original)
    train, _, test, labels = load_data()
    calibration, validation = train[:50000], train[50000:]
    val_scores, _ = p.test_batch(validation)
    val_pred = val_scores.argmax(axis=1)
    val_x = validation / 256.
    rows, payloads = [], {}
    for method, n, bits, raw in candidates(p, oscillator, calibration):
        name = f"{method} / {n} / {bits}b"
        if name in payloads:
            raise ValueError("Duplicate candidate name")
        payloads[name] = raw
        val = predict(raw, val_x)
        changes = int(np.sum(val.argmax(axis=1) != val_pred))
        rows.append(dict(name=name, method=method, inputs=n, bits=bits,
                         scalars=32*n + 3*32**2 + 320, bytes=len(raw),
                         val_disagreements=changes))
        if len(rows) % 10 == 0:
            print("Validation", len(rows), name, changes, flush=True)

    selected = {str(budget): choose(rows, budget) for budget in BUDGETS}
    # Freeze all operating points before looking at any test predictions.
    (folder / "selection.json").write_text(json.dumps(selected, indent=2) + "\n")
    for budget, name in selected.items():
        (folder / f"budget_{budget}.bin").write_bytes(payloads[name])
    print("Selected", selected, flush=True)
    with np.load(SOURCE / "test_predictions.npz", allow_pickle=False) as data:
        if not np.array_equal(data["labels"], labels):
            raise ValueError("Mismatched test order")
        ref, teacher = data["teacher_logits"], data["teacher"]
    x = test / 256.
    for r in rows:
        scores = predict(payloads[r["name"]], x)
        cls = scores.argmax(axis=1)
        r.update(disagreements=int(np.sum(cls != teacher)), accuracy=float(np.mean(cls == labels)),
                 relative=float(np.linalg.norm(scores-ref) / np.linalg.norm(ref)),
                 max_abs=float(np.max(abs(scores-ref))), corrected=int(np.sum((cls == labels) & (teacher != labels))),
                 introduced=int(np.sum((cls != labels) & (teacher == labels))))
        if r["name"] in selected.values():
            print(r, flush=True)
    report = dict(baseline_bytes=original.stat().st_size, baseline_scalars=oscillator.scalars,
                  samples=len(test), teacher_accuracy=float(np.mean(teacher == labels)),
                  calibration=len(calibration), validation=len(validation), rows=rows,
                  selected=selected["0"], budgets=selected)
    (folder / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Finished", len(rows), "models", flush=True)


if __name__ == "__main__":
    sweep()
