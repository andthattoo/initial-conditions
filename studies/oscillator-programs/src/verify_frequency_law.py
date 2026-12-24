"""Isolate each FLW1 deployment, then check it against two independent executions.

Only the parent sees reference predictions, labels and published metrics. The
child receives one payload, test pixels and the decoder's Python dependencies.
"""
from hashlib import sha256
import json
from pathlib import Path
import shutil
from struct import unpack_from
import subprocess
import sys
import tempfile

import numpy as np


OUT = Path("results/mnist_23")
REFERENCE = Path("results/mnist_21/test_predictions.npz")
DATA = Path("runs/mnist_21/mnist.npz")
DECODERS = ("frequency_law", "packed_mnist", "oscillator_pack", "mnist_lattice",
            "linear_lattice", "recursive_relu_lattice")
_CHILD = """
from pathlib import Path
import sys
import numpy as np

root = Path.cwd()
sys.path.insert(0, str(root))
import frequency_law

for name in sys.argv[1:]:
    if Path(sys.modules[name].__file__).resolve().parent != root.resolve():
        raise RuntimeError("Decoder was imported from outside the replay directory")
raw = Path("model.flw").read_bytes()
pixels = np.load("pixels.npy", allow_pickle=False)
scores = frequency_law.stream(raw, pixels / 256.)
dense = frequency_law.predict(raw, pixels / 256.)
np.testing.assert_allclose(scores, dense, rtol=5e-11, atol=5e-11)
np.testing.assert_array_equal(scores.argmax(1), dense.argmax(1))
np.save("scores.npy", scores, allow_pickle=False)
"""


def isolated_scores(raw, pixels):
    """Use a fresh interpreter and an empty working directory per artifact."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name in DECODERS:
            shutil.copyfile(Path(__file__).with_name(name + ".py"), folder / (name + ".py"))
        (folder / "model.flw").write_bytes(raw)
        np.save(folder / "pixels.npy", pixels, allow_pickle=False)
        subprocess.run([sys.executable, "-I", "-B", "-c", _CHILD, *DECODERS],
                       cwd=folder, check=True)
        return np.load(folder / "scores.npy", allow_pickle=False)


def decode(raw, row):
    """Parse little-endian lanes independently of the deployed NumPy unpacker."""
    magic, bits, ng, nu, nv, rank = unpack_from("<4sBBBBI", raw)
    if (magic != b"FLW1" or (ng, nu, nv) != (10, 32, 32)
            or bits not in (10, 12, 16, 32) or rank < 1):
        raise ValueError("Invalid frequency-law header")
    count = 74 * rank
    start = 12 + (12 * rank if bits < 16 else 0)
    if (len(raw) != start + (bits * count + 7) // 8
            or (rank, bits, count, len(raw)) != tuple(row[k] for k in ("rank", "bits", "scalars", "bytes"))):
        raise ArithmeticError("Artifact dimensions, precision or storage differ from report")
    if bits >= 16:
        fmt = "e" if bits == 16 else "f"
        values = np.array(unpack_from(f"<{count}{fmt}", raw, start)).reshape(74, rank)
        return np.split(values, [10, 42])
    scales = np.array(unpack_from(f"<{3*rank}f", raw, 12)).reshape(3, rank)
    mask = (1 << bits) - 1
    limit = mask >> 1
    codes = np.empty(count, dtype=np.int32)
    for i in range(count):
        byte, shift = divmod(i * bits, 8)
        offset = start + byte
        lane = int.from_bytes(raw[offset:offset+3], "little")
        codes[i] = ((lane >> shift) & mask) - limit
    if np.max(abs(codes)) > limit:
        raise ArithmeticError("Unused quantizer code")
    return [scale * (part / limit) for scale, part in
            zip(scales, np.split(codes.reshape(74, rank), [10, 42]))]


def features(pixels):
    """Explicit orthonormal DCT-II with row-major tie breaks at equal radius."""
    points = np.arange(28)
    cosine = np.cos(np.pi / 28 * points[:, None] * (points + .5)) * np.sqrt(2 / 28)
    cosine[0] /= np.sqrt(2)
    order = sorted(range(784), key=lambda k: (k // 28)**2 + (k % 28)**2)
    data = pixels.reshape(-1, 28, 28) / 256.
    coeff = cosine @ data @ cosine.T
    return np.ascontiguousarray(coeff.reshape(-1, 784)[:, order[:192]])


def direct(x, g, u, v):
    """Contract in rank space. No generated block or ring is used here."""
    hidden = sum((band @ v) * mode for band, mode in zip(np.hsplit(x, 6), g[:6]))
    state = np.maximum(hidden @ u.T, 0)
    for mode in g[6:9]:
        state = np.maximum(((state @ v) * mode) @ u.T, 0)
    return ((state @ v) * g[9]) @ u[:10].T


def literal_ring(x, g, u, v):
    """Clock a traveling signal one site to the right for each multiply-add."""
    blocks = [(u * mode) @ v.T for mode in g]

    def turn(state, w):
        sites = np.arange(len(w))
        signal = state.T.copy()
        acc = np.zeros((len(w), len(state)))
        for tick in range(32):
            coeff = w[sites, (sites - tick) % 32]
            acc += signal[:len(w)] * coeff[:, None]
            signal = np.roll(signal, 1, axis=0)
        return acc.T

    # Six separate bands accumulate before the first gate.
    state = np.maximum(sum(turn(band, w) for band, w in zip(np.hsplit(x, 6), blocks[:6])), 0)
    for w in blocks[6:9]:
        state = np.maximum(turn(state, w), 0)
    return turn(state, blocks[9][:10])


def verify_artifact(path, row, pixels, x, labels, teacher, ref):
    raw = path.read_bytes()
    factors = decode(raw, row)
    y = isolated_scores(raw, pixels)
    if y.shape != ref.shape or not np.isfinite(y).all():
        raise ArithmeticError("Invalid isolated scores")
    pred = y.argmax(axis=1)
    accuracy = float(np.mean(pred == labels))
    disagreements = int(np.sum(pred != teacher))
    relative = float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
    if disagreements != row["disagreements"] or accuracy != row["accuracy"]:
        raise ArithmeticError("Replayed test decisions differ from published metrics")
    np.testing.assert_allclose(relative, row["relative"], rtol=1e-11, atol=1e-14)
    corrected = int(np.sum((teacher != labels) & (pred == labels)))
    introduced = int(np.sum((teacher == labels) & (pred != labels)))
    if corrected != row.get("corrected", corrected) or introduced != row.get("introduced", introduced):
        raise ArithmeticError("Incorrect counts of corrected or introduced errors")
    result = dict(name=row["name"], file=path.name, bytes=len(raw), sha256=sha256(raw).hexdigest(),
                  rank=row["rank"], bits=row["bits"], scalars=row["scalars"],
                  stored_scales=3*row["rank"] if row["bits"] < 16 else 0,
                  accuracy=accuracy, disagreements=disagreements, relative=relative,
                  corrected=corrected, introduced=introduced,
                  test_scores=y.size, score_mismatches_vs_teacher=int(np.sum(y != ref)))
    for label, fn in (("factor", direct), ("ring", literal_ring)):
        scores = np.vstack([fn(x[i:i+512], *factors) for i in range(0, len(x), 512)])
        if not np.isfinite(scores).all():
            raise ArithmeticError("Invalid independent replay scores")
        np.testing.assert_allclose(scores, y, rtol=5e-11, atol=5e-11)
        changes = int(np.sum(scores.argmax(axis=1) != pred))
        if changes:
            raise ArithmeticError(f"{label} replay disagrees on {changes} classes")
        result[label + "_max_abs"] = float(np.max(abs(scores - y)))
        result[label + "_prediction_changes"] = changes
    return result


def check_selection(report):
    """Recompute the selection rule from published validation statistics only."""
    if "validation_limit" not in report:
        return False
    records = report["rows"]
    augmented = [r for r in records if r["stage"] == "Augmented"]
    eligible = [r for r in augmented if r["val_disagreements"] <= report["validation_limit"]]

    def nearest(rows):
        return min(rows, key=lambda r: (r["val_disagreements"], r["val_relative"], r["bytes"]))

    winner = (min(eligible, key=lambda r: (r["bytes"], r["val_disagreements"]))
              if eligible else nearest(augmented))
    expected = {"selected.flw": winner["name"], "faithful.flw": nearest(records)["name"],
                "augmented.flw": nearest(augmented)["name"]}
    frozen = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    if expected != frozen or frozen != report["artifacts"] or winner["name"] != report["selected"]:
        raise ArithmeticError("Frozen artifacts differ from validation selection")
    return True


def main():
    report = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    rows = {r["name"]: r for r in report["rows"]}
    if len(rows) != len(report["rows"]) or report["selected"] not in report["artifacts"].values():
        raise ValueError("Ambiguous names or missing selected artifact")
    selected = check_selection(report)
    with np.load(DATA, allow_pickle=False) as data:
        pixels = data["x_test"].reshape(-1, 784)
        labels = data["y_test"]
    with np.load(REFERENCE, allow_pickle=False) as previous:
        np.testing.assert_array_equal(labels, previous["labels"])
        teacher, ref = previous["teacher"], previous["teacher_logits"]
    if (pixels.dtype != np.uint8 or pixels.shape != (10000, 784)
            or labels.shape != (10000,) or teacher.shape != labels.shape or ref.shape != (10000, 10)):
        raise ValueError("Expected the complete MNIST test split and ten scores per image")
    x = features(pixels)
    checked = []
    for filename, name in report["artifacts"].items():
        if Path(filename).name != filename:
            raise ValueError("Expected local artifact filename")
        row = rows[name]
        if "file" in row:
            sweep = row["file"]
            if Path(sweep).name != sweep or (OUT / filename).read_bytes() != (OUT / sweep).read_bytes():
                raise ArithmeticError("Selected artifact differs from its stored sweep model")
        result = verify_artifact(OUT / filename, row, pixels, x, labels, teacher, ref)
        result["compared_sweep_bytes"] = "file" in row
        checked.append(result)
        print(result, flush=True)
    # Keep the later 10-bit scale experiment separate from the original selection.
    followup = OUT / "replication.json"
    if followup.exists():
        replicas = json.loads(followup.read_text())["rows"]
        for r in replicas:
            if r["trial"] or r["mode"] != "balanced10":
                continue
            row = dict(r, name=f"Balanced / {r['rank']} terms / 10b",
                       disagreements=r["changes"], scalars=74*r["rank"])
            path = OUT / "replicas" / r["file"]
            check = verify_artifact(path, row, pixels, x, labels, teacher, ref)
            print("Scale follow-up", r["rank"], check["accuracy"], flush=True)
            check["file"] = path.relative_to(OUT).as_posix()
            checked.append(check)
    summary = dict(selected=report["selected"], samples=len(labels), isolated=True,
                   selection_from_validation_metrics=selected, decoder_modules=DECODERS,
                   artifacts=checked)
    (OUT / "verification.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
