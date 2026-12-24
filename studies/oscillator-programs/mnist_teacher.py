"""Train the existing four-hidden-layer architecture as a ten-class digit classifier."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from recursive_relu_teacher import forward

OUT = Path("results/mnist_21")
DATA = Path("runs/mnist_21/mnist.npz")
URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DIGEST = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
WIDTH, INPUTS, OUTPUTS = 32, 784, 10
SEED, EPOCHS, BATCH, LR = 21001, 20, 256, .002


def load_data():
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("MNIST checksum mismatch")
    with np.load(DATA, allow_pickle=False) as archive:
        arrays = tuple(archive[k] for k in ("x_train", "y_train", "x_test", "y_test"))
    if any(v.dtype != np.uint8 for v in arrays):
        raise ValueError("Expected uint8 data")
    x, y, test, labels = arrays
    return x.reshape(60000, INPUTS), y, test.reshape(10000, INPUTS), labels


def loss_grad(weights, x, labels):
    activations = [x]
    for w in weights[:-1]:
        activations.append(np.maximum(activations[-1] @ w.T, 0))
    y = activations[-1] @ weights[-1].T
    y -= y.max(axis=1, keepdims=True)
    p = np.exp(y)
    p /= p.sum(axis=1, keepdims=True)
    true = np.arange(len(y)), labels
    loss = -np.log(p[true]).mean()
    p[true] -= 1
    grad = p / len(y)
    updates = []
    for i in reversed(range(len(weights))):
        updates.append(grad.T @ activations[i])
        if i:
            grad = (grad @ weights[i]) * (activations[i] > 0)
    return float(loss), updates[::-1]


def train(images, labels):
    rng = np.random.default_rng(SEED)
    def orthogonal(m, n):
        q = np.linalg.qr(rng.standard_normal((n, m)))[0]
        return q.T.copy()

    weights = [orthogonal(WIDTH, INPUTS)] + [orthogonal(WIDTH, WIDTH) for _ in range(3)]
    weights.append(orthogonal(OUTPUTS, WIDTH))
    m, v = ([np.zeros_like(w) for w in weights] for _ in range(2))
    history = []
    step = 0
    steps = EPOCHS * ((len(labels)+BATCH-1)//BATCH)
    for epoch in range(EPOCHS):
        order = rng.permutation(len(labels))
        total = 0.
        for start in range(0, len(labels), BATCH):
            idx = order[start:start+BATCH]
            loss, gradients = loss_grad(weights, images[idx] / 256., labels[idx])
            total += loss * len(idx)
            step += 1
            lr = LR * (.525 + .475 * np.cos(np.pi * step / steps))
            for i, grad in enumerate(gradients):
                m[i] = .9*m[i] + .1*grad
                v[i] = .999*v[i] + .001*grad**2
                weights[i] -= lr * (m[i]/(1-.9**step)) / (np.sqrt(v[i]/(1-.999**step)) + 1e-8)
        correct = 0
        for start in range(0, len(labels), 2048):
            idx = slice(start, start + 2048)
            correct += int(np.sum(np.argmax(forward(weights, images[idx]/256.), axis=1) == labels[idx]))
        history.append(dict(epoch=epoch+1, mean_batch_loss=total/len(labels),
                            train_accuracy=correct/len(labels)))
        print(history[-1], flush=True)
    return weights, dict(seed=SEED, batch=BATCH, epochs=EPOCHS, steps=steps, initial_lr=LR,
                         scale=256, data_sha256=DIGEST, train=len(images), history=history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--download-only", action="store_true",
                        help="Fetch and verify MNIST, then stop before training or writing results.")
    args = parser.parse_args()
    if (args.download or args.download_only) and not DATA.exists():
        DATA.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=90) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != DIGEST:
            raise ValueError("Unexpected archive")
        DATA.write_bytes(payload)
    x, y, test, labels = load_data()
    if args.download_only:
        print(f"Verified {DATA} ({len(y)} training, {len(labels)} test)")
        raise SystemExit(0)
    w, metadata = train(x, y)
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez(OUT / "teacher.npz", **dict(zip("ABCDE", w)))
    pred = np.concatenate([forward(w, batch / 256.) for batch in np.array_split(test, 10)])
    metadata.update(test_correct=int(np.sum(pred.argmax(1) == labels)), test=len(test),
                    test_accuracy=float(np.mean(pred.argmax(1) == labels)))
    (OUT / "training.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print("Test accuracy", metadata["test_accuracy"])
