"""Run one of the three 960-gain classifiers using the same spatial decoder."""
import argparse
from pathlib import Path

import numpy as np
import predict_digit_g

TASKS = ("mnist", "fashion", "kmnist")
LABELS = {
    "mnist": tuple(str(k) for k in range(10)),
    "fashion": ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"),
    "kmnist": ("o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"),
}
SIZE = 10*96*4
DEFAULT = Path(__file__).resolve().parents[1]/"results"/"shared_25"/"programs.bin"


def gains(programs, task):
    if len(programs) != SIZE*len(TASKS):
        raise ValueError("Expected three matrices of 960 FP32 gains")
    start = TASKS.index(task) * SIZE
    return programs[start:start+SIZE]


def predict(pixels, programs, task, device="cpu"):
    return predict_digit_g.predict(pixels, gains(programs, task),
                                   arch="deskew_smooth_shift", kind="sign",
                                   views=1, device=device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=TASKS)
    cli.add_argument("images", type=Path, help="N x 28 x 28 uint8 .npy")
    cli.add_argument("--programs", type=Path, default=DEFAULT)
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    pixels = np.load(args.images, allow_pickle=False)
    scores = predict(pixels, args.programs.read_bytes(), args.task, args.device)
    for k in scores.argmax(1).tolist():
        print(k, LABELS[args.task][k])
