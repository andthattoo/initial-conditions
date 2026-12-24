"""Expand a three-program archive or run one task without any training files."""
import argparse
from pathlib import Path

import numpy as np

import gain_codec
import lossless_gain


def expand(payload):
    if payload.startswith(gain_codec.MAGIC):
        raw = gain_codec.decode(payload)
    elif payload.startswith((b"GLA1", b"GLR1")) and int.from_bytes(payload[4:8], "little") == 2880:
        raw = lossless_gain.unpack(payload)
    else:
        raise ValueError("Expected a complete three-program archive")
    if len(raw) != 11520:
        raise ValueError("Wrong number of decoded gains")
    return raw


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--expand", type=Path, help="Write an unpacked programs.bin to a new file")
    group.add_argument("--task", choices=["fashion", "kmnist", "mnist"])
    cli.add_argument("--images", type=Path, help="N x 28 x 28 uint8 NumPy array")
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    programs = expand(args.archive.read_bytes())
    if args.expand is not None:
        with args.expand.open("xb") as file:
            file.write(programs)
    else:
        if not args.images:
            cli.error("--task requires --images")
        import switch_g
        pixels = np.load(args.images, allow_pickle=False)
        logits = switch_g.predict(pixels, programs, args.task, args.device)
        for k in logits.argmax(1).tolist():
            print(k, switch_g.LABELS[args.task][k])
