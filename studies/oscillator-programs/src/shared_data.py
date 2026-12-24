"""Fashion-MNIST and Kuzushiji-MNIST IDX archives for Experiment 25."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import md5, sha256
from pathlib import Path
import struct
from urllib.request import urlopen

import numpy as np
import torch

CACHE = Path("runs/shared_25")
FILES = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
         "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")
MIRRORS = {
    "fashion": ("https://storage.googleapis.com/tensorflow/tf-keras-datasets/",
                "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"),
    "kmnist": ("https://codh.rois.ac.jp/kmnist/dataset/kmnist/",),
}
# Published IDX checksums, also listed in torchvision/datasets/mnist.py.
CHECKS = {
    "fashion": ("8d4fb7e6c68d591d4c3dfef9ec88bf0d", "25c81989df183df01b3e8a0aad5dffbe",
                "bef4ecab320f06d8554ea6380940ec79", "bb300cfdad3c16e7a12a480ee83cd310"),
    "kmnist": ("bdb82020997e1d708af4cf47b453dcf7", "e144d726b3acfaa3e44228e80efcd344",
               "5c965bf0a639b31b8f53240b1b52f4d7", "7320c461ea6c1c855c0b718fb2a4b134"),
}


def archive(task, i, download=False):
    path = CACHE/task/FILES[i]
    expected = CHECKS[task][i]
    if path.exists():
        payload = path.read_bytes()
        if md5(payload).hexdigest() != expected:
            raise ValueError(f"Incorrect checksum for {path}")
        return payload
    if not download:
        raise FileNotFoundError(f"{path} missing. Run python shared_data.py --download")
    errors = []
    for base in MIRRORS[task]:
        url = base + FILES[i]
        try:
            with urlopen(url, timeout=100) as response:
                payload = response.read()
            if md5(payload).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch on {len(payload)} bytes")
        except (OSError, ValueError) as err:
            errors.append(f"{url} {err}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        print(task, FILES[i], len(payload), "verified", flush=True)
        return payload
    raise OSError(" | ".join(errors))


def parse(payload, count, images):
    raw = gzip.decompress(payload)
    header = struct.pack(">IIII", 2051, count, 28, 28) if images else struct.pack(">II", 2049, count)
    if not raw.startswith(header) or len(raw) != len(header) + count*(784 if images else 1):
        raise ValueError("IDX header or length mismatch")
    values = np.frombuffer(raw, np.uint8, offset=len(header)).copy()
    if not images and np.any(values >= 10):
        raise ValueError("Out-of-range label")
    return values.reshape(count, 28, 28) if images else values


def load(task, *, test, device):
    start, count = (2, 10000) if test else (0, 60000)
    blobs = [archive(task, i) for i in (start, start+1)]
    x = torch.tensor(parse(blobs[0], count, True), device=device)
    y = torch.tensor(parse(blobs[1], count, False), dtype=torch.long, device=device)
    return x, y, {FILES[start+i]: sha256(b).hexdigest() for i, b in enumerate(blobs)}


def training_split(task, device):
    pixels, y, digests = load(task, test=False, device=device)
    x = pixels.float()[:, None]/256.
    return (x[:50000], y[:50000], x[50000:], y[50000:]), digests


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(archive, t, i, args.download) for i in range(4) for t in CHECKS]
        for job in jobs:
            job.result()
    print("All eight archives verified.")
