"""Restore a saved field and classify raw 28 by 28 grayscale images."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from lattice import Lattice, Config


def restore(folder, device):
    record = json.loads((folder/'run.json').read_text(encoding='utf8'))
    net = Lattice(Config(**record['config']))
    if sha256(net.kernel.numpy().tobytes()).hexdigest() != record['kernel_sha256']:
        raise ValueError('Different frozen kernel')
    raw = (folder/'initial.f32').read_bytes()
    if sha256(raw).hexdigest() != record['sha256']:
        raise ValueError('Unexpected initial state bytes')
    p = torch.tensor(np.frombuffer(raw, '<f4').copy().reshape(net.shape), device=device)
    return net.to(device, memory_format=torch.channels_last), p, record


@torch.no_grad()
def predict(folder, pixels, device='cpu'):
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[1:] != (28, 28):
        raise ValueError('Expected uint8 pixels of shape (N,28,28)')
    net, p, _ = restore(folder, device)
    torch.backends.cudnn.allow_tf32 = False
    images = torch.tensor(pixels, dtype=torch.float32, device=device)[:, None] / 255.
    return torch.cat([net(x, p).argmax(1) for x in images.split(256)]).cpu().numpy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('images', type=Path)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    print(*predict(args.folder, np.load(args.images, allow_pickle=False), args.device))
