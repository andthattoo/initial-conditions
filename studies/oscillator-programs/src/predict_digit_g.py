"""Standalone fixed-basis spatial inference. Needs only PyTorch, NumPy and verify_spatial_g.py."""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from verify_spatial_g import logits


def regenerate(kind, rank):
    """Regenerate U and V without MNIST, earlier experiments or training artifacts."""
    if not 1 <= rank <= 96:
        raise ValueError("This decoder supports 1 through 96 terms")
    rng = np.random.default_rng(24001)
    if kind == "random":
        return tuple(rng.standard_normal((32, rank)).astype(np.float32) for _ in range(2))
    if kind == "analytic":
        n = np.arange(32) + .5
        a = np.sqrt(2.) * np.cos((np.pi/32)*np.outer(n, n))
        r = np.arange(rank)
        return a[:, r % 32].astype(np.float32), a[:, (13*r+7*(r//32)) % 32].astype(np.float32)
    if kind != "sign":
        raise ValueError("Expected fixed sign, random or analytic basis")
    h = np.ones((1, 1))
    for _ in range(5):
        h = np.block([[h, h], [h, -h]])

    def bank():
        w = h[rng.permutation(32)][:, rng.permutation(32)]
        return w * rng.choice([-1., 1.], size=(32, 1))

    common = bank()
    return tuple(np.column_stack((common, bank(), bank()))[:, :rank].astype(np.float32)
                 for _ in range(2))


def center(x):
    """Invert the image moment transform using a per-image affine grid."""
    coords = torch.arange(28, device=x.device, dtype=x.dtype)-13.5
    p = x[:, 0]
    mass = p.sum((1, 2)).clamp_min(1e-6)
    mx = (p * coords).sum((1, 2)) / mass
    my = (p * coords[:, None]).sum((1, 2)) / mass
    dx = coords[None, None, :] - mx[:, None, None]
    dy = coords[None, :, None] - my[:, None, None]
    shear = (p*dx*dy).sum((1, 2)) / (p*dy.square()).sum((1, 2)).clamp_min(1e-6)
    one = torch.ones_like(mx)
    a = torch.stack([one, shear, mx/14, 0*one, one, my/14], 1)
    grid = F.affine_grid(a.reshape(-1, 2, 3), x.size(), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


@torch.no_grad()
def predict(pixels, raw_g, *, arch, kind, views=1, device="cpu"):
    """Read uint8 digits of shape (N,28,28) and a raw little-endian FP32 gain payload."""
    p = torch.as_tensor(pixels, device=device)
    if p.dtype != torch.uint8 or p.ndim != 3 or p.shape[1:] != (28, 28) or len(p) == 0:
        raise ValueError("Expected uint8 pixels of shape (N,28,28)")
    if views not in (1, 9):
        raise ValueError("Use one or nine views")
    g = np.frombuffer(raw_g, dtype="<f4").copy().reshape(10, -1)
    if not np.isfinite(g).all():
        raise ValueError("Invalid gains")
    arrays = [torch.tensor(t, device=device) for t in (g, *regenerate(kind, g.shape[1]))]
    out = []
    for batch in p.split(256):
        x = batch[:, None].float()/256.
        if arch.startswith("deskew_"):
            x = center(x)
        if views == 1:
            scores = logits(x, *arrays, arch)
        else:
            padded = F.pad(x, (1, 1, 1, 1))
            scores = sum(logits(padded[:, :, i:i+28, j:j+28], *arrays, arch)
                         for i in range(3) for j in range(3)) / 9
        out.append(scores)
    return torch.cat(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("gains", type=Path)
    cli.add_argument("images", type=Path, help="N x 28 x 28 uint8 .npy")
    cli.add_argument("--arch", required=True, help="Spatial architecture from run.json")
    cli.add_argument("--kind", required=True, choices=["sign", "analytic", "random"])
    cli.add_argument("--views", type=int, default=1, choices=[1, 9])
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    outputs = predict(np.load(args.images, allow_pickle=False), args.gains.read_bytes(),
                      arch=args.arch, kind=args.kind, views=args.views, device=args.device)
    print(*outputs.argmax(1).tolist())
