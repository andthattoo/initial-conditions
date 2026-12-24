"""Spatial control for Experiment 24. Ten maps share the same frozen U,V."""
import numpy as np
from scipy.linalg import hadamard
import torch
import torch.nn.functional as F

import fixed_basis


def basis(kind, rank, arch):
    if kind == "learned":
        raise ValueError("This spatial control takes no MNIST-trained basis")
    if kind != "sign":
        return fixed_basis.basis(kind, rank)
    if not 1 <= rank <= 96:
        raise ValueError("The fixed sign basis has 96 columns")
    rng = np.random.default_rng(24001)
    h = hadamard(32).astype(np.float32)

    def signed():
        a = h[rng.permutation(32)][:, rng.permutation(32)]
        return a * rng.choice([-1., 1.], size=(32, 1)).astype(np.float32)

    first = signed()
    return tuple(np.hstack((first, signed(), signed()))[:, :rank].copy() for _ in range(2))


def deskew(x):
    """Center the ink and cancel its horizontal shear, per image."""
    axis = torch.arange(28, dtype=x.dtype, device=x.device) - 13.5
    i, j = axis[None, None, :, None], axis[None, None, None, :]

    def total(t):
        return t.sum((-2, -1), keepdim=True)

    mass = total(x).clamp_min(1e-6)
    cx, cy = total(x*j)/mass, total(x*i)/mass
    slope = total(x*(j-cx)*(i-cy))/total(x*(i-cy).square()).clamp_min(1e-6)
    source = torch.cat((cx+j+slope*i, (cy+i).expand_as(x)), dim=1)
    return F.grid_sample(x, source.permute(0, 2, 3, 1)/14., align_corners=False)


def prepare(x, arch):
    if arch.startswith("deskew_"):
        return torch.cat([deskew(batch) for batch in x.split(1024)])
    return x


def forward_fn(arch, device):
    arch = arch.removeprefix("deskew_")
    smooth = arch.startswith("smooth_")
    arch = arch.removeprefix("smooth_")
    if arch not in ("shift", "local"):
        raise ValueError(f"Unknown spatial rule {arch}")
    # Depthwise shifts: eight stationary channels, three per offset.
    offsets = [4]*8 + [k for k in range(9) if k != 4 for _ in range(3)]
    shifter = torch.eye(9, device=device)[offsets].reshape(1, 32, 3, 3)
    gpu = torch.device(device).type == "cuda"

    def pool(x):
        if smooth:
            return F.avg_pool2d(F.max_pool2d(x, 2, stride=1), 2, ceil_mode=True)
        return F.max_pool2d(x, 2, ceil_mode=True)

    def forward(x, blocks):
        # Use mixed precision only for convolution kernels during GPU training.
        fast = gpu and torch.is_grad_enabled()
        dtype = torch.float16 if fast else torch.float32
        w0 = blocks[0, :, :25].reshape(32, 1, 5, 5)
        kernels = blocks[1:9, :, :, None, None] * shifter
        if fast:
            x = x.contiguous(memory_format=torch.channels_last).to(dtype)
            w0 = w0.contiguous(memory_format=torch.channels_last).to(dtype)
            kernels = kernels.permute(0, 1, 3, 4, 2).contiguous().to(dtype).permute(0, 1, 4, 2, 3)
        x = F.conv2d(x, w0, padding=1)
        x = F.silu(F.group_norm(x, 1))
        x = pool(x)
        for k in range(8):
            h = F.conv2d(x, kernels[k], padding=1)
            h = F.group_norm(h, 1)
            x = F.silu(h) if arch == "shift" else F.silu(h + .5*x)
            if k in (2, 5):
                x = pool(x)
        summary = F.layer_norm(x.float().mean((2, 3)), (32,))
        return 2.5 * (summary @ blocks[9, :10].T)
    return forward
