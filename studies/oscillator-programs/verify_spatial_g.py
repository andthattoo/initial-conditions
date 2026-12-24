"""Independent FP32 inference for the spatial controls of Experiment 24.

The verifier has no training-code dependencies. Each hidden stage first
transports channels, then applies one matrix at every output position.
"""
import torch
import torch.nn.functional as F


def _normalize(x, axes):
    centered = x - x.mean(dim=axes, keepdim=True)
    variance = centered.square().mean(dim=axes, keepdim=True)
    return centered * torch.rsqrt(variance + 1e-5)


def _shift(x):
    """Gather neighboring input sites. Out-of-image samples are zero."""
    h, w = x.shape[2:]
    padded = F.pad(x, (1, 1, 1, 1))
    parts = [x[:, :8]]
    start = 8
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if (dy, dx) == (0, 0):
                continue
            row, col = 1 + dy, 1 + dx
            parts.append(padded[:, start:start+3, row:row+h, col:col+w])
            start += 3
    return torch.cat(parts, dim=1)


def _activate(x):
    return x * torch.sigmoid(x)


@torch.no_grad()
def logits(x, g, u, v, arch):
    """Score pixel/256 images. For deskew_* names, pass preprocessed images."""
    arch = arch.removeprefix("deskew_")
    smooth = arch.startswith("smooth_")
    arch = arch.removeprefix("smooth_")
    if arch not in ("shift", "local"):
        raise ValueError("Unknown spatial architecture")
    if x.ndim != 4 or x.shape[1] != 1 or min(x.shape[2:]) < 4:
        raise ValueError("Expected one-channel images at least 4x4")
    if (g.ndim != 2 or g.shape[0] != 10 or not g.shape[1]
            or u.shape != (32, g.shape[1]) or v.shape != u.shape):
        raise ValueError("Expected G, U, V of shapes (10,R), (32,R), (32,R)")
    if any(t.dtype != torch.float32 or t.device != x.device for t in (x, g, u, v)):
        raise ValueError("Use float32 tensors on the same device")
    blocks = torch.einsum("br,ir,jr->bij", g, u, v)

    # Row-major 5x5 patches with one pixel of padding reduce each side by 2.
    padded = F.pad(x[:, 0], (1, 1, 1, 1))
    patches = padded.unfold(1, 5, 1).unfold(2, 5, 1).flatten(-2)
    state = (patches @ blocks[0, :, :25].T).permute(0, 3, 1, 2).contiguous()
    axes = (1, 2, 3)
    def reduce(t):
        if smooth:
            a = t.unfold(2, 2, 1).unfold(3, 2, 1).amax((-2, -1))
            return F.avg_pool2d(a, 2, ceil_mode=True)
        return F.max_pool2d(t, 2, ceil_mode=True)

    state = reduce(_activate(_normalize(state, axes)))
    for stage in range(1, 9):
        moved = _shift(state)
        mixed = (blocks[stage] @ moved.flatten(2)).reshape_as(state)
        z = _normalize(mixed, axes)
        if arch == "local":
            z = z + 0.5 * state
        state = _activate(z)
        if stage in (3, 6):
            state = reduce(state)
    summary = _normalize(state.mean(dim=(2, 3)), (1,))
    return 2.5 * (summary @ blocks[9, :10].T)
