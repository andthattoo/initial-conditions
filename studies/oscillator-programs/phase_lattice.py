"""An autonomous oscillator program and a fixed square-law image circuit.

Standalone runtime for Experiment 27. No training modules or source program
decoder are needed. Images in a minibatch see the same point on the orbit.
"""
import argparse
import math
import struct
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SHAPE = (5, 2, 96)


def initial_state(payload, device="cpu", dtype=torch.float64, pairs=5):
    """Load positions and quadratures once, in pair-major order."""
    if pairs not in (4, 5) or len(payload) != pairs*2*96*4:
        raise ValueError("Expected 4 or 5 real oscillator pairs per mode, stored as FP32")
    a = np.frombuffer(payload, "<f4").copy().reshape(pairs, 2, 96)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite initial state")
    return torch.tensor(a, device=device, dtype=dtype)


def table_state(payload, slot, device="cpu", dtype=torch.float64):
    """Expand only one oscillator initial state from a shared 8-bit state archive."""
    if len(payload) != 3404 or payload[:8] != struct.pack("<4sBBH", b"PH27", 5, 3, 256):
        raise ValueError("Invalid phase table")
    if slot not in (0, 1, 2) or zlib.crc32(payload[:-4]) != struct.unpack("<I", payload[-4:])[0]:
        raise ValueError("Incorrect program slot or damaged phase table")
    levels = np.frombuffer(payload, "<f2", count=256, offset=8)
    index = np.frombuffer(payload, np.uint8, count=960, offset=520+slot*960)
    return initial_state(levels[index].astype("<f4").tobytes(), device, dtype)


def signs():
    """Two public, data-independent signed Hadamard banks."""
    rng = np.random.default_rng(24001)
    h = np.ones((1, 1), np.float32)
    for _ in range(5):
        h = np.block([[h, h], [h, -h]])

    def bank():
        w = h[rng.permutation(32)][:, rng.permutation(32)]
        return w * rng.choice([-1., 1.], size=(32, 1)).astype(np.float32)
    common = bank()
    return tuple(np.hstack((common, bank(), bank())) for _ in range(2))


def rotations(state):
    angles = (2*torch.arange(len(state), device=state.device, dtype=torch.float64)+1)*(math.pi/10)
    return angles.cos().to(state.dtype)[:, None], angles.sin().to(state.dtype)[:, None]


def advance(state, turning=None):
    """One clock tick. All 96 pairs in each band rotate autonomously."""
    c, s = rotations(state) if turning is None else turning
    a, b = state.unbind(1)
    return torch.stack((c*a-s*b, s*a+c*b), dim=1)


def mixer(x, state):
    """Fixed local nonlinearity. Couple each position to the input before summing."""
    y = (x/128).unsqueeze(-2)
    a = state[:, 0, :]
    return 32*((a+y).square()-(a-y).square()).sum(-2)


def center(x):
    axis = torch.arange(28, dtype=x.dtype, device=x.device)-13.5
    i, j = axis[None, None, :, None], axis[None, None, None, :]
    def total(t):
        return t.sum((-2, -1), keepdim=True)
    mass = total(x).clamp_min(1e-6)
    cx, cy = total(x*j)/mass, total(x*i)/mass
    slope = total(x*(j-cx)*(i-cy))/total(x*(i-cy).square()).clamp_min(1e-6)
    grid = torch.cat((cx+j+slope*i, (cy+i).expand_as(x)), dim=1)
    return F.grid_sample(x, grid.permute(0, 2, 3, 1)/14., align_corners=False)


def move(x):
    """Stationary first eight channels and three channels from each neighbor."""
    p = F.pad(x, (1, 1, 1, 1))
    h, w = x.shape[2:]
    parts = [x[:, :8]]
    ch = 8
    for dy in range(3):
        for dx in range(3):
            if (dy, dx) == (1, 1):
                continue
            parts.append(p[:, ch:ch+3, dy:dy+h, dx:dx+w])
            ch += 3
    return torch.cat(parts, dim=1).permute(0, 2, 3, 1)


def field(x, state, fixed, polarity=1, frozen=False):
    """Ten samples of the same mixer with fixed feature routing and pooling."""
    u, v, turning = fixed
    for tick in range(10):
        if tick == 0:
            patches = F.pad(x[:, 0], (1, 1, 1, 1)).unfold(1, 5, 1).unfold(2, 5, 1)
            signal = patches.flatten(-2) @ v[:25]
        elif tick == 9:
            signal = F.layer_norm(x.mean((2, 3)), (32,)) @ v
        else:
            signal = move(x) @ v
        interaction = mixer(signal*polarity, state)
        if not frozen:
            state = advance(state, turning)
        if tick == 9:
            return 2.5*(interaction @ u[:10].T), state
        x = (interaction @ u.T).permute(0, 3, 1, 2).contiguous()
        x = F.silu(F.group_norm(x, 1))
        if tick in (0, 3, 6):
            x = F.avg_pool2d(F.max_pool2d(x, 2, stride=1), 2, ceil_mode=True)


def fixed_law(state):
    u, v = [torch.tensor(a, dtype=state.dtype, device=state.device) for a in signs()]
    return u, v, rotations(state)


def validate(pixels, state):
    if (pixels.dtype != torch.uint8 or pixels.ndim != 3 or tuple(pixels.shape[1:]) != (28, 28)
            or not len(pixels) or pixels.device != state.device):
        raise ValueError("Expected uint8 pixels of shape (N,28,28) on the state device")
    if tuple(state.shape) not in (SHAPE, (4, 2, 96)) or state.dtype not in (torch.float32, torch.float64):
        raise ValueError("Invalid oscillator state")


@torch.no_grad()
def score(pixels, state, polarity=1, *, frozen=False, fixed=None):
    """Start at a frame boundary and consume a minibatch in lockstep."""
    validate(pixels, state)
    if polarity not in (1, -1):
        raise ValueError("Expected a clock sign")
    constants = fixed_law(state) if fixed is None else fixed
    x = center(pixels[:, None].to(state.dtype)/256.)
    return field(x, state, constants, polarity, frozen)


class Machine:
    """Hold only evolving state, a one-bit clock and task-independent constants."""
    def __init__(self, state):
        self.state = state.detach().clone()
        self.polarity = 1
        self.fixed = fixed_law(self.state)

    @torch.no_grad()
    def read(self, pixels):
        result, self.state = score(pixels, self.state, self.polarity, fixed=self.fixed)
        self.polarity *= -1
        return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("state", type=Path)
    cli.add_argument("images", type=Path, help="N x 28 x 28 uint8 .npy")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--pairs", type=int, default=5, choices=[4, 5])
    cli.add_argument("--slot", type=int, choices=[0, 1, 2], help="For the PH27 state codebook only")
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument("--float32", action="store_true")
    args = cli.parse_args()
    dtype = torch.float32 if args.float32 else torch.float64
    if args.slot is None:
        machine = Machine(initial_state(args.state.read_bytes(), args.device, dtype, args.pairs))
    else:
        machine = Machine(table_state(args.state.read_bytes(), args.slot, args.device, dtype))
    images = torch.as_tensor(np.load(args.images, allow_pickle=False), device=args.device)
    print(*torch.cat([machine.read(b) for b in images.split(args.batch)]).argmax(1).tolist())
