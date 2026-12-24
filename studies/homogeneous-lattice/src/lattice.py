"""An autonomous local rule. The only task-specific tensor is the initial field."""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Config:
    patch: int = 4
    channels: int = 64
    learned: int = 16
    ticks: int = 7
    gain: float = 1.4
    rule_seed: int = 28001

    @property
    def side(self):
        return 28 // self.patch


class Lattice(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c = cfg.channels
        if (cfg.patch <= 0 or cfg.learned <= 0 or cfg.ticks < 2 or 28 % cfg.patch
                or c < max(10, cfg.patch**2 + cfg.learned)):
            raise ValueError("Invalid patch or field shape")
        rng = np.random.default_rng(cfg.rule_seed)
        k = rng.standard_normal((c, c, 3, 3)) * (cfg.gain / np.sqrt(9*c))
        self.register_buffer("kernel", torch.tensor(k, dtype=torch.float32))

    @property
    def shape(self):
        return (self.cfg.learned, self.cfg.side, self.cfg.side)

    def initial(self, images, program):
        if tuple(program.shape) != self.shape or tuple(images.shape[1:]) != (1, 28, 28):
            raise ValueError("Expected (N,1,28,28) grayscale images and one matching program")
        # Nonoverlapping, lossless rearrangement of raw pixels. No learned encoder.
        x = F.pixel_unshuffle(images, self.cfg.patch) * 2
        if self.cfg.channels > x.shape[1] + program.shape[0]:
            x = F.pad(x, (0, 0, 0, 0, 0, self.cfg.channels - x.shape[1] - program.shape[0]))
        h = torch.cat((x, program.unsqueeze(0).expand(len(x), -1, -1, -1)), 1)
        return h.contiguous(memory_format=torch.channels_last)

    def step(self, h):
        padded = F.pad(h, (1, 1, 1, 1), mode="circular")
        return torch.tanh(F.conv2d(padded, self.kernel))

    @staticmethod
    def read(h):
        m = h.shape[-1] // 2
        return 5 * h[:, :10, m, m].float()

    def forward(self, images, program, ticks=None):
        h = self.initial(images, program)
        for _ in range(self.cfg.ticks if ticks is None else ticks):
            h = self.step(h)
        return self.read(h)
