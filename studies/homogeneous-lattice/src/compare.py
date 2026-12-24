"""Repeat the validation-only comparison. Run from the study directory."""
from argparse import Namespace, ArgumentParser
from pathlib import Path
import torch

from train import DATA, train

# Name, patch size, total channels, initial-state channels, ticks, gain, steps, lr, augmentation.
PILOTS = [
    ('compact', 4, 64, 16, 7, 1.4, 4000, .04, .65),
    ('wide', 4, 64, 48, 7, 1.4, 4000, .04, .65),
    ('wide128', 4, 128, 112, 7, 1.4, 4000, .04, .65),
    ('fine', 2, 32, 28, 10, 1.4, 3500, .04, .65),
    ('fine784', 2, 32, 4, 10, 1.4, 3500, .04, .65),
    ('slow', 4, 64, 16, 10, 1.15, 3500, .04, .65),
    ('fast', 4, 64, 16, 5, 1.7, 3500, .04, .65),
]

# Scale and resolution checks motivated by the first validation runs.
FOLLOWUP = [
    ('small32', 4, 32, 16, 8, 1.5, 5500, .04, .6),
    ('compact12', 4, 64, 16, 12, 1.55, 5500, .04, .6),
    ('fine64', 2, 64, 60, 11, 1.5, 6500, .032, .8),
    ('pixel', 1, 16, 15, 14, 1.4, 3800, .035, .6),
    ('pixel784', 1, 16, 1, 14, 1.4, 3200, .04, .6),
]


def fit(row, root, data, rule_seed=28001, seed=28101, device='cuda'):
    name, patch, channels, learned, ticks, gain, steps, lr, augment = row
    if rule_seed != 28001 or seed != 28101:
        name += f'_{rule_seed}_{seed}'
    cfg = Namespace(patch=patch, channels=channels, learned=learned, ticks=ticks,
                    rule_seed=rule_seed, gain=gain, steps=steps, lr=lr, augment=augment,
                    seed=seed, batch=128, out=root/name, data=data, device=device)
    return train(cfg)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--out', type=Path, default=Path('runs/comparison/validation'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--group', choices=('pilot', 'followup'), default='pilot')
    args = parser.parse_args()
    for row in (PILOTS if args.group == 'pilot' else FOLLOWUP):
        fit(row, args.out, args.data, device=args.device)
