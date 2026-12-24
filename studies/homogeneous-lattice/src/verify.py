"""Independent replay with explicit toroidal shifts and FP64 matrix products."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from predict import predict
from train import DATA, load_data


def explicit(x, folder, device):
    # Rebuild the update from the run record without importing the training forward pass.
    m = json.loads((folder/'run.json').read_text(encoding='utf8'))['config']
    c, b = m['channels'], m['patch']
    n = 28//b
    k = m['learned']
    raw = np.fromfile(folder/'initial.f32', dtype='<f4').reshape(k, n, n)
    p = torch.tensor(raw, device=device, dtype=torch.float64).permute(1, 2, 0)
    rng = np.random.default_rng(m['rule_seed'])
    coeff = rng.normal(size=(c, c, 3, 3)) * (m['gain']/np.sqrt(c*9))
    weights = torch.tensor(coeff.astype('<f4'), device=device, dtype=torch.float64)
    shifts = [(i, j, weights[:, :, i, j].T.contiguous()) for i in range(3) for j in range(3)]
    result = []
    for batch in x.split(256):
        field = torch.zeros(len(batch), n, n, c, dtype=torch.float64, device=device)
        field[..., :b*b] = 2*batch.reshape(-1, n, b, n, b).transpose(2, 3).reshape(-1, n, n, b*b)
        field[..., -k:] = p
        for _ in range(m['ticks']):
            new = torch.zeros_like(field)
            for i, j, w in shifts:
                adjacent = torch.roll(field, shifts=(1-i, 1-j), dims=(1, 2))
                new.view(-1, c).addmm_(adjacent.view(-1, c), w)
            field = torch.tanh(new)
        result.append(field[:, n//2, n//2, :10].argmax(1))
    return torch.cat(result).cpu().numpy()


def verify(root, data, device):
    selected = json.loads((root/'selection.json').read_text(encoding='utf8'))['selected']
    expected = json.loads((root/'metrics.json').read_text(encoding='utf8'))['runs']
    x, y = load_data(data, device, 'test')
    pixels = (x[:, 0]*255).round().byte().cpu().numpy()
    labels = y.cpu().numpy()
    checks = {}
    for key in ('primary', 'compact', 'one_pixel_per_site'):
        name = selected[key]
        folder = root/'validation'/name
        normal = predict(folder, pixels, device)
        double = explicit(x, folder, device)
        correct = int((normal == labels).sum())
        if correct != expected[name]['test']['correct']:
            raise ValueError(f'Could not reproduce {name}')
        checks[name] = dict(n=len(y), fp32_correct=correct, fp64_correct=int((double == labels).sum()),
                            different=int((normal != double).sum()))
        print(name, checks[name], flush=True)
    return checks


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results'))
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    checks = verify(args.root, args.data, args.device)
    if args.save:
        args.save.write_text(json.dumps(checks, indent=2)+'\n', encoding='utf8')
