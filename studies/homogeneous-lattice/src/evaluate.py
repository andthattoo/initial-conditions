"""Evaluate only after validation selection. The official test split is read here."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from predict import restore
from replicate import select
from train import DATA, load_data
from test_lattice import independent_scores


def summarize(logits, labels):
    guesses = logits.argmax(1)
    cm = torch.bincount(labels*10+guesses, minlength=100).reshape(10, 10)
    return dict(correct=int((guesses == labels).sum()), n=len(labels),
                confusion=cm.cpu().tolist())


@torch.no_grad()
def diagnostics(net, p, x, y):
    """All interventions keep weights and readout fixed. Each starts from scratch."""
    cfg = net.cfg
    k = cfg.learned
    rng = np.random.default_rng(28300)
    order = torch.tensor(rng.permutation(cfg.side**2), device=p.device)
    shuffled = p.flatten(1).index_select(1, order).view_as(p)
    random = torch.tensor(rng.normal(size=net.shape), dtype=p.dtype, device=p.device)
    random *= p.norm()/random.norm()
    alternatives = {'zero':torch.zeros_like(p), 'random_norm_matched':random,
                    'shuffle_sites':shuffled}
    batches = x.split(256)
    result = {}
    for mode, field in alternatives.items():
        logits = torch.cat([net(batch, field) for batch in batches])
        result[mode] = int((logits.argmax(1) == y).sum())

    # After each non-final tick, replace the channels that originally held P
    # with those channels from an image-free trajectory, at that same tick.
    blank = net.initial(x[:1]*0, p)
    template = []
    for _ in range(cfg.ticks-1):
        blank = net.step(blank)
        template.append(blank[:, -k:])
    clamped = []
    for batch in batches:
        h = net.initial(batch, p)
        for ref in template:
            h = net.step(h)
            h[:, -k:] = ref
        clamped.append(net.read(net.step(h)))
    result['clamp_to_blank'] = int((torch.cat(clamped).argmax(1) == y).sum())
    first = net.step(net.initial(x[:256], p))
    feedback = first[:, -k:] - template[0]
    result['first_tick_input_effect_rms_256'] = float(feedback.square().mean().sqrt())
    return result


@torch.no_grad()
def run(folder, x, y, details):
    net, p, record = restore(folder, x.device)
    ticks = net.cfg.ticks
    outputs = []
    by_tick = torch.zeros(ticks+3, dtype=torch.long, device=y.device)
    for batch, labels in zip(x.split(256), y.split(256)):
        h = net.initial(batch, p)
        for tick in range(ticks+3):
            logits = net.read(h)
            by_tick[tick] += (logits.argmax(1) == labels).sum()
            if tick == ticks:
                outputs.append(logits)
            if tick < ticks+2:
                h = net.step(h)
    scores = torch.cat(outputs)
    if not torch.isfinite(scores).all():
        raise ValueError('Non-finite predictions')
    result = dict(state_sha256=record['sha256'], learned=p.numel(), fixed=net.kernel.numel(),
                  ticks=ticks, test=summarize(scores, y), correct_by_tick=by_tick.cpu().tolist())
    ref = independent_scores(x[:32].cpu().numpy(), p.cpu().numpy(), net.cfg)
    pred = scores[:32].cpu().numpy()
    result['numpy_32'] = dict(changed=int((pred.argmax(1) != ref.argmax(1)).sum()),
                              max_error=float(np.abs(pred-ref).max()))
    if details:
        result['controls'] = diagnostics(net, p, x, y)
    print(folder.name, result['test']['correct'], 'of', len(y),
          result.get('controls', {}), result['numpy_32'], flush=True)
    return result


def evaluate(root, data, device):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    plan_path = root/'selection.json'
    plan = json.loads(plan_path.read_text(encoding='utf8'))
    if plan != json.loads(json.dumps(select(root))):
        raise ValueError('Validation choices changed')
    names = list(dict.fromkeys(plan['selected'].values()))
    folders = [(name, root/'validation'/name, True) for name in names]
    for name in plan['repeats']:
        for rule_seed, seed in plan['repeat_seeds']:
            key = f'{name}_{rule_seed}_{seed}'
            folders.append((key, root/'repeats'/key, False))
    for key, folder, primary in folders:
        _, _, m = restore(folder, 'cpu')
        if primary and m['sha256'] != plan['validation'][key]['sha256']:
            raise ValueError('State changed after selection')
        best = max(m['history'], key=lambda row: (row['correct'], -row['loss']))
        if (m['selected_step'], m['selected_correct']) != (best['step'], best['correct']):
            raise ValueError('Wrong validation checkpoint')
    x, y = load_data(data, device, 'test')
    results = {key: run(folder, x, y, primary) for key, folder, primary in folders}
    metrics = dict(selection_sha256=sha256(plan_path.read_bytes()).hexdigest(),
                   n=len(y), precision='FP32, TF32 disabled', runs=results)
    (root/'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False)+'\n', encoding='utf8')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/comparison'))
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    evaluate(args.root, args.data, args.device)
