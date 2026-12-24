"""Fit only an initial condition, using the official training split only."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from lattice import Config, Lattice

DATA = Path(__file__).resolve().parents[2] / 'oscillator-programs/runs/mnist_21/mnist.npz'
DIGEST = '731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'


def load_data(path, device, split):
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('Unexpected MNIST archive')
    with np.load(path, allow_pickle=False) as data:
        x = torch.tensor(data['x_' + split], device=device, dtype=torch.float32)[:, None] / 255.
        y = torch.tensor(data['y_' + split], device=device, dtype=torch.long)
    return x, y


def jitter(x, amount):
    if not amount:
        return x
    a = (2 * torch.rand(len(x), 6, device=x.device) - 1) * amount
    angle = a[:, 0] * .18
    s, c = angle.sin(), angle.cos()
    theta = torch.stack([c + .08*a[:, 1], s + .09*a[:, 2], .1*a[:, 3],
                         -s, c + .08*a[:, 4], .1*a[:, 5]], 1).view(-1, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


@torch.no_grad()
def score(net, program, x, y, ticks=None):
    logits = torch.cat([net(batch, program, ticks) for batch in x.split(256)])
    if not torch.isfinite(logits).all():
        raise ValueError('Non-finite scores')
    return dict(correct=int((logits.argmax(1) == y).sum()), n=len(x),
                loss=F.cross_entropy(logits, y).item())


def train(args):
    cfg = Config(**{name: getattr(args, name) for name in Config.__annotations__})
    device = torch.device(args.device)
    gpu = device.type == 'cuda'
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    x, y = load_data(args.data, device, 'train')
    train_x, train_y, dev_x, dev_y = x[:50000], y[:50000], x[50000:], y[50000:]
    net = Lattice(cfg).to(device, memory_format=torch.channels_last)
    assert not list(net.parameters())
    initial = np.random.default_rng(args.seed).normal(0, .1, net.shape).astype(np.float32)
    p = torch.nn.Parameter(torch.tensor(initial, device=device))
    lr = torch.tensor(args.lr * .2, device=device)
    optimizer = torch.optim.Adam([p], lr=lr, fused=gpu, capturable=gpu)
    avg = p.detach().clone()
    history = []
    folder = args.out
    folder.mkdir(exist_ok=True, parents=True)
    best = None
    clock = perf_counter()
    print(folder, cfg, p.numel(), 'learned values', flush=True)

    def update():
        optimizer.zero_grad(set_to_none=True)
        idx = torch.randint(0, len(train_x), (args.batch,), device=device)
        images = jitter(train_x.index_select(0, idx), args.augment)
        with torch.autocast('cuda', dtype=torch.float16, enabled=gpu):
            pred = net(images, p)
        loss = F.cross_entropy(pred.float(), train_y.index_select(0, idx))
        loss.backward()
        optimizer.step()
        avg.lerp_(p.detach(), .045)
        return loss

    def checkpoint(step):
        nonlocal best
        m = score(net, avg, dev_x, dev_y)
        history.append(dict(step=step, **m))
        if best is None or (m['correct'], -m['loss']) > (best[0], -best[1]):
            best = (m['correct'], m['loss'], step, avg.detach().cpu().clone())
        print(step, m['correct'], round(m['loss'],4), 'norm', round(float(avg.norm()),2),
              'seconds', round(perf_counter()-clock,2), flush=True)

    checkpoint(0)
    warmup = 4
    if gpu:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                update()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            final = update()
    else:
        for _ in range(warmup):
            update()
    for i in range(args.steps):
        if i % 10 == 0:
            progress = i / args.steps
            lr.fill_(args.lr * min(1., .2 + 20*progress) * (.02+.98*np.cos(progress*np.pi/2)**2))
        if gpu:
            graph.replay()
        else:
            final = update()
        if (i+1) % max(1, args.steps//10) == 0 or i+1 == args.steps:
            checkpoint(i+1)
    if not torch.isfinite(final):
        raise ValueError('Non-finite training loss')
    payload = best[3].numpy().astype('<f4').tobytes()
    (folder/'initial.f32').write_bytes(payload)
    report = dict(config=asdict(cfg), seed=args.seed, batch=args.batch, warmup_steps=warmup,
                  steps=args.steps, lr=args.lr, augment=args.augment, learned=p.numel(),
                  bytes=len(payload), sha256=sha256(payload).hexdigest(),
                  kernel_sha256=sha256(net.kernel.cpu().numpy().tobytes()).hexdigest(),
                  train=len(train_x), validation=len(dev_x), mnist_sha256=DIGEST,
                  torch=torch.__version__, numpy=np.__version__,
                  device=torch.cuda.get_device_name(device) if gpu else 'cpu',
                  history=history, selected_step=best[2], selected_correct=best[0],
                  seconds=perf_counter()-clock)
    (folder/'run.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--out', type=Path, required=True)
    for name, kind in Config.__annotations__.items():
        parser.add_argument('--'+name.replace('_','-'), type=kind, default=getattr(Config(), name))
    parser.add_argument('--augment', type=float, default=.65)
    parser.add_argument('--lr', type=float, default=.035)
    parser.add_argument('--seed', type=int, default=28101)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--steps', type=int, default=2000)
    train(parser.parse_args())
