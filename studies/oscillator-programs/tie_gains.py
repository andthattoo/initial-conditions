"""Experiment 26. Project three programs onto shared gain coordinates and refit."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

import fixed_basis
import shared_data
import spatial_g
import switch_g
import train_g_only as original
from train_shared_g import OUT as SOURCE, UV, digest

OUT = Path("results/gains_26")
SOURCE_SHA = "dfd25ecb9ce712dad49e0145e0efaaa41f0a4da3590365e8da15d8245cf34db7"
ARCH = "deskew_smooth_shift"


def source():
    raw = (SOURCE/"programs.bin").read_bytes()
    if digest(raw) != SOURCE_SHA:
        raise ValueError("Expected Experiment 25's primary bundle")
    return np.frombuffer(raw, "<f4").copy().reshape(3, 10, 96)


def mask_for(g, count, random=False):
    """Select coordinates with the least squared error when tied across tasks."""
    if not 0 <= count <= 960:
        raise ValueError(count)
    error = g.astype(np.float64).var(axis=0).ravel()
    order = np.random.default_rng(26001).permutation(960) if random else np.argsort(error, kind="stable")
    mask = np.zeros(960, dtype=bool)
    mask[order[:count]] = True
    return mask.reshape(10, 96)


def project(g, mask):
    """Common part first, then three private parts in task order."""
    params = np.concatenate([g[:, mask].mean(axis=0), g[:, ~mask].ravel()])
    index = np.empty((3, 10, 96), np.int64)
    index[:, mask] = np.arange(mask.sum())
    index[:, ~mask] = np.arange(mask.sum(), len(params)).reshape(3, -1)
    return params, index


def datasets(device):
    data = [original.splits(device)] + [shared_data.training_split(task, device)[0]
                                      for task in switch_g.TASKS[1:]]
    return [(spatial_g.prepare(a, ARCH), b, spatial_g.prepare(c, ARCH), d)
            for a, b, c, d in data]


def fit(data, count, steps, batch, lr, seed, random_mask, folder):
    device = data[0][0].device
    torch.manual_seed(seed)
    g = source()
    mask = mask_for(g, count, random_mask)
    packed, index = project(g, mask)
    teacher = torch.tensor(g, device=device)
    index = torch.tensor(index, device=device)
    unit = .06
    coefficients = torch.nn.Parameter(torch.tensor(packed/unit, device=device))
    gpu = device.type == "cuda"
    eta = torch.tensor(lr*.05, device=device)
    optim = torch.optim.Adam([coefficients], lr=eta, fused=gpu, capturable=gpu)
    avg = coefficients.detach().clone()
    u, v = spatial_g.basis("sign", 96, ARCH)
    if fixed_basis.digest(u, v) != UV or coefficients.numel() != 2880-2*count:
        raise AssertionError("Wrong substrate or gain count")
    u, v = torch.tensor(u, device=device), torch.tensor(v, device=device)
    forward = spatial_g.forward_fn(ARCH, device)
    maps = [original.make_maps(t, u, v) for t in teacher]
    path = folder / (("random" if random_mask else "near")+str(count))
    path.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    history = []

    @torch.no_grad()
    def check(i):
        current = avg[index]*unit
        row = [original.evaluate(forward, task[2:], original.make_maps(w, u, v))
               for task, w in zip(data, current)]
        counts, losses = zip(*row)
        if not np.isfinite(losses).all():
            raise ArithmeticError("Nonfinite validation")
        history.append(dict(step=i, correct=counts, loss=losses))
        (path/f"step{i}.bin").write_bytes(current.cpu().numpy().astype("<f4").tobytes())

    def update():
        optim.zero_grad(set_to_none=True)
        weights = coefficients[index]*unit
        cost = 0.
        temperature = 2.
        for t, (x, y, _, _) in enumerate(data):
            idx = torch.randint(len(x), (batch,), device=device)
            images = original.affine(x.index_select(0, idx), .75, .5)
            target = forward(images, maps[t])
            pred = forward(images, original.make_maps(weights[t], u, v))
            soft = F.kl_div(F.log_softmax(pred/temperature, 1),
                            F.softmax(target/temperature, 1), reduction="batchmean")*temperature**2
            hard = F.cross_entropy(pred, y.index_select(0, idx))
            cost = cost + (.6*hard+.4*soft)/3
        cost.backward()
        optim.step()
        avg.lerp_(coefficients.detach(), .035)
        return cost

    check(0)
    if gpu:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                update()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            final = update()
    else:
        for _ in range(5):
            update()
    for i in range(steps):
        if i % 20 == 0:
            progress = i/steps
            eta.fill_(lr*min(1., .05+progress*20)*(.02+.98*np.cos(progress*np.pi/2)**2))
        if gpu:
            graph.replay()
        else:
            final = update()
        if (i+1) % max(steps//5, 1) == 0 or i == steps-1:
            check(i+1)
    if not torch.isfinite(final) or fixed_basis.digest(u.cpu().numpy(), v.cpu().numpy()) != UV:
        raise ArithmeticError("Unstable fit or changed basis")
    info = dict(count=int(count), free=coefficients.numel(), random_mask=random_mask,
                seed=seed, steps=steps, warmup_steps=5, batch_per_task=batch, lr=lr,
                source_sha256=SOURCE_SHA, basis_sha256=UV, history=history)
    (path/"run.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
    print(path.name, "validation", [r["correct"] for r in history],
          "seconds", round(perf_counter()-t0, 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--counts", nargs="+", type=int, default=[240, 480, 720, 0])
    cli.add_argument("--random-mask", action="store_true")
    cli.add_argument("--seed", type=int, default=26002)
    cli.add_argument("--steps", type=int, default=6000)
    cli.add_argument("--lr", type=float, default=.011)
    cli.add_argument("--batch", type=int, default=96)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--folder", type=Path, default=OUT/"fits")
    args = cli.parse_args()
    splits = datasets(args.device)
    for k in args.counts:
        fit(splits, k, args.steps, args.batch, args.lr, args.seed, args.random_mask, args.folder)
