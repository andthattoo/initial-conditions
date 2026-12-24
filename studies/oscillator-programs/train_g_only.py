"""Experiment 24. Train one mixing matrix with a frozen interaction basis."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.fft import dct
import torch
import torch.nn.functional as F

import fixed_basis
from fit_frequency_law import forward_torch
from mnist_teacher import DATA, DIGEST
from packed_mnist import frequencies

OUT = Path("results/mnist_24")


def splits(device):
    # The official test arrays are never requested during optimization.
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected MNIST archive")
    with np.load(DATA, allow_pickle=False) as ds:
        x = torch.as_tensor(ds["x_train"], dtype=torch.float32, device=device)[:, None]/256.
        y = torch.as_tensor(ds["y_train"], dtype=torch.long, device=device)
    return x[:50000], y[:50000], x[50000:], y[50000:]


def affine(x, amount, warp=0.):
    """Random rotations, shifts, zoom and shear. No learned augmentation parameters."""
    if amount == 0 and not warp:
        return x
    a = (torch.rand((len(x), 6), device=x.device)*2-1)*amount
    t = a[:, 0]*.18
    c, s = t.cos(), t.sin()
    theta = torch.stack([c*(1+.1*a[:, 1]), s+.08*a[:, 3], a[:, 4]/10,
                         -s, c*(1+.1*a[:, 2]), a[:, 5]/10], dim=1)
    grid = F.affine_grid(theta.view(-1, 2, 3), x.shape, align_corners=False)
    if warp:
        # Smooth random local displacements. "warp" is in input pixels.
        field = torch.randn(len(x), 2, 4, 4, device=x.device)
        grid = grid + (warp/14)*F.interpolate(
            field, size=(28, 28), mode="bicubic", align_corners=False).permute(0, 2, 3, 1)
    return F.grid_sample(x, grid, align_corners=False)


def flat_forward(device):
    basis = torch.as_tensor(dct(np.eye(28), norm="ortho", axis=0), dtype=torch.float32, device=device)
    indices = torch.as_tensor(frequencies()[:192], device=device)

    def forward(x, blocks):
        modes = (basis @ x[:, 0] @ basis.T).flatten(1).index_select(1, indices)
        return forward_torch(modes, blocks)[:, -10:]
    return forward


def make_maps(g, u, v):
    return (g[:, None, :] * u[None, :, :]) @ v.T


def basis_for(kind, rank, arch):
    if arch == "flat":
        return fixed_basis.basis(kind, rank)
    import spatial_g
    return spatial_g.basis(kind, rank, arch)


def setup(kind, rank, init, seed, arch):
    u, v = basis_for(kind, rank, arch)
    if init == "warm":
        if kind != "learned":
            raise ValueError("Warm start requires the matching frozen factors")
        g = fixed_basis.start_g(rank)
        unit = np.sqrt(np.mean(g**2, axis=1, keepdims=True))
        return g/unit, unit, u, v
    if init != "fresh":
        raise ValueError("Unknown initialization")
    z = np.random.default_rng(seed).standard_normal((10, rank)).astype(np.float32)
    unit = np.full((10, 1), np.sqrt(2/(32*rank)), dtype=np.float32)
    if arch == "flat":
        unit[:6] /= np.sqrt(6)
        unit[-1] *= 3.
    return z, unit, u, v


@torch.no_grad()
def evaluate(forward, data, w):
    x, y = data
    logits = torch.cat([forward(batch, w) for batch in x.split(512)])
    return int((logits.argmax(1) == y).sum()), float(F.cross_entropy(logits, y))


def train(data, arch, kind, rank, init, seed, steps, batch, lr, strength, warp=0., folder=OUT):
    train_x, train_y, dev_x, dev_y = data
    device = train_x.device
    torch.manual_seed(seed)
    name = f"{arch}_{kind}_{rank}_{init}_{seed}"
    if not 1 <= rank < 100 or min(steps, batch, lr) <= 0 or min(strength, warp) < 0:
        raise ValueError("Check rank, training steps, batch size and augmentation")
    path = folder / name
    if (path / "run.json").exists():
        previous = json.loads((path / "run.json").read_text())
        previous_settings = (previous["steps"], previous["batch"], previous["lr"],
                             previous["augmentation"], previous.get("warp", 0.))
        if previous_settings != (steps, batch, lr, strength, warp):
            raise FileExistsError(f"Different settings already saved at {path}, use --out")
    if arch == "flat":
        forward = flat_forward(device)
    else:
        import spatial_g
        train_x = spatial_g.prepare(train_x, arch)
        dev_x = spatial_g.prepare(dev_x, arch)
        forward = spatial_g.forward_fn(arch, device)
    raw, unit, u, v = setup(kind, rank, init, seed, arch)
    original_hash = fixed_basis.digest(u, v)
    unit, u, v = [torch.tensor(t, dtype=torch.float32, device=device) for t in (unit, u, v)]
    param = torch.nn.Parameter(torch.tensor(raw, dtype=torch.float32, device=device))
    gpu = device.type == "cuda"
    eta = torch.tensor(lr*.08, device=device)
    optim = torch.optim.Adam([param], lr=eta, fused=gpu, capturable=gpu)
    if (param.numel() >= 1000 or u.requires_grad or v.requires_grad or
            len(optim.param_groups) != 1 or len(optim.param_groups[0]["params"]) != 1
            or optim.param_groups[0]["params"][0] is not param):
        raise AssertionError("Only G may be trained")
    ema = param.detach().clone()
    history = []
    best = None
    t0 = perf_counter()

    @torch.no_grad()
    def checkpoint(step):
        nonlocal best
        g = ema * unit
        correct, loss = evaluate(forward, (dev_x, dev_y), make_maps(g, u, v))
        if not np.isfinite(loss):
            raise ArithmeticError("Nonfinite validation loss")
        history.append(dict(step=step, correct=correct, loss=loss))
        if best is None or (correct, -loss) > best[:2]:
            best = (correct, -loss, step, g.cpu().numpy().copy())

    def update():
        optim.zero_grad(set_to_none=True)
        idx = torch.randint(len(train_x), (batch,), device=device)
        x = affine(train_x.index_select(0, idx), strength, warp)
        pred = forward(x, make_maps(param*unit, u, v))
        loss = F.cross_entropy(pred, train_y.index_select(0, idx))
        loss.backward()
        optim.step()
        ema.lerp_(param.detach(), .025)
        return loss

    checkpoint(0)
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
            eta.fill_(lr*min(1., .08+progress*20)*(.02+.98*np.cos(progress*np.pi/2)**2))
        if gpu:
            graph.replay()
        else:
            final = update()
        if (i+1) % max(steps//10, 1) == 0 or i == steps-1:
            checkpoint(i+1)
    if not torch.isfinite(final):
        raise ArithmeticError("Optimization diverged")
    if fixed_basis.digest(u.cpu().numpy(), v.cpu().numpy()) != original_hash:
        raise AssertionError("Frozen basis changed")
    path.mkdir(parents=True, exist_ok=True)
    (path / "g.bin").write_bytes(best[3].astype("<f4").tobytes())
    summary = dict(name=name, arch=arch, kind=kind, rank=rank, init=init, seed=seed,
                   trained=param.numel(), basis_values=u.numel()+v.numel(),
                   basis_hash=original_hash, steps=steps, warmup_steps=5,
                   batch=batch, lr=lr, augmentation=strength, warp=warp,
                   train=len(train_x), validation=len(dev_x),
                   validation_correct=best[0], selected_step=best[2], history=history)
    (path / "run.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(name, "validation", [r["correct"] for r in history], "best", best[0],
          "seconds", round(perf_counter()-t0, 1), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", default="flat")
    parser.add_argument("--kind", default="all")
    parser.add_argument("--rank", type=int, nargs="+", default=[80, 96])
    parser.add_argument("--seed", type=int, nargs="+", default=[24011])
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--strength", type=float, default=.9)
    parser.add_argument("--warp", type=float, default=0.)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    data = splits(args.device)
    combos = ([("learned", "warm"), ("learned", "fresh"), ("random", "fresh"),
               ("analytic", "fresh")] if args.kind == "all" else [(args.kind, "fresh")])
    if args.arch != "flat" and args.kind == "all":
        combos = [("sign", "fresh"), ("random", "fresh"), ("analytic", "fresh")]
    for seed in args.seed:
        for rank in args.rank:
            for kind, init in combos:
                lr = args.lr or (.006 if init == "warm" else .042)
                train(data, args.arch, kind, rank, init, seed, args.steps, args.batch, lr,
                      args.strength, args.warp, folder=args.out)


if __name__ == "__main__":
    main()
