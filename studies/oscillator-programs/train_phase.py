"""Train four oscillator pairs from scratch using images and class labels only."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

import phase_lattice as phase
import shared_data
import spatial_g
from train_g_only import affine, evaluate, splits

TASKS = ("mnist", "fashion", "kmnist")
ARCH = "deskew_smooth_shift"
OUT = Path("results/phase_27/fresh")


def operator_probes(state, fixed):
    """Accelerate backpropagation by probing the mixer on the 32 unit inputs.

    This produces transient 32 x 32 blocks for the training convolutions only.
    No source matrix, decoder or offline compiler is used to initialize the fit.
    """
    u, v, turning = fixed
    outputs = []
    for _ in range(10):
        outputs.append(phase.mixer(v, state))
        state = phase.advance(state, turning)
    return u @ torch.stack(outputs).transpose(1, 2)


def fit(task, args):
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    train_x, train_y, dev_x, dev_y = (splits(device) if task == "mnist"
                                      else shared_data.training_split(task, device)[0])
    train_x = spatial_g.prepare(train_x, ARCH)
    dev_x = spatial_g.prepare(dev_x, ARCH)
    forward = spatial_g.forward_fn(ARCH, device)
    seed = args.seed
    torch.manual_seed(seed)
    shape = (args.pairs, 2, 96)
    initial = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    param = torch.nn.Parameter(torch.tensor(initial, device=device))
    fixed = phase.fixed_law(param)
    scale = float(np.sqrt(2/(32*96*args.pairs)))
    eta = torch.tensor(args.lr*.08, device=device)
    optim = torch.optim.Adam([param], lr=eta, fused=gpu, capturable=gpu)
    avg = param.detach().clone()
    history = []
    best = None
    start = perf_counter()
    print("Training", task, param.numel(), "initial values", flush=True)

    @torch.no_grad()
    def checkpoint(step):
        nonlocal best
        state = avg*scale
        correct, loss = evaluate(forward, (dev_x, dev_y), operator_probes(state, fixed))
        if not np.isfinite(loss):
            raise ArithmeticError("Nonfinite validation")
        history.append(dict(step=step, correct=correct, loss=loss))
        if best is None or (correct, -loss) > best[:2]:
            best = (correct, -loss, step, state.cpu().numpy().copy())

    def update():
        optim.zero_grad(set_to_none=True)
        idx = torch.randint(len(train_x), (args.batch,), device=device)
        images = affine(train_x.index_select(0, idx), .75, .5)
        pred = forward(images, operator_probes(param*scale, fixed))
        loss = F.cross_entropy(pred, train_y.index_select(0, idx))
        loss.backward()
        optim.step()
        avg.lerp_(param.detach(), .025)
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
    for i in range(args.steps):
        if i % 20 == 0:
            progress = i/args.steps
            eta.fill_(args.lr*min(1., .08+20*progress)*(.02+.98*np.cos(progress*np.pi/2)**2))
        if gpu:
            graph.replay()
        else:
            final = update()
        if (i+1) % max(args.steps//10, 1) == 0 or i == args.steps-1:
            checkpoint(i+1)
    if not torch.isfinite(final):
        raise ArithmeticError("Training failed")
    folder = args.out/str(args.pairs)
    folder.mkdir(parents=True, exist_ok=True)
    (folder/(task+".state")).write_bytes(best[3].astype("<f4").tobytes())
    result = dict(task=task, seed=seed, pairs=args.pairs, values=param.numel(),
                  steps=args.steps, warmup_steps=5, lr=args.lr, batch=args.batch,
                  train=len(train_y), validation=len(dev_y), history=history,
                  validation_correct=best[0], selected_step=best[2])
    (folder/(task+".json")).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(task, [a["correct"] for a in history], "selected", best[0],
          "seconds", round(perf_counter()-start, 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    cli.add_argument("--seed", type=int, default=24014)
    cli.add_argument("--pairs", type=int, default=4, choices=[4, 5])
    cli.add_argument("--steps", type=int, default=17500)
    cli.add_argument("--lr", type=float, default=.039)
    cli.add_argument("--batch", type=int, default=192)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = cli.parse_args()
    for task in args.tasks:
        fit(task, args)
