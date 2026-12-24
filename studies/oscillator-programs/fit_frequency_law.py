"""Fit one sum of separable interactions across all ten frequency and hidden blocks."""
import numpy as np


def blocks(g, u, v):
    return (g[:, None, :] * u[None, :, :]) @ v.T


def solve_modes(target, rank, seed, steps=90):
    """Masked CP alternating least squares with equal relative weight per block."""
    rng = np.random.default_rng(seed)
    target = target.copy()
    target[-1, 10:] = 0.
    scales = np.sqrt(np.mean(target**2, axis=(1, 2)))
    scales[-1] *= np.sqrt(32/10)
    normed = target / scales[:, None, None]
    g, u, v = [rng.normal(size=(k, rank)) for k in target.shape]
    x = normed.copy()
    factors = [g, u, v]
    for _ in range(steps):
        x[-1, 10:] = blocks(g[-1:], u[10:], v)[0]
        for k in range(3):
            a, b = [m for j, m in enumerate(factors) if j != k]
            rhs = np.moveaxis(x, k, 0).reshape(x.shape[k], -1)
            basis = (a[:, None, :] * b[None, :, :]).reshape(-1, rank)
            gram = (a.T @ a) * (b.T @ b)
            gram.flat[::rank+1] += 1.e-6*np.trace(gram)/rank
            factors[k][:] = np.linalg.solve(gram, (rhs @ basis).T).T
            if k:
                size = np.sqrt(np.mean(factors[k]**2, axis=0))
                factors[k] /= size
                g *= size
    return g*scales[:, None], u, v


def forward_torch(x, w):
    import torch
    a = w[:6].permute(1, 0, 2).reshape(32, 192)
    outputs = []
    for layer in (a, w[6], w[7], w[8]):
        x = torch.relu(x @ layer.T)
        outputs.append(x)
    return torch.cat(outputs + [x @ w[9, :10].T], dim=1)


def fit(initial, features, outputs, seed, steps=3600, batch=768, device="cuda", invariant=False):
    """Match activations and output distributions while optimizing only 74R numbers."""
    import torch
    torch.manual_seed(seed)
    x, y = [torch.as_tensor(z, dtype=torch.float32, device=device) for z in (features, outputs)]
    factors = []
    scales = []
    for a in initial:
        scale = np.sqrt((a**2).mean(axis=1, keepdims=True))
        scales.append(torch.as_tensor(scale, dtype=torch.float32, device=device))
        factors.append(torch.tensor(a / scale, dtype=torch.float32, device=device, requires_grad=True))
    gpu = str(device).startswith("cuda")
    eta = torch.tensor(.004, device=device)
    weight = torch.tensor(1., device=device)
    optimizer = torch.optim.Adam(factors, lr=eta, fused=gpu, capturable=gpu)
    rms = y.square().mean(dim=0).sqrt()
    # Avoid extreme weights on the several nearly silent fourth-layer units.
    inv = (1./rms.clamp(min=rms.mean()*.35)).detach()
    # For augmented inputs use the soft prediction on the corresponding clean
    # digit. The intermediate target always comes from the actual presented image.
    if invariant:
        if len(y) % invariant:
            raise ValueError("Missing complete augmentation group")
        prob = (y[:invariant, -10:]/1.5).softmax(1).repeat(len(y)//invariant, 1)
    else:
        prob = (y[:, -10:]/2.).softmax(1)

    def update():
        optimizer.zero_grad(set_to_none=True)
        idx = torch.randint(len(x), (batch,), device=device)
        g, u, v = [f*s for f, s in zip(factors, scales)]
        w = (g[:, None, :] * u[None, :, :]) @ v.T
        pred = forward_torch(x.index_select(0, idx), w)
        diff = (pred - y.index_select(0, idx)) * inv
        match = diff[:, :128].square().mean() + diff[:, 128:].square().mean()
        soft = -(prob.index_select(0, idx) * (pred[:, -10:] / 2.).log_softmax(1)).sum(1).mean()
        loss = soft + match*weight
        loss.backward()
        optimizer.step()
        return loss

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
            eta.fill_(.004*(.03+.97*np.cos(progress*np.pi/2)**2))
            floor = .018 if invariant else .15
            weight.fill_(floor+(2.-floor)*max(0., 1.-progress*3))
        if gpu:
            graph.replay()
        else:
            final = update()
    if not torch.isfinite(final):
        raise ArithmeticError("Nonfinite optimization")
    return tuple((f*s).detach().cpu().double().numpy() for f, s in zip(factors, scales))


def augmented(train, features, outputs, weights, order, device, seed=23003, copies=6):
    """Translations, small rotations and zooms with targets from the frozen ring."""
    import torch
    import torch.nn.functional as functional
    from scipy.fft import dct

    rng = np.random.default_rng(seed)
    images = torch.tensor(train.reshape(-1, 1, 28, 28), device=device)
    cosine = torch.tensor(dct(np.eye(28), norm="ortho", axis=0), device=device, dtype=torch.float32)
    order = torch.tensor(order, device=device)
    layers = [torch.as_tensor(w, dtype=torch.float32, device=device) for w in weights]
    x = [torch.as_tensor(features, device=device)]*2
    y = [torch.as_tensor(outputs, device=device)]*2
    for _ in range(copies):
        t = rng.uniform(-np.pi/16, np.pi/16, len(train))
        z = rng.uniform(.90, 1.10, len(train))
        affine = np.empty((len(train), 2, 3), dtype=np.float32)
        affine[:, 0, 0] = affine[:, 1, 1] = z*np.cos(t)
        affine[:, 0, 1] = z*np.sin(t)
        affine[:, 1, 0] = -z*np.sin(t)
        affine[:, :, 2] = rng.uniform(-1.5/14, 1.5/14, (len(train), 2))
        theta = torch.as_tensor(affine, device=device)
        grid = functional.affine_grid(theta, images.shape, align_corners=False)
        im = functional.grid_sample(images, grid, align_corners=False)[:, 0]
        x.append((cosine @ im @ cosine.T).reshape(len(train), -1).index_select(1, order))
        state = im.reshape(len(train), -1)
        stages = []
        for k, w in enumerate(layers):
            state = state @ w.T
            if k < 4:
                state = state.relu()
            stages.append(state)
        y.append(torch.cat(stages, dim=1))
    return torch.cat(x), torch.cat(y)
