"""Experiment 02. Measure the four selected Qwen heads and intervene at readout.

The teacher sees token IDs only. Lattice inference is implemented separately.
All layer, head and position indices start at zero.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from bindings import make_bindings
from check_env import Vocabulary, model, snapshot


HEADS = ((16, 14), (21, 8), (3, 10), (24, 6))
NAMES = [f"L{layer}H{head}" for layer, head in HEADS]


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _rope(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


def read_head(q, keys, values, scale):
    """Reconstruct only the last causal query, using all keys including self."""
    weight = torch.softmax((keys.float() @ q.float().unsqueeze(2)).squeeze(2) * scale, dim=1)
    return weight, (weight.unsqueeze(1) @ values.float()).squeeze(1)


class FourHeads:
    """Hooks are removed before any subsequent condition is evaluated."""
    def __init__(self, net, mode, patch=None):
        self.net = net
        self.mode = mode
        self.patch = patch
        self.handles = []
        self.log = {}
        self.temp = {}

    def __enter__(self):
        for i, (layer, head) in enumerate(HEADS):
            m = self.net.model.layers[layer].self_attn
            width = m.head_dim
            sl = slice(head * width, (head + 1) * width)
            kv = head // m.num_key_value_groups
            if self.mode == "record":
                assert m.sliding_window is None

                def store_rope(mod, args, kwargs, i=i):
                    self.temp[i, "rope"] = kwargs["position_embeddings"]

                def save_query(mod, args, out, i=i, head=head):
                    self.temp[i, "q"] = out[:, -1, head]

                def save_keys(mod, args, out, i=i, kv=kv):
                    self.temp[i, "k"] = out[:, :, kv]

                def save_values(mod, args, out, i=i, kv=kv, width=width):
                    self.temp[i, "v"] = out[:, :, kv * width:(kv + 1) * width]

                self.handles.extend([
                    m.register_forward_pre_hook(store_rope, with_kwargs=True),
                    m.q_norm.register_forward_hook(save_query),
                    m.k_norm.register_forward_hook(save_keys),
                    m.v_proj.register_forward_hook(save_values),
                ])

            def at_projection(mod, args, i=i, sl=sl, scale=m.scaling):
                x = args[0]
                if self.mode == "record":
                    c, s = self.temp.pop((i, "rope"))
                    q = _rope(self.temp.pop((i, "q")), c[:, -1], s[:, -1])
                    k = _rope(self.temp.pop((i, "k")), c, s)
                    v = self.temp.pop((i, "v"))
                    prob, out = read_head(q, k, v, scale)
                    self.log[i] = dict(write=x[:, -1, sl].float(), attention=prob,
                                       replay=out, values=v.half(), query=q.float())
                    # Compact storage diagnostic for both bindings. The student
                    # never sees these positions or the keys saved here.
                    pos = self.positions
                    row = torch.arange(len(k), device=k.device)[:, None]
                    self.log[i]["keys"] = k[row, pos].float()
                    return
                if self.mode == "patch":
                    y = x.clone()
                    y[:, -1, sl] = self.patch[:, i].to(x.dtype)
                    return (y,)
                raise ValueError(self.mode)

            self.handles.append(m.o_proj.register_forward_pre_hook(at_projection))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.temp.clear()
        self.log.clear()


def scores(logits, data, indices):
    """Full-vocabulary prediction. Save both A alternatives even on B queries."""
    group_start = indices - indices % 4
    alternatives = np.column_stack([data["target"][group_start],
                                    data["target"][group_start+1],
                                    data["target"][group_start+2]])
    ix = torch.as_tensor(alternatives, dtype=torch.long, device=logits.device)
    return dict(top=logits.argmax(-1), logp=logits.log_softmax(-1).gather(1, ix))


@torch.inference_mode()
def forward(net, data, indices, batch, out=None, patch=None):
    """Record all selected V vectors only on capture. Patches use no teacher hooks."""
    record = out is not None
    if record and patch is not None:
        raise ValueError("Separate capture and patch passes")
    if not record and patch.shape != (len(indices), len(HEADS), net.config.head_dim):
        raise ValueError("Expected one patch for every row and head")
    bufs, results = {}, {}
    with FourHeads(net, "record" if record else "patch") as hooks:
        for j in range(0, len(indices), batch):
            ix = indices[j:j+batch]
            sl = slice(j, j+len(ix))
            if record:
                hooks.positions = torch.as_tensor(data["positions"][ix], device=net.device)
            else:
                hooks.patch = torch.as_tensor(patch[sl], device=net.device)
            x = torch.as_tensor(data["ids"][ix], dtype=torch.long, device=net.device)
            logits = net(x, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            vals = scores(logits, data, ix)
            if record:
                for key in hooks.log[0]:
                    vals[key] = torch.stack([hooks.log[i][key] for i in range(len(HEADS))], dim=1)
                hooks.log.clear()
            for name, tensor in vals.items():
                a = tensor.cpu().numpy()
                if not np.isfinite(a).all():
                    raise ValueError(f"Nonfinite {name} in batch {j}")
                if name not in bufs:
                    shape = (len(indices),) + a.shape[1:]
                    if name == "values":
                        bufs[name] = np.lib.format.open_memmap(out/"values.npy", mode="w+",
                                                              dtype=a.dtype, shape=shape)
                    else:
                        bufs[name] = np.empty(shape, dtype=a.dtype)
                bufs[name][sl] = a
            if record and (j % (batch*10) == 0 or j+batch >= len(indices)):
                print("Teacher", j+len(ix), "/", len(indices), flush=True)
    if record:
        bufs.pop("values").flush()
    return bufs


def capture(args):
    t0 = time.monotonic()
    path = snapshot(args.model)
    dst = args.run
    dst.mkdir(parents=True, exist_ok=True)
    if (dst/"capture.json").exists():
        raise ValueError("Pick a fresh run directory")
    data = make_bindings(Vocabulary(path), seed=args.seed, counts=tuple(args.counts))
    np.savez(dst/"examples.npz", **data)
    net = model(path)
    assert net.config.head_dim == 128 and net.config.model_type == "qwen3"
    print("Capture", path.name, NAMES, data["ids"].shape)
    trace = forward(net, data, np.arange(len(data["ids"])), args.batch, out=dst)
    np.savez(dst/"trace.npz", **trace)
    err = np.linalg.norm(trace["write"] - trace["replay"], axis=(0, 2))
    err /= np.linalg.norm(trace["write"], axis=(0, 2))
    print("Relative replay error", err)
    if max(err) > .02:
        raise RuntimeError("Unexpected attention mismatch, check GQA and RoPE")
    meta = dict(model="Qwen/Qwen3-0.6B", revision=path.name, heads=NAMES, seed=args.seed,
                groups=args.counts, batch=args.batch, device=torch.cuda.get_device_name(),
                seconds=time.monotonic()-t0, gpu_mib=torch.cuda.max_memory_allocated()/2**20,
                replay_relative_error=err.tolist())
    save_json(dst/"capture.json", meta)
    tr = data["split"] == "train"
    print("Training accuracy", np.mean(trace["top"][tr] == data["target"][tr]))
    print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--counts", type=int, nargs=3, default=(384, 96, 192))
    p.add_argument("--batch", type=int, default=32)
    capture(p.parse_args())
