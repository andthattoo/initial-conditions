"""Stress the frozen lattice with extra bindings sharing a final cue word."""
import argparse
from pathlib import Path
import json
import numpy as np

from extract_memory import dump
from phase_memory import Memory, direct, tokenize


def load_cases(data, count, seed):
    """Nested corruptions. Change only unreserved filler tokens before the query."""
    rng = np.random.default_rng(seed)
    ix = np.flatnonzero(data["hard"] & (data["split"]=="test"))
    subset = {k:v[ix].copy() for k,v in data.items() if k != "alphabet"}
    x = subset["ids"]
    assert np.array_equal(ix % 4, np.arange(len(ix)) % 4)
    for i in range(0,len(ix),4):
        # Protect the two original triples and the final two query tokens.
        # Each extra triple uses two untouched neighbours as cue and successor.
        a,b = subset["positions"][i]
        candidates = np.arange(2, 124)
        positions = [a-1, b-1]
        for j in rng.permutation(candidates):
            if min(abs(j-t) for t in positions) >= 3:
                positions.append(j)
                if len(positions) == 10:
                    break
        if len(positions) < 10 or not 0 <= count <= 8:
            raise ValueError("Invalid shared-site load")
        x[i:i+4, positions[2:2+count]] = x[i:i+4,-1:]
    return subset


def challenge(run, out, batch, path):
    import torch
    from check_env import model, snapshot
    from trace_heads import forward
    meta = json.loads((run/"capture.json").read_text())
    checkpoint = snapshot(path)
    if meta["revision"] != checkpoint.name:
        raise ValueError("Checkpoint mismatch")
    net = model(checkpoint)
    data = dict(np.load(run/"examples.npz"))
    memory = Memory.load(out/"memory.npz")
    rows = []
    for count in (0, 2, 4, 8):
        d = load_cases(data, count, meta["seed"]+85)
        x = d["ids"]
        y = d["target"]
        ids = np.arange(len(x))
        def measure(pred):
            return int((pred==y).sum())
        # Green-function form of the same recurrence. No refitting.
        tok, w, read = memory.predict(x, sequential=False)
        lookup = memory.alphabet[direct(tokenize(x, memory.alphabet))["first"]]
        with torch.inference_mode():
            top = []
            for j in range(0,len(ids),batch):
                ctx = torch.as_tensor(x[j:j+batch], device=net.device)
                raw = net(ctx, use_cache=False, logits_to_keep=1).logits[:, -1]
                top.append(raw.argmax(-1).cpu().numpy())
        result = dict(entries=count+2, rows=len(ids), exact=measure(lookup),
                      token_only=measure(tok), intact=measure(np.concatenate(top)))
        for key, patch in (("lattice", w), ("zero", np.zeros_like(w))):
            result[key] = measure(forward(net, d, ids, batch, patch=patch)["top"])
        print(result, flush=True)
        rows.append(result)
    dump(out/"load.json", rows)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--batch", type=int, default=32)
    args=p.parse_args()
    challenge(args.run, args.output, args.batch, args.model)
