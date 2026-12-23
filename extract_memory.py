"""Fit and evaluate a small causal memory for four Qwen3 attention heads."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
from pathlib import Path
import time
import numpy as np

from phase_memory import (Law, Memory, apply_readout, codes, decode, dictionary,
                          direct, fit_readout, stream, terminal, tokenize)
from storage_assay import interventions


def dump(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def head_r2(pred, y, baseline):
    sse = np.sum((pred-y).astype(float)**2, axis=(0, 2))
    tss = np.sum((y-baseline).astype(float)**2, axis=(0, 2))
    return (1-sse/np.maximum(tss, 1e-14)).tolist()


def fit(data, trace, values, seed, out, run):
    tr, va, te = [np.flatnonzero(data["split"] == s) for s in ("train", "val", "test")]
    assert np.array_equal(tr, np.arange(len(tr)))
    alphabet = data["alphabet"]
    x = tokenize(data["ids"], alphabet)
    y = trace["write"]
    mean = y[tr].mean(0)
    table = dictionary(x[tr], values[:len(tr)], len(alphabet))
    code = codes(table, 32, seed+19)
    grid = []
    selected = {}

    def candidate(label, law, unbind=True):
        def read(ix):
            if law is None:
                return direct(x[ix])
            return decode(x[ix], terminal(x[ix], code, law), code, law, unbind)
        g, b = fit_readout(x[tr], read(tr), table, y[tr])
        pred = apply_readout(x[va], read(va), table, g, b)
        r2 = head_r2(pred, y[va], mean)
        score = float(np.mean(r2))
        info = dict(kind=label, law=vars(law) if law else {}, val_r2=r2, score=score)
        grid.append(info)
        if label not in selected or score > selected[label][0]["score"]:
            selected[label] = info, law, g, b, unbind

    for w in (8,16,32):
        for k in (.0005, .0015, .003):
            candidate("lattice", Law(w, 2*np.pi/160, k, .999))
    best = selected["lattice"][1]
    candidate("static", Law(best.width, 0., 0.))
    candidate("independent", Law(best.width, best.omega, 0., best.decay))
    candidate("no_rotation", Law(best.width, 0., best.coupling, best.decay))
    candidate("last_word", best, False)
    candidate("direct", None)
    for name, pack in selected.items():
        print(name, "validation", round(pack[0]["score"], 5), pack[1], flush=True)

    # Freeze all hyperparameters before evaluating any test outputs.
    dump(out/"validation.json", grid)
    result, patches = {}, {}
    idx = np.arange(len(te))
    p = data["positions"][te, data["query"][te]]
    true = data["target"][te]
    hard = data["hard"][te]
    for label, (info, law, g, b, unbind) in selected.items():
        if law is None:
            read = direct(x[te])
        else:
            z = terminal(x[te], code, law)
            if label == "lattice":
                model = Memory(alphabet, code[:, :, :law.width].copy(), law, table, g, b)
                model.save(out/"memory.npz")
                model = Memory.load(out/"memory.npz")
                # Evaluate the deployed recurrence on every held-out sequence.
                chunks = [stream(x[te[j:j+32]], model.code, model.law)
                          for j in range(0, len(te), 32)]
                seq = np.concatenate(chunks)
                delta = float(np.max(np.abs(seq-z)))
                np.testing.assert_allclose(seq, z, atol=3e-5, rtol=2e-5)
                z = seq
                print("Streaming vs convolution max error", delta)
                # Mechanism test only. Change one value impulse at A, keeping
                # every token and address in the original sequence unchanged.
                positions = data["positions"][te, 0]
                alternate = x[te ^ 1, positions]
                edits = []
                for j in range(0, len(te), 32):
                    sl = slice(j, j+32)
                    edits.append(stream(x[te[sl]], model.code, law,
                                        edit=(positions[sl], alternate[sl])))
                swapped = decode(x[te], np.concatenate(edits), model.code, law)
                edit_ids = alphabet[swapped["first"]]
                patches["impulse_swap"] = apply_readout(x[te], swapped, table, g, b)
            read = decode(x[te], z, code, law, unbind)
        pred = apply_readout(x[te], read, table, g, b)
        patches[label] = pred
        ids = alphabet[read["first"]]
        hit = ids == true
        a = slice(0, None, 4)
        ap = slice(1, None, 4)
        bb = slice(2, None, 4)
        bp = slice(3, None, 4)
        dp = pred[ap] - pred[a]
        dy = y[te[ap]] - y[te[a]]
        result[label] = dict(
            config=info, hits=int(hit.sum()), shared_hits=int(hit[hard].sum()),
            distinct_hits=int(hit[~hard].sum()), both_A=int((hit[a] & hit[ap]).sum()),
            stable_B=int((ids[bb]==ids[bp]).sum()), both_B=int((hit[bb] & hit[bp]).sum()),
            age_mae=float(np.mean(abs(read["age"] - (x.shape[1]-1-p)))),
            r2=head_r2(pred, y[te], mean), edit_r2=head_r2(dp, dy, 0),
            b_drift=(np.linalg.norm(pred[bp]-pred[bb], axis=(0,2)) /
                     np.linalg.norm(dy, axis=(0,2))).tolist(),
            collision_accuracy=float(np.mean(read["dual"]==hard)),
            hits_by_gap={str(x.shape[1]-gap): [int(hit[p==gap].sum()),int((p==gap).sum())]
                         for gap in np.unique(p)})
        print(label, "retrieved", hit.sum(), "write R2", np.round(result[label]["r2"], 3),
              "edit R2", np.round(result[label]["edit_r2"], 3), flush=True)
        if label == "lattice":
            result[label].update(max_stream_error=delta,
                impulse_A_alternate=int(np.sum((edit_ids==true[idx^1]) & (data["query"][te]==0))),
                impulse_B_correct=int(np.sum((edit_ids==true) & (data["query"][te]==1))),
                state_complex=int(len(alphabet)*2*law.width),
                learned_floats=int(table.size+g.size+b.size),
                code_complex=int(model.code.size), gains=g.tolist())
            np.savez(run/"retrieval.npz", indices=te, ids=ids, **read)

    patches["zero"] = np.zeros_like(y[te])
    patches["mean"] = np.broadcast_to(mean, y[te].shape).copy()
    patches["lattice_swap"] = patches["lattice"][idx ^ 1]
    patches.update(interventions(data, trace, values, te))
    # Storage perturbation in the original head coordinates.
    assay = {}
    dy = y[te[ap]] - y[te[a]]
    for key in ("key_swap", "value_swap", "kv_swap", "teacher_swap", "lattice_swap", "impulse_swap"):
        ref = patches["lattice"] if key in ("lattice_swap", "impulse_swap") else y[te]
        change = patches[key] - ref
        assay[key] = dict(
            edit_r2=head_r2(change[a], dy, 0),
            b_drift=(np.linalg.norm(change[bb], axis=(0,2)) /
                     np.linalg.norm(dy, axis=(0,2))).tolist())
    target = trace["attention"][te[:,None], np.arange(4), p[:,None]]
    rival = data["positions"][te].sum(1)-p
    other = trace["attention"][te[:,None], np.arange(4), rival[:,None]]
    routing = {}
    for kind, keep in [("distinct", ~hard), ("shared", hard)]:
        routing[kind] = dict(correct=target[keep].mean(0).tolist(),
                             other=other[keep].mean(0).tolist(),
                             initial=trace["attention"][te[keep],:,0].mean(0).tolist())
    stats = dict(test_rows=len(te), groups=len(te)//4, shared=int(hard.sum()),
                 memory=result, interventions=assay, attention=routing)
    np.savez(run/"patches.npz", **patches)
    return stats


def summarize(top, logp, data, ix, ref):
    hit = top == data["target"][ix]
    hard = data["hard"][ix]
    lp = logp[np.arange(len(ix)), np.tile([0,1,2,2], len(ix)//4)]
    a, ap, b, bp = [slice(j, None, 4) for j in range(4)]
    margin = (logp[a,0] - logp[a,1] + logp[ap,1] - logp[ap,0]) / 2
    alt = data["target"][ix][np.arange(len(ix)) ^ 1]
    return dict(hits=int(hit.sum()), shared_hits=int(hit[hard].sum()),
                distinct_hits=int(hit[~hard].sum()), mean_logp=float(lp.mean()),
                teacher_agreement=int((top==ref).sum()), a_margin=float(margin.mean()),
                a_hits=int(hit[:].reshape(-1,4)[:,:2].sum()),
                a_alternate=int((top==alt).reshape(-1,4)[:,:2].sum()),
                b_hits=int(hit.reshape(-1,4)[:,2:].sum()),
                b_mean_logp=float(np.mean(logp.reshape(-1,4,3)[:,2:,2])),
                both_A=int((hit[a]&hit[ap]).sum()), stable_B=int((top[b]==top[bp]).sum()),
                both_B=int((hit[b]&hit[bp]).sum()))


def patch_qwen(data, trace, meta, run, batch, path):
    from check_env import model, snapshot
    from trace_heads import forward, NAMES
    checkpoint = snapshot(path)
    if meta["revision"] != checkpoint.name or meta["heads"] != NAMES:
        raise ValueError("Mismatched teacher")
    net = model(checkpoint)
    ix = np.flatnonzero(data["split"]=="test")
    ref = trace["top"][ix]
    vals = {"intact":dict(top=ref, logp=trace["logp"][ix])}
    with np.load(run/"patches.npz") as patches:
        for name in patches.files:
            vals[name] = forward(net, data, ix, batch, patch=patches[name])
            print("Patched", name, np.mean(vals[name]["top"]==data["target"][ix]), flush=True)
    np.savez(run/"patched_predictions.npz",
             **{k+"_"+field:v for k,d in vals.items() for field,v in d.items()})
    return vals


def metrics(data, trace, values, seed):
    ix = np.flatnonzero(data["split"]=="test")
    ref = trace["top"][ix]
    scores = {k:summarize(v["top"], v["logp"], data, ix, ref) for k,v in values.items()}
    # Resample independent base contexts, keeping all 4 variants together.
    n = len(ix)//4
    bs = np.random.default_rng(seed+217).integers(n, size=(5000,n))
    comparisons = {}
    for name, ctrl in (("lattice","zero"), ("lattice","mean"), ("lattice","static"),
                       ("lattice","independent"), ("lattice","direct"), ("lattice","intact")):
        def acc(key):
            return (values[key]["top"] == data["target"][ix]).reshape(n,4).mean(axis=1)
        dif = acc(name)-acc(ctrl)
        comparisons[name+"-"+ctrl] = [float(dif.mean()), *np.quantile(dif[bs].mean(1),[.025,.975]).tolist()]
    # Compare one effect per independent context. Use the same A vs A'
    # logit contrast for the isolated teacher value edit and lattice edit.
    def margin(name):
        a = values[name]["logp"].astype(float).reshape(n, 4, 3)
        return (a[:,0,0] - a[:,0,1] + a[:,1,1] - a[:,1,0])/2
    teacher = margin("intact") - margin("value_swap")
    surrogate = margin("lattice") - margin("impulse_swap")
    def correlation(a, b):
        a = a - a.mean(axis=-1, keepdims=True)
        b = b - b.mean(axis=-1, keepdims=True)
        den = np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1)
        return np.sum(a*b, axis=-1)/np.maximum(den, 1e-14)
    effect = dict(groups=n, teacher_drop=float(teacher.mean()),
                  lattice_drop=float(surrogate.mean()),
                  mae=float(np.mean(abs(teacher-surrogate))),
                  pearson=float(correlation(teacher, surrogate)),
                  paired_95=np.quantile(correlation(teacher[bs], surrogate[bs]), [.025,.975]).tolist(),
                  positive_both=int(((teacher>0)&(surrogate>0)).sum()))
    return scores, comparisons, effect


def main(args):
    run, out = args.run, args.output
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((run/"capture.json").read_text())
    data = dict(np.load(run/"examples.npz"))
    trace = dict(np.load(run/"trace.npz"))
    values = np.load(run/"values.npy", mmap_mode="r")
    if args.resume_patch or args.summarize:
        report = json.loads((out/"summary.json").read_text())
    else:
        t = time.monotonic()
        report = fit(data, trace, values, meta["seed"], out, run)
        report.update(capture=meta, fit_seconds=time.monotonic()-t)
        dump(out/"summary.json", report)
    if args.fit_only:
        return
    if args.summarize:
        with np.load(run/"patched_predictions.npz") as saved:
            predictions = {k[:-4]:dict(top=saved[k], logp=saved[k[:-4]+"_logp"])
                           for k in saved.files if k.endswith("_top")}
    else:
        t = time.monotonic()
        predictions = patch_qwen(data, trace, meta, run, args.batch, args.model)
        report["patch_seconds"] = time.monotonic()-t
    report["patches"], report["paired_95"], report["edit_effect"] = metrics(
        data, trace, predictions, meta["seed"])
    dump(out/"summary.json", report)
    print("Paired accuracy differences [estimate, low, high]", report["paired_95"])


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--model", type=Path)
    opt=p.add_mutually_exclusive_group()
    opt.add_argument("--fit-only", action="store_true")
    opt.add_argument("--resume-patch", action="store_true")
    opt.add_argument("--summarize", action="store_true")
    main(p.parse_args())
