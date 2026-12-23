"""Experiment 03. Compare value-table footprints and paired Qwen predictions."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
from pathlib import Path
import time

import numpy as np
from fresh_bindings import fresh_bindings
from packed_values import load_packed, pack, save_packed
from phase_memory import Memory, apply_readout, decode, terminal, tokenize

UNIFORM = (16,8,7,6,5,4,3,2,1)
BASE = "fp32"


def dump(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def label(bits):
    if len(set(bits)) == 1:
        return ("fp" if bits[0]>=16 else "q")+str(bits[0])
    return "mix_"+"_".join(map(str,bits))


def compare(base, candidate, data, ix, draws):
    truth = data["target"][ix]
    hard = data["hard"][ix]
    correct = candidate["top"] == truth
    was = base["top"] == truth
    col = np.tile([0,1,2,2], len(ix)//4)
    ll = candidate["logp"][np.arange(len(ix)), col].astype(float)
    ref = base["logp"][np.arange(len(ix)), col].astype(float)
    diff = correct.astype(float)-was
    group_effect = diff.reshape(-1,4).mean(axis=1)
    ci = np.quantile(group_effect[draws].mean(axis=1), [.025,.975])
    return dict(n=len(ix), hits=int(correct.sum()), hard_hits=int(correct[hard].sum()),
                distinct_hits=int(correct[~hard].sum()), gained=int((correct & ~was).sum()),
                lost=int((was & ~correct).sum()), changed=int(np.sum(candidate["top"]!=base["top"])),
                accuracy=float(correct.mean()), delta=float(diff.mean()), paired_95=ci.tolist(),
                mean_logp=float(ll.mean()), delta_logp=float((ll-ref).mean()),
                mean_abs_logp_diff=float(np.abs(ll-ref).mean()),
                group_blocks=[dict(n=len(a), hits=int(a.sum())) for a in
                              (correct[i:i+1024] for i in range(0,len(ix),1024))])


def fixed_formats():
    """Uniform levels and isolated low-bit perturbations to estimate sensitivity."""
    values = [(32,)*4] + [(q,)*4 for q in UNIFORM] + [(0,)*4]
    for i in range(4):
        values.append(tuple(2 if j==i else 32 for j in range(4)))
    return values


def mixed_formats(rows):
    """Allocate extra bits to heads whose perturbation moved target logp more."""
    effects = np.array([rows[label(tuple(2 if j==i else 32 for j in range(4)))]
                        ["mean_abs_logp_diff"] for i in range(4)])
    order = np.argsort(-effects, kind="stable")
    for center in (3,4,5,6):
        for offsets in ((1,0,0,-1), (1,1,-1,-1), (1,0,-1,-2)):
            bits = np.empty(4, dtype=int)
            bits[order] = np.asarray(offsets)+center
            yield tuple(bits.tolist())


def select(rows):
    """Use validation only. Freeze two distinct fidelity criteria before test."""
    def smallest(test):
        valid = [(s["table_bytes"], s["changed"], -s["mean_logp"], name)
                 for name,s in rows.items() if test(s)]
        return min(valid)[-1]
    return dict(compact=smallest(lambda s:s["delta"]>=0 and s["changed"]<=.02*s["n"]
                                  and s["delta_logp"]>=-.02),
                exact_validation=smallest(lambda s:s["changed"]==0))


def evaluate(part, net, memory, source, data, ix, specs, run, out, batch, cache):
    from trace_heads import forward
    rows = {}
    x = tokenize(data["ids"][ix], memory.alphabet)
    # The value table is downstream of retrieval. Reuse its inputs for every precision.
    state = terminal(x, memory.code, memory.law)
    read = decode(x, state, memory.code, memory.law)
    answers = memory.alphabet[read["first"]]
    alone = int((answers==data["target"][ix]).sum())
    base_writes = apply_readout(x, read, memory.table, memory.gains, memory.bias)
    print(part, "standalone", alone, "/", len(ix), flush=True)
    draws = np.random.default_rng(2029).integers(len(ix)//4, size=(5000, len(ix)//4))
    pred_dir = run/part
    pred_dir.mkdir(exist_ok=True, parents=True)
    trial = run/"trial.npz"

    def measure(bits):
        name = label(bits)
        if name in rows:
            return
        if name == BASE:
            model = memory
            nbytes = source.stat().st_size
            writes = base_writes
        else:
            packed = pack(memory.table, bits, cache)
            save_packed(memory, packed, trial)
            model = load_packed(trial)
            nbytes = trial.stat().st_size
            writes = apply_readout(x, read, model.table, model.gains, model.bias)
        if not np.isfinite(writes).all():
            raise ValueError(f"Nonfinite {name} outputs")
        result = forward(net, data, ix, batch, patch=writes)
        np.savez(pred_dir/(name+".npz"), **result)
        if name == BASE:
            ref.update(result)
        stats = compare(ref, result, data, ix, draws)
        err = np.linalg.norm(writes-base_writes, axis=(0,2))/np.linalg.norm(base_writes, axis=(0,2))
        stats.update(bits=list(bits), table_bytes=model.table.nbytes, artifact_bytes=nbytes,
                     relative_write_error=err.tolist())
        rows[name] = stats
        print(f"{part:10} {name:20} {stats['table_bytes']:6} B {stats['hits']:4}/{len(ix)} "
              f"changed {stats['changed']:3} (+{stats['gained']}/-{stats['lost']}) "
              f"logp {stats['delta_logp']:+.5f}", flush=True)

    ref = {}
    for bits in specs:
        measure(bits)
    if part=="validation":
        for bits in mixed_formats(rows):
            measure(bits)
    report = dict(standalone=alone, n=len(ix), groups=len(ix)//4, rows=rows)
    dump(out/(part+".json"),report)
    return rows


def main(args):
    from check_env import model, snapshot
    from trace_heads import NAMES
    start=time.monotonic()
    run,out = args.run,args.output
    run.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    source=args.source/"memory.npz"
    memory=Memory.load(source)
    previous=json.loads((args.source/"summary.json").read_text())
    path=snapshot(args.model)
    if previous["capture"]["revision"]!=path.name or previous["capture"]["heads"]!=NAMES:
        raise ValueError("Unexpected checkpoint or head selection")
    d=dict(np.load(args.examples, allow_pickle=False))
    np.testing.assert_array_equal(memory.alphabet,d["alphabet"])
    cache={}
    net=model(path)
    if args.phase in ("validation","all"):
        ix=np.flatnonzero(d["split"]=="val")
        rows=evaluate("validation",net,memory,source,d,ix,fixed_formats(),run,out,args.batch,cache)
        selected=select(rows)
        print("Validation choices",selected, flush=True)
        spec=dict(selected=selected, seed=args.seed, groups=args.groups, batch=args.batch,
                  checkpoint=path.name, heads=NAMES)
        # Uniform sweep plus both candidates. No test cases used to choose these.
        tests=[BASE]+[label((q,)*4) for q in UNIFORM]
        tests.extend(selected.values())
        spec["formats"]={n:rows[n]["bits"] for n in tests}
        for name in set(selected.values()):
            if name!=BASE:
                save_packed(memory,pack(memory.table,rows[name]["bits"],cache),out/(name+".npz"))
        dump(out/"plan.json",spec)
    if args.phase=="validation":
        return
    spec=json.loads((out/"plan.json").read_text())
    if (args.seed,args.groups,args.batch)!=(spec["seed"],spec["groups"],spec["batch"]):
        raise ValueError("Run must match validation plan")
    formats=list(spec["formats"].values())
    if args.phase in ("test","all"):
        ix=np.flatnonzero(d["split"]=="test")
        rows=evaluate("test",net,memory,source,d,ix,formats,run,out,args.batch,cache)
        if rows[BASE]["hits"] != previous["patches"]["lattice"]["hits"]:
            print("Note: FP32 replay differs from Experiment 02. Use the paired baseline.",flush=True)
    if args.phase in ("fresh","all"):
        new=fresh_bindings(d,seed=args.seed,groups=args.groups)
        np.savez(run/"fresh.npz", **new)
        evaluate("fresh",net,memory,source,new,np.arange(len(new["ids"])),
                 formats,run,out,args.batch,cache)
    print("Elapsed seconds",round(time.monotonic()-start,1), flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("results/qwen3_02"))
    p.add_argument("--examples",type=Path,default=Path("runs/qwen3_02/examples.npz"))
    p.add_argument("--model",type=Path)
    p.add_argument("--run",type=Path,default=Path("runs/qwen3_03"))
    p.add_argument("--output",type=Path,default=Path("results/qwen3_03"))
    p.add_argument("--phase",choices=["validation","test","fresh","all"],default="all")
    p.add_argument("--seed",type=int,default=7301)
    p.add_argument("--groups",type=int,default=1024)
    p.add_argument("--batch",type=int,default=32)
    main(p.parse_args())
