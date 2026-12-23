"""Generate useful writes by maximizing retrieved-word log odds on training inputs.

This experiment deliberately optimizes copy accuracy instead of matching Q5.
It reuses the train-only Qwen derivatives computed in calibrate_values.py.
"""
from pathlib import Path
import argparse
import json
from dataclasses import replace
from experiment_values import measure, prepare, dump, new_probes
from calibrate_values import map_weights
from phase_memory import Memory
from value_laws import basis, build
from packed_values import pack
import numpy as np


def ascent_basis(table, phi, L, gradient):
    """Four independent norm-constrained optimizers of a linearized objective."""
    n,h,d=table.shape
    signal=(phi.T@table.reshape(n,h*d)).reshape(-1,h,d)
    z=L@phi
    # Unit-normalize each context's derivative in output space per head.
    g=gradient.astype(float)
    g/=np.maximum(np.linalg.norm(g,axis=2,keepdims=True),1e-12)
    ascent=np.einsum("ihk,ihd->khd",z,g,optimize=True)
    return signal,ascent


def normalize_heads(a):
    return a/np.maximum(np.linalg.norm(a,axis=(0,2),keepdims=True),1e-12)


def generate(table,phi,parts,mix,amplitude,bits):
    signal,ascent=parts
    # Q5 sets the four energy budgets. Only the frequency coefficients survive.
    unit=normalize_heads((1-mix)*normalize_heads(signal)+mix*normalize_heads(ascent))
    coeff=unit*amplitude*np.linalg.norm(table,axis=(0,2),keepdims=True)
    encoded=pack(coeff,(bits,)*4)
    decoded=encoded[:].astype(float)
    gain=(coeff*coeff).sum((0,2))/np.maximum((coeff*decoded).sum((0,2)),1e-12)
    return build("spread",phi.shape[1]//2,gain,encoded)


def pick_task(rows):
    # A separate objective from fidelity. Require +1 pp and no drop in logp.
    passing=[k for k,r in rows.items() if k!="stored" and r["delta"]>=.01 and r["delta_logp"]>=0]
    best=max((k for k in rows if k!="stored"),key=lambda k:rows[k]["delta_logp"])
    smallest=min(passing,key=lambda k:(rows[k]["table_bytes"],-rows[k]["delta_logp"])) if passing else None
    return dict(compact=smallest, best_logp=best)


def fresh_task(args,d):
    old=[d]+[dict(np.load(args.runs/fn)) for fn in
             ("qwen3_03/fresh.npz","qwen3_04/new.npz","qwen3_05/new.npz")]
    prior=dict(alphabet=d["alphabet"],ids=np.concatenate([a["ids"][:,-2:] for a in old[:-1]]))
    return new_probes(prior,old[-1],seed=args.seed,groups=args.groups)


def main(args):
    from check_env import model,snapshot
    from trace_heads import NAMES
    run=args.runs/"qwen3_05"/"task"
    out=args.output/"task"
    for folder in (run/"validation",out):
        folder.mkdir(parents=True,exist_ok=True)
    src=args.output.parent/"qwen3_04/poly31.npz"
    baseline=Memory.load(src)
    plan=json.loads((args.output/"plan.json").read_text())
    path=snapshot(args.model)
    if path.name!=plan["revision"] or NAMES!=plan["heads"]:
        raise ValueError("Mismatched teacher")
    d=dict(np.load(args.runs/"qwen3_02/examples.npz"))
    net=model(path)
    if args.phase in ("all","validation"):
        ix=np.flatnonzero(d["split"]=="train")
        x,_,w,read=prepare(baseline,d,ix,args.workers)
        L=map_weights(x,read,baseline.gains,len(baseline.alphabet))
        with np.load(run.parent/"calibration/directions.npz") as cache:
            np.testing.assert_array_equal(cache["ids"],d["ids"][ix])
            np.testing.assert_array_equal(cache["writes"],w)
            g=cache["grad"]
        table=baseline.table[:].astype(float)
        specs={}
        for pairs in (12,24,32,40,48,64,80):
            phi=basis(np.arange(len(table)),"spread",pairs)
            parts=ascent_basis(table,phi,L,g)
            for tag,mix,amp,bits in (("norm",0,1.5,3),("blend",.5,1.,3),
                                     ("lift",.5,1.5,3),("lift2",.5,1.5,2),
                                     ("grad",1.,1.5,3),("grad2",1.,1.5,2)):
                name=f"{tag}_{pairs}"
                law=generate(table,phi,parts,mix,amp,bits)
                replace(baseline,table=law).save(run/"validation"/(name+".npz"))
                specs[name]=dict(mix=mix,amplitude=amp,bits=bits,pairs=pairs)
        rows=measure(net,d,np.flatnonzero(d["split"]=="val"),baseline,src,
                     list(specs),run,out,"validation",args.workers,assembled=True)
        choices=pick_task(rows)
        selected=list(dict.fromkeys(k for k in choices.values() if k))
        for name in selected:
            fn=name+".npz"
            (out/fn).write_bytes((run/"validation"/fn).read_bytes())
        dump(out/"plan.json",dict(selected=selected,choices=choices,specs=specs,
             train_rows=len(ix),seed=args.seed,groups=args.groups,revision=path.name,heads=NAMES,
             fitting="training retrieved-word log-odds ascent, per-head norm constraint"))
        print("Validation choices",choices,flush=True)
    if args.phase=="validation":
        return
    locked=json.loads((out/"plan.json").read_text())
    if (args.seed,args.groups)!=(locked["seed"],locked["groups"]):
        raise ValueError("Mismatched holdout plan")
    selected=locked["selected"]
    if args.phase in ("all","test"):
        measure(net,d,np.flatnonzero(d["split"]=="test"),baseline,src,
                selected,run,out,"test",args.workers)
    if args.phase in ("all","fresh"):
        new=fresh_task(args,d)
        np.savez(run/"fresh.npz",**new)
        measure(net,new,np.arange(len(new["ids"])),baseline,src,
                selected,run,out,"fresh",args.workers)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--output",type=Path,default=Path("results/qwen3_05"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--seed",type=int,default=5319)
    p.add_argument("--groups",type=int,default=1024)
    p.add_argument("--model",type=Path)
    p.add_argument("--phase",choices=["all","validation","test","fresh"],default="all")
    main(p.parse_args())
