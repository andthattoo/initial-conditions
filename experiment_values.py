"""Experiment 05. Replace the lookup with a shared function of symbol index."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
from compress_values import compare, dump
from experiment_phases import run_memory
from law_probes import new_probes
from phase_memory import Memory, apply_readout, tokenize
from value_laws import fit, energy_report
from value_predictability import diagnostic


def grid():
    """Fixed sweep over basis size, frequency ordering and coefficient precision."""
    specs={"zero":("zero",0,4,False),"analytic":("direct_phase",0,4,False),
           "poly31":("phase",32,5,False)}
    for p in (8,32,48,64,80,88,92,95):
        specs[f"low{p}"]=("low",p,4,False)
    for family in ("low","spread","energy"):
        for p in (48,64,80,88,92,95):
            specs[f"{family}{p}_rescaled"]=(family,p,4,True)
    for p in (80,88,92,95):
        for bits in (2,3,5):
            specs[f"energy{p}_q{bits}"]=("energy",p,bits,True)
    specs["full_q4"]=("full",95,4,True)
    return specs


def pick(rows):
    """Lock test candidates by validation performance. Favor fidelity, then size."""
    def eligible(s):
        return s["delta"]>=0 and s["changed"]<=.05*s["n"] and s["delta_logp"]>=-.02
    candidates=[k for k,s in rows.items() if k not in ("stored","zero","full_q4")
                and s["table_bytes"]<rows["stored"]["table_bytes"]]
    passing=[k for k in candidates if eligible(rows[k])]
    def small(k):
        r=rows[k]
        return (r["table_bytes"],r["changed"],-r["hits"])
    def close(k):
        r=rows[k]
        return (r["mean_abs_logp_diff"], r["changed"],-r["hits"], r["table_bytes"])
    lower=[k for k in candidates if rows[k]["features"]<=128]
    return dict(compact=min(passing,key=small) if passing else None,
                closest=min(candidates,key=close), reduced=min(lower,key=close))


def independent(d,old,new,seed,groups):
    """Fresh quartets with no address used in any earlier experiment."""
    prior=dict(alphabet=d["alphabet"],ids=np.concatenate([a["ids"][:,-2:] for a in (d,old)]))
    return new_probes(prior,new,groups=groups,seed=seed)


def prepare(base, d, ix, workers):
    tokens,w,read=run_memory(base,d["ids"][ix],workers)
    x=tokenize(d["ids"][ix],base.alphabet)
    return x,tokens,w,read


def measure(net,d,ix,base,srcfile,specs,run,out,tag,workers=4,assembled=False):
    from trace_heads import forward
    start=time.monotonic()
    work=run/tag
    work.mkdir(parents=True,exist_ok=True)
    x,tokens,reference,read=prepare(base,d,ix,workers)
    hits=int((tokens==d["target"][ix]).sum())
    table=base.table[:]
    draws=np.random.default_rng(5111).integers(len(ix)//4,size=(5000,len(ix)//4))
    stats={}
    for name in ["stored",*specs]:
        if name=="stored":
            file=srcfile
            m=base
            pred_w=reference
            features=192
            family="stored"
        else:
            if tag=="validation" and not assembled:
                law=fit(table,*specs[name])
                file=work/(name+".npz")
                replace(base,table=law).save(file)
            else:
                file=(work if tag=="validation" else out)/(name+".npz")
            m=Memory.load(file)
            assert m.law==base.law and m.code==base.code
            for key in ("alphabet","gains","bias"):
                np.testing.assert_array_equal(getattr(base,key),getattr(m,key))
            features=m.table.coeff.shape[0] if m.table.coeff is not None else 0
            family=m.table.family
            # Identical recurrence for all cases. Only the readout depends on the values.
            pred_w=apply_readout(x,read,m.table,m.gains,m.bias)
        if not np.isfinite(pred_w).all():
            raise ValueError(f"Bad writes for {name}")
        pred=forward(net,d,ix,32,patch=pred_w)
        if name=="stored":
            ref=pred
        np.savez(work/(name+"_pred.npz"),**pred)
        s=compare(ref,pred,d,ix,draws)
        approx=m.table[:]
        diff=np.sum((table.astype(float)-approx)**2,axis=(0,2))
        tss=np.sum((table.astype(float)-table.mean(0))**2,axis=(0,2))
        s.update(family=family,features=features,table_bytes=m.table.nbytes,
                 model_bytes=file.stat().st_size,value_r2=(1-diff/tss).tolist(),
                 write_error=(np.linalg.norm(pred_w-reference,axis=(0,2))/
                              np.linalg.norm(reference,axis=(0,2))).tolist(),
                 bits=list(m.table.coeff.bits) if name!="stored" and m.table.coeff else None)
        stats[name]=s
        print(f"{tag:10} {name:20} {s['table_bytes']:5} B  {s['hits']:4}/{len(ix)}"
              f"  changed {s['changed']:3}  logp {s['delta_logp']:+.5f}  "
              f"R2 {np.mean(s['value_r2']):.3f}",flush=True)
    dump(out/(tag+".json"),dict(n=len(ix),groups=len(ix)//4,standalone=hits,rows=stats,
                               elapsed=time.monotonic()-start))
    return stats


def main(args):
    from check_env import model, snapshot
    from trace_heads import NAMES
    run,out=args.run,args.output
    run.mkdir(exist_ok=True,parents=True)
    out.mkdir(exist_ok=True,parents=True)
    source=args.source/"poly31.npz"
    base=Memory.load(source)
    oldplan=json.loads((args.source/"plan.json").read_text())
    path=snapshot(args.model)
    if path.name!=oldplan["revision"] or NAMES!=oldplan["heads"]:
        raise ValueError("Unexpected checkpoint or heads")
    d=dict(np.load(args.examples))
    assert np.array_equal(d["alphabet"],base.alphabet)
    net=model(path)
    if args.phase in ("all","validation"):
        dump(out/"symbol_holdout.json",diagnostic(base.table[:],base.alphabet))
        dump(out/"energy.json",energy_report(base.table[:].astype(float)))
        specs=grid()
        rows=measure(net,d,np.flatnonzero(d["split"]=="val"),base,source,
                     specs,run,out,"validation",args.workers)
        chosen=pick(rows)
        print("Validation choices",chosen,flush=True)
        selected=list(dict.fromkeys(k for k in chosen.values() if k))
        for k in selected+["analytic","poly31","full_q4"]:
            fn=k+".npz"
            (out/fn).write_bytes((run/"validation"/fn).read_bytes())
        dump(out/"plan.json",dict(selected=selected,choices=chosen,specs=specs,
             seed=args.seed,groups=args.groups,revision=path.name,heads=NAMES))
    if args.phase=="validation":
        return
    plan=json.loads((out/"plan.json").read_text())
    if (args.seed,args.groups)!=(plan["seed"],plan["groups"]):
        raise ValueError("Mismatched holdout plan")
    selected=plan["selected"]
    if args.phase in ("all","test"):
        names=list(dict.fromkeys(["analytic","poly31","full_q4",*selected]))
        measure(net,d,np.flatnonzero(d["split"]=="test"),base,source,
                names,run,out,"test",args.workers)
    if args.phase in ("all","new"):
        old=dict(np.load(args.previous))
        prior=dict(np.load(args.recent))
        new=independent(d,old,prior,args.seed,args.groups)
        np.savez(run/"new.npz",**new)
        measure(net,new,np.arange(len(new["ids"])),base,source,
                selected,run,out,"new",args.workers)
    if args.phase in ("all","previous"):
        prior=dict(np.load(args.recent))
        measure(net,prior,np.arange(len(prior["ids"])),base,source,
                selected,run,out,"previous",args.workers)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("results/qwen3_04"))
    p.add_argument("--examples",type=Path,default=Path("runs/qwen3_02/examples.npz"))
    p.add_argument("--previous",type=Path,default=Path("runs/qwen3_03/fresh.npz"))
    p.add_argument("--recent",type=Path,default=Path("runs/qwen3_04/new.npz"))
    p.add_argument("--run",type=Path,default=Path("runs/qwen3_05"))
    p.add_argument("--output",type=Path,default=Path("results/qwen3_05"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--groups",type=int,default=1024)
    p.add_argument("--seed",type=int,default=5110)
    p.add_argument("--model",type=Path)
    p.add_argument("--phase",choices=["all","validation","test","new","previous"],default="all")
    main(p.parse_args())
