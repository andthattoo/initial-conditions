"""Experiment 04. Generate token and cue phases analytically for frozen Qwen writes."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
from compress_values import compare, dump
from law_probes import new_probes
from memory_load import load_cases
from phase_memory import Memory, apply_readout, banks, decode, stream, terminal, tokenize
from phase_rules import ANALYTIC, RULES, PhaseRule, phase_indices, MODULI


def diagnostics(m, baseline):
    """Report within-role coherence and count exactly equal product vectors."""
    code = m.resolved_code()
    v,c = banks(code,32)
    result = {}
    ix = np.triu_indices(192,1)
    for i,bank in enumerate((v,c)):
        # Offline diagnostic only. The deployed lookup does not need these matrices.
        z = bank[:].astype(np.complex128)
        a = np.abs(z @ z.conj().T)[ix]/32
        ref = baseline.code[i].astype(np.complex128)
        b = np.abs(ref @ ref.conj().T)[ix]/32
        result[("value","cue")[i]] = dict(coherence=float(a.max()),
            similarity_corr=float(np.corrcoef(a,b)[0,1]))
    if isinstance(m.code,PhaseRule) and m.code.rule in ANALYTIC:
        name = m.code.rule
        a,b = [phase_indices(name,np.arange(192),r) for r in (0,1)]
        products = (a[:,None]+b[None,:])%MODULI[RULES.index(name)]
        # k=0 fixes the global phase. No tolerance or rounding in the collision count.
        signatures = products.astype(np.uint8).reshape(-1,32).view("V32")
        result["distinct_products"] = int(len(np.unique(signatures)))
    return result


def build(args):
    """Export deployable files, reload them and verify all non-phase tensors."""
    folder = args.source
    q5 = Memory.load(folder/"q5.npz")
    lossless = Memory.load(folder/"lossless.npz")
    prev = json.loads((args.origin/"summary.json").read_text())
    seed = prev["capture"]["seed"]+19
    assert np.array_equal(q5.code, lossless.code)
    rules = {name:PhaseRule(name,seed if name=="seeded" else 0) for name in RULES}
    files, meta = {"stored":q5}, {}
    for name in ("stored",*RULES,"seeded_lossless"):
        ref = lossless if name=="seeded_lossless" else q5
        if name=="stored":
            file=folder/"q5.npz"
        else:
            file=args.output/(name+".npz")
            code=rules["seeded"] if name=="seeded_lossless" else rules[name]
            replace(ref,code=code).save(file)
            files[name]=Memory.load(file)
        m=files[name]
        for k in ("alphabet","gains","bias"):
            np.testing.assert_array_equal(getattr(m,k),getattr(ref,k))
        assert m.law==ref.law and m.table.packed.tobytes()==ref.table.packed.tobytes()
        if name=="seeded_lossless":
            if m.resolved_code().tobytes()!=ref.code.tobytes():
                raise RuntimeError("Seed replay differs from saved phases in this NumPy environment")
        meta[name]=dict(bytes=file.stat().st_size, table_bytes=m.table.nbytes,
                        phase_bytes=m.code.nbytes if name=="stored" else m.code.packed.nbytes,
                        geometry=diagnostics(m,q5))
    dump(args.output/"models.json",meta)
    return files,prev


def run_memory(m, ids, workers=4, edit=None):
    """Step through every token, independently per batch. No full phase cache for laws."""
    code=m.resolved_code()
    x=tokenize(ids,m.alphabet)
    def step(j):
        sl=slice(j,j+32)
        e=None if edit is None else (edit[0][sl],edit[1][sl])
        return stream(x[sl],code,m.law,e)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        z=np.concatenate(list(pool.map(step,range(0,len(ids),32))))
    r=decode(x,z,code,m.law)
    if edit is None:
        # Compare with the independent convolution on a batch, before decoding.
        np.testing.assert_allclose(z[:32], terminal(x[:32],code,m.law),rtol=2e-5,atol=3e-5)
    w=apply_readout(x,r,m.table,m.gains,m.bias)
    if not np.isfinite(w).all():
        raise ValueError("Invalid writes")
    return m.alphabet[r["first"]],w,r


def stress(models,d,split):
    """Auxiliary load sweep using the Green function, with no parameter changes."""
    sub = dict(d,split=np.where(d["split"]==split,"test","skip"))
    out={}
    for count in (0,2,4,8):
        rows=load_cases(sub,count,2112)
        out[str(count+2)]=dict(n=len(rows["ids"]))
        for name,m in models.items():
            tokens,_,_=m.predict(rows["ids"],sequential=False)
            out[str(count+2)][name]=int(np.sum(tokens==rows["target"]))
    return out


def evaluate(models,net,d,split,tag,args):
    from trace_heads import forward
    t=time.monotonic()
    ix=np.flatnonzero(d["split"]==split)
    assert np.array_equal(ix%4,np.arange(len(ix))%4)
    draws=np.random.default_rng(4110).integers(len(ix)//4,size=(5000,len(ix)//4))
    hard=d["hard"][ix]
    position=d["positions"][ix,d["query"][ix]]
    truth=d["target"][ix]
    results={}
    dst=args.run/tag
    dst.mkdir(parents=True,exist_ok=True)
    for name,m in models.items():
        started=time.monotonic()
        tokens,w,read=run_memory(m,d["ids"][ix],args.workers)
        elapsed=time.monotonic()-started
        pred=forward(net,d,ix,32,patch=w)
        hit=tokens==truth
        if name=="stored":
            ref_pred,ref_w,ref_read,ref_tokens=pred,w,read,tokens
        row=compare(ref_pred,pred,d,ix,draws)
        row.update(standalone=int(hit.sum()),shared=int(hit[hard].sum()),
            shared_n=int(hard.sum()), changed_recall=int(np.sum(tokens!=ref_tokens)),
            recall_won=int(np.sum(hit & (ref_tokens!=truth))),
            recall_lost=int(np.sum(~hit & (ref_tokens==truth))),
            competitor_changed=int(np.sum((read["second"]!=ref_read["second"]) & hard)),
            duplicate_hits=int(np.sum(read["dual"]==hard)),
            age_mae=float(np.mean(abs(read["age"]-(127-position)))),
            age_vs_base=float(np.mean(abs(read["age"]-ref_read["age"]))),
            relative_write_error=(np.linalg.norm(w-ref_w,axis=(0,2))/
                                  np.linalg.norm(ref_w,axis=(0,2))).tolist(),
            seconds_memory=elapsed)
        np.savez(dst/(name+".npz"),**pred,**read,retrieval=tokens,writes=w)
        results[name]=row
        print(tag,name,"recall",row["standalone"],"Qwen",row["hits"],"changed",row["changed"],
              "logp delta",round(row["delta_logp"],5),"elapsed",round(time.monotonic()-t,1),flush=True)
    report=dict(n=len(ix),groups=len(ix)//4,rows=results)
    dump(args.output/(tag+".json"),report)
    return report


def select(rows):
    """Choose one analytic rule using validation only. Evaluate controls separately."""
    baseline=rows["stored"]
    def key(name):
        r=rows[name]
        # Prioritize no loss on either validation task, then recall and agreement.
        return (r["standalone"]>=baseline["standalone"] and r["hits"]>=baseline["hits"],
                r["standalone"], -r["changed"], r["hits"], r["delta_logp"])
    return max(ANALYTIC,key=key)


def main(args):
    from check_env import model, snapshot
    from trace_heads import NAMES
    start=time.monotonic()
    args.run.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    original=dict(np.load(args.examples,allow_pickle=False))
    old=dict(np.load(args.previous,allow_pickle=False))
    models,prev=build(args)
    path=snapshot(args.model)
    if prev["capture"]["revision"]!=path.name or prev["capture"]["heads"]!=NAMES:
        raise ValueError("Mismatched checkpoint")
    net=model(path)
    if args.phase in ("all","validation"):
        comparing={k:models[k] for k in ("stored",*RULES)}
        val=evaluate(comparing,net,original,"val","validation",args)
        best=select(val["rows"])
        plan=dict(selected=best,seed=args.seed,groups=args.groups,revision=path.name,heads=NAMES,
                  split="validation",law_candidates=list(ANALYTIC))
        dump(args.output/"plan.json",plan)
        print("Selected",best,flush=True)
    if args.phase=="validation":
        return
    plan=json.loads((args.output/"plan.json").read_text())
    best=plan["selected"]
    if (args.seed,args.groups)!=(plan["seed"],plan["groups"]):
        raise ValueError("Use the frozen plan")
    finalists={k:models[k] for k in ("stored",best)}
    if args.phase in ("all","test"):
        # Small test repeats all controls. The larger tests use the locked rule.
        evaluate({k:models[k] for k in ("stored",*RULES)},net,original,"test","test",args)
        dump(args.output/"load.json",stress({k:models[k] for k in ("stored",*RULES)},original,"test"))
    if args.phase in ("all","new"):
        new=new_probes(original,old,seed=args.seed,groups=args.groups)
        np.savez(args.run/"new.npz",**new)
        evaluate(finalists,net,new,"test","new",args)
    if args.phase in ("all","previous"):
        evaluate(finalists,net,old,"test","previous",args)
    print("Elapsed seconds",round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("results/qwen3_03"))
    p.add_argument("--origin",type=Path,default=Path("results/qwen3_02"))
    p.add_argument("--examples",type=Path,default=Path("runs/qwen3_02/examples.npz"))
    p.add_argument("--previous",type=Path,default=Path("runs/qwen3_03/fresh.npz"))
    p.add_argument("--run",type=Path,default=Path("runs/qwen3_04"))
    p.add_argument("--output",type=Path,default=Path("results/qwen3_04"))
    p.add_argument("--model",type=Path)
    p.add_argument("--seed",type=int,default=4109)
    p.add_argument("--groups",type=int,default=1024)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--phase",choices=["all","validation","test","new","previous"],default="all")
    main(p.parse_args())
