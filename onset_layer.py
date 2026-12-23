"""Confirm a causal match rule on a second set of disjoint copy problems.

Lock the rank-128 readout. The only change is the match rule in SharedRing.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import torch

from check_layer import dense,causal_audit
from collect_layer import checkpoint,inputs
from experiment_layer import predict,paired,terminal
from fresh_bindings import fresh_bindings
from interior_probes import make_interior
from layer_ring import SharedRing,install
from validate_layer import dump,replace_weights


def independent(run):
    d=inputs()
    alphabet=d["alphabet"]
    excluded=set(map(tuple,d["ids"][:,-2:]))
    for filename in ("qwen3_03/fresh.npz","qwen3_04/new.npz","qwen3_05/new.npz","qwen3_05/task/fresh.npz"):
        with np.load(Path("runs")/filename,allow_pickle=False) as z:
            excluded.update(map(tuple,z["ids"][:,-2:]))
    for tag in ("interior","fresh"):
        with np.load(run/(tag+".npz"),allow_pickle=False) as a:
            excluded.update(tuple(row[t-1:t+1]) for row,ts in zip(a["ids"],a["at"]) for t in ts)
    earlier=len(excluded)
    pairs=np.asarray(sorted(excluded))
    d=fresh_bindings(dict(ids=pairs,alphabet=alphabet),seed=6233,groups=256)
    fresh=terminal(d,slice(None))
    new=set(map(tuple,fresh["ids"][:,-2:]))
    assert len(new)==512 and not new & excluded
    excluded.update(new)
    interior=make_interior(alphabet,excluded,groups=256,seed=6234)
    addresses={tuple(row[t-1:t+1]) for row,ts in zip(interior["ids"],interior["at"]) for t in ts}
    assert len(addresses)==1024 and not addresses & excluded
    return dict(interior=interior,fresh=fresh),earlier


def all_position_intervals(data,base,stats,plan):
    y=data["ids"][:,1:]
    ix=np.arange(len(y))[:,None]
    mask=np.zeros(y.shape,dtype=bool)
    mask[ix,data["at"]]=True
    first=np.zeros_like(mask)
    first[ix,data["at"]-1]=True
    after=np.zeros_like(mask)
    ok=data["at"]+1<y.shape[1]
    after[np.broadcast_to(ix,data["at"].shape)[ok],data["at"][ok]+1]=True
    groups=np.unique(data["group"])
    np.testing.assert_array_equal(data["group"],np.repeat(groups,2))
    draws=np.random.default_rng(plan["bootstrap_seed"]).integers(len(groups),size=(plan["bootstrap"],len(groups)))
    out={}
    for name,use in dict(all=np.ones_like(mask),cue_first=first,query=mask,
                         after_answer=after,elsewhere=~(mask|first|after)).items():
        denom=use.reshape(len(groups),-1).sum(1)
        change=((stats[:,:,0]-base[:,:,0])*use).reshape(len(groups),-1).sum(1)
        sample=change[draws].sum(1)/denom[draws].sum(1)
        out[name]=dict(n=int(use.sum()),native=int(base[:,:,0][use].sum()),
            ring=int(stats[:,:,0][use].sum()),paired_95=np.quantile(sample,[.025,.975]).tolist(),
            gained=int(((stats[:,:,0]>base[:,:,0])&use).sum()),
            lost=int(((stats[:,:,0]<base[:,:,0])&use).sum()),
            native_nll=float(base[:,:,1][use].mean()),ring_nll=float(stats[:,:,1][use].mean()))
    return out


def evaluate(run,out,batch=32,model=None):
    plan=json.loads((out/"plan.json").read_text())
    run2=run/"onset"
    run2.mkdir(parents=True,exist_ok=True)
    data,excluded=independent(run)
    for k,d in data.items():
        np.savez(run2/(k+".npz"),**d)
    net=checkpoint(model)
    ring=SharedRing.load(out/"compact.npz",net.device)
    ring.policy="onset"
    ring.save(out/"onset.npz")
    ring=SharedRing.load(out/"onset.npz",net.device)
    report=dict(excluded_addresses=excluded,final_seed=6233,interior_seed=6234,
                source="compact",bytes=(out/"onset.npz").stat().st_size,
                description="New addresses. Reuse rank-128 weights with a causal change to matching.",
                interior={},fresh={},dense={})
    baseline={}
    def measure(name):
        for tag,d in data.items():
            a=predict(net,d,batch)
            if name=="intact":
                baseline[tag]=a
            np.savez(run2/(tag+"_"+name+".npz"),**a)
            r=paired(d,baseline[tag],a,plan)
            report[tag][name]=r
            print(name,tag,r["hits"],d["target"].size,r["by_slot"],flush=True)

    def evaluate_dense(name,reference=None):
        stats,details,cache=dense(net,data["interior"],batch,reference)
        report["dense"][name]=stats
        np.save(run2/("dense_"+name+".npy"),details)
        print(name,stats["all"],flush=True)
        return details,cache

    measure("intact")
    ref,cache=evaluate_dense("intact")
    install(net,ring)
    replace_weights(ring,out/"compact.npz")
    measure("compact")
    replace_weights(ring,out/"onset.npz")
    measure("onset")
    stats,_=evaluate_dense("onset",cache)
    report["detail"]=all_position_intervals(data["interior"],ref,stats,plan)
    dump(out/"onset.json",report)
    report["causality"]=causal_audit(net,data["interior"],batch)
    print(report["causality"],flush=True)
    dump(out/"onset.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path)
    p.add_argument("--run",type=Path,default=Path("runs/qwen3_06"))
    p.add_argument("--output",type=Path,default=Path("results/qwen3_06"))
    p.add_argument("--batch",type=int,default=32)
    a=p.parse_args()
    evaluate(a.run,a.output,a.batch,a.model)
