"""Train-only first-order calibration of Fourier value synthesis.

The gradient of the retrieved word's log odds is measured at the original
four-head replacement. A regularized least-squares solve preserves that
direction for each training context. No teacher weights are updated.
"""
from pathlib import Path
import argparse
import json
from dataclasses import replace
import time

from experiment_values import measure, prepare, dump, independent
from phase_memory import Memory, features
from value_laws import basis, build
from packed_values import pack
import numpy as np


def map_weights(x,read,gains,n):
    """L[i,h,t] maps value rows to a write before the additive bias."""
    terms,_=features(x,read)
    L=np.zeros((len(x),gains.shape[1],n),dtype=np.float64)
    for j,(tokens,s) in enumerate(terms):
        L[np.arange(len(x)),:,tokens] += s[:,None]*gains[j]
    return L


def sensitivities(net, ids, patch, retrieved, batch):
    """One gradient per sequence. Different sequences have independent graphs."""
    import torch
    from trace_heads import FourHeads
    out=[]
    assert not any(p.requires_grad for p in net.parameters())
    with FourHeads(net,"patch") as hooks:
        for i in range(0,len(ids),batch):
            sl=slice(i,i+batch)
            x=torch.as_tensor(ids[sl],device=net.device)
            token=torch.as_tensor(retrieved[sl],device=net.device)
            w=torch.as_tensor(patch[sl],device=net.device).requires_grad_(True)
            hooks.patch=w
            logits=net(x,use_cache=False,logits_to_keep=1).logits[:,-1].float()
            own=logits.gather(1,token[:,None])[:,0]
            other=logits.scatter(1,token[:,None],float("-inf"))
            margin=own-torch.logsumexp(other,dim=1)
            g,=torch.autograd.grad(margin.sum(),w)
            out.append(g.detach().cpu().numpy())
            del logits,own,other,margin,g,w
            hooks.patch=None
            if (i+batch)%(batch*24)==0 or i+batch>=len(ids):
                print("Calibrating",min(i+batch,len(ids)),"/",len(ids),flush=True)
    grad=np.concatenate(out)
    if not np.isfinite(grad).all() or not (np.linalg.norm(grad,axis=2).mean(0)>0).all():
        raise ValueError("Invalid patch gradients")
    return grad


def direction_fit(t,phi,L,g,penalty=.04):
    """Implicit Jacobian Gram solution. No per-token factors are serialized."""
    n,h,d=t.shape
    scale=np.sqrt(np.mean(t**2,axis=(0,2))).clip(min=1e-10)
    y=t/scale[None,:,None]
    coeff=(phi.T@y.reshape(n,h*d)).reshape(phi.shape[1],h,d)
    residual=y-(phi@coeff.reshape(len(coeff),-1)).reshape(n,h,d)
    u=g.astype(np.float64)*scale[None,:,None]
    # A row contains the outer product of the effective token features Z
    # and the scaled log-odds gradient u for each head. Sum the four kernels.
    z=L@phi
    kernel=np.zeros((len(u),len(u)))
    rhs=np.zeros(len(u))
    for j in range(h):
        zj=np.ascontiguousarray(z[:,j])
        uj=np.ascontiguousarray(u[:,j])
        kernel+=(zj@zj.T)*(uj@uj.T)
        rhs+=((L[:,j]@residual[:,j])*uj).sum(1)
    # Normalize row influence before ridge regularization.
    diag=kernel.diagonal().copy().clip(min=1e-12)
    kernel.flat[::len(kernel)+1]+=penalty*diag
    weights=np.linalg.solve(kernel,rhs)
    for j in range(h):
        coeff[:,j]+=z[:,j].T@(weights[:,None]*u[:,j])
    return coeff*scale[None,:,None]


def select_calibrated(rows):
    candidates=[k for k in rows if k!="stored"]
    def key(k):
        s=rows[k]
        ok=s["delta"]>=0 and s["delta_logp"]>=-.02 and s["changed"]<=.05*s["n"]
        return (not ok, s["table_bytes"] if ok else s["mean_abs_logp_diff"],
                -s["hits"],s["changed"])
    best=min(candidates,key=key)
    reduced=min((k for k in candidates if rows[k]["features"]<=128),key=key)
    return list(dict.fromkeys([best,reduced]))


def main(args):
    import torch
    from check_env import model,snapshot
    from trace_heads import NAMES
    t=time.monotonic()
    run,out=args.run/"calibration",args.output/"calibration"
    for folder in (run/"validation",out):
        folder.mkdir(parents=True,exist_ok=True)
    src=args.source/"poly31.npz"
    baseline=Memory.load(src)
    plan=json.loads((args.output/"plan.json").read_text())
    path=snapshot(args.model)
    if path.name!=plan["revision"] or NAMES!=plan["heads"]:
        raise ValueError("Mismatched teacher")
    d=dict(np.load(args.examples))
    net=model(path)
    if args.phase in ("all","validation"):
        ix=np.flatnonzero(d["split"]=="train")
        ids=d["ids"][ix]
        x,tok,w,read=prepare(baseline,d,ix,args.workers)
        L=map_weights(x,read,baseline.gains,len(baseline.alphabet))
        if args.reuse:
            with np.load(run/"directions.npz") as cache:
                np.testing.assert_array_equal(cache["ids"],ids)
                np.testing.assert_array_equal(cache["writes"],w)
                g=cache["grad"]
        else:
            g=sensitivities(net,ids,w,tok,args.batch)
            np.savez(run/"directions.npz",ids=ids,writes=w,grad=g)
            print("Peak PyTorch MiB",torch.cuda.max_memory_allocated()/2**20,flush=True)
        table=baseline.table[:].astype(float)
        names=[]
        for pairs in (16,32,48,64,80,88,92):
            phi=basis(np.arange(len(table)),"spread",pairs)
            coeff=direction_fit(table,phi,L,g)
            for bits in (3,4):
                name=f"grad{pairs}_q{bits}"
                encoded=pack(coeff,(bits,)*4)
                approx=(phi@encoded[:].reshape(len(coeff),-1)).reshape(table.shape)
                # Restore only the component lost to quantization.
                raw=(phi@coeff.reshape(len(coeff),-1)).reshape(table.shape)
                scale=(raw*raw).sum((0,2))/(raw*approx).sum((0,2))
                m=replace(baseline,table=build("spread",pairs,scale,encoded))
                m.save(run/"validation"/(name+".npz"))
                names.append(name)
        rows=measure(net,d,np.flatnonzero(d["split"]=="val"),baseline,src,
                     names,run,out,"validation",args.workers,assembled=True)
        selected=select_calibrated(rows)
        print("Calibrated choices",selected,flush=True)
        for name in selected:
            fn=name+".npz"
            (out/fn).write_bytes((run/"validation"/fn).read_bytes())
        dump(out/"plan.json",dict(selected=selected,train_rows=len(ix),ridge=.04,
                                   seed=plan["seed"],groups=plan["groups"],
                                   fitting="training retrieved-word log-odds gradients"))
    if args.phase=="validation":
        return
    selected=json.loads((out/"plan.json").read_text())["selected"]
    if args.phase in ("all","test"):
        measure(net,d,np.flatnonzero(d["split"]=="test"),baseline,src,
                selected,run,out,"test",args.workers)
    old=dict(np.load(args.previous))
    prior=dict(np.load(args.recent))
    if args.phase in ("all","new"):
        new=independent(d,old,prior,plan["seed"],plan["groups"])
        np.testing.assert_array_equal(new["ids"],np.load(args.run/"new.npz")["ids"])
        measure(net,new,np.arange(len(new["ids"])),baseline,src,
                selected,run,out,"new",args.workers)
    if args.phase in ("all","previous"):
        measure(net,prior,np.arange(len(prior["ids"])),baseline,src,
                selected,run,out,"previous",args.workers)
    print("Elapsed seconds", round(time.monotonic()-t,1), flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("results/qwen3_04"))
    p.add_argument("--examples",type=Path,default=Path("runs/qwen3_02/examples.npz"))
    p.add_argument("--previous",type=Path,default=Path("runs/qwen3_03/fresh.npz"))
    p.add_argument("--recent",type=Path,default=Path("runs/qwen3_04/new.npz"))
    p.add_argument("--run",type=Path,default=Path("runs/qwen3_05"))
    p.add_argument("--output",type=Path,default=Path("results/qwen3_05"))
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--model",type=Path)
    p.add_argument("--reuse",action="store_true",help="Re-use saved training gradients")
    p.add_argument("--phase",choices=["all","validation","test","new","previous"],default="all")
    main(p.parse_args())
