"""Evaluate the locked layer replacement against intact Qwen on paired probes."""
import argparse
from pathlib import Path
import json
import time
import numpy as np
import torch

from collect_layer import checkpoint,inputs,LAYER
from layer_ring import SharedRing,install
from validate_layer import dump,NullBranch,replace_weights
from fresh_bindings import fresh_bindings
from interior_probes import make_interior


def terminal(d,ix):
    x=d["ids"][ix]
    return dict(ids=x,at=np.full((len(x),1),x.shape[1]-1,dtype=np.int64),
                target=d["target"][ix,None],group=d["group"][ix],hard=d["hard"][ix])


def probes(plan,run):
    d=inputs()
    alphabet=d["alphabet"]
    old=[d]+[dict(np.load("runs/"+file,allow_pickle=False)) for file in (
        "qwen3_03/fresh.npz","qwen3_04/new.npz","qwen3_05/new.npz","qwen3_05/task/fresh.npz")]
    if not all(np.array_equal(item["alphabet"],alphabet) for item in old):
        raise ValueError("Mismatched vocabulary")
    pairs=np.concatenate([item["ids"][:,-2:] for item in old],axis=0)
    prior=dict(alphabet=alphabet,ids=pairs)
    fresh=fresh_bindings(prior,seed=plan["seed"],groups=plan["groups"])
    excluded=set(map(tuple,pairs))
    new=set(map(tuple,fresh["ids"][:,-2:]))
    if len(new)!=plan["groups"]*2 or new & excluded:
        raise ValueError("Fresh probe overlap")
    interior=make_interior(alphabet,excluded|new,plan["interior_groups"],plan["interior_seed"])
    addresses={tuple(row[t-1:t+1]) for row,ts in zip(interior["ids"],interior["at"]) for t in ts}
    if len(addresses)!=4*plan["interior_groups"] or addresses & (excluded|new):
        raise ValueError("Interior query overlap")
    np.testing.assert_array_equal(np.take_along_axis(interior["ids"],interior["at"]+1,axis=1),
                                  interior["target"])
    data=dict(test=terminal(d,d["split"]=="test"),interior=interior,
              fresh=terminal(fresh,slice(None)))
    for name,value in data.items():
        np.savez(run/(name+".npz"),**value)
    return data


@torch.inference_mode()
def predict(net,d,batch):
    branch=net.model.layers[LAYER].self_attn
    before=branch.tokens if isinstance(branch,SharedRing) else 0
    values=[]
    for i in range(0,len(d["ids"]),batch):
        sl=slice(i,i+batch)
        ids=torch.as_tensor(d["ids"][sl],device=net.device)
        at=torch.as_tensor(d["at"][sl],device=net.device)
        target=torch.as_tensor(d["target"][sl],device=net.device)
        # Query locations enter scoring only, after the model has processed every token.
        hidden=net.model(input_ids=ids,use_cache=False).last_hidden_state
        rows=torch.arange(len(ids),device=ids.device)[:,None]
        logits=net.lm_head(hidden[rows,at]).float()
        logp=logits.log_softmax(-1).gather(-1,target[...,None]).squeeze(-1)
        result=dict(top=logits.argmax(-1),logp=logp)
        if isinstance(branch,SharedRing):
            token,confidence,match=branch.last
            result.update(word=branch.alphabet[token[rows,at]],matched=match[rows,at],
                          confidence=confidence[rows,at],triggers=match.sum(-1))
        values.append({k:v.cpu().numpy() for k,v in result.items()})
    if isinstance(branch,SharedRing) and branch.tokens-before!=d["ids"].size:
        raise ValueError("Did not replace every position")
    return {k:np.concatenate([v[k] for v in values]) for k in values[0]}


def paired(d,ref,pred,plan):
    y=d["target"]
    now=pred["top"]==y
    old=ref["top"]==y
    if not np.isfinite(pred["logp"]).all():
        raise ValueError("Nonfinite log probabilities")
    groups,index,counts=np.unique(d["group"],return_inverse=True,return_counts=True)
    if np.ptp(counts)!=0:
        raise ValueError("Mismatched group sizes")
    diff=(now.astype(float)-old).mean(axis=1)
    per_group=np.bincount(index,weights=diff)/counts
    draws=np.random.default_rng(plan["bootstrap_seed"]).integers(len(groups),size=(plan["bootstrap"],len(groups)))
    ci=np.quantile(per_group[draws].mean(1),[.025,.975])
    out=dict(hits=int(now.sum()),accuracy=float(now.mean()),delta=float(diff.mean()),paired_95=ci.tolist(),
             gained=int((now & ~old).sum()),lost=int((old & ~now).sum()),
             changed=int((pred["top"]!=ref["top"]).sum()),logp=float(pred["logp"].mean(dtype=float)),
             by_slot=now.sum(0).tolist())
    if "hard" in d:
        out.update(shared=int(now[d["hard"]].sum()),distinct=int(now[~d["hard"]].sum()),
                   edit_pair_hits=int(now[:,0].reshape(-1,4)[:,:2].all(1).sum()))
    else:
        out.update(edit_pair_hits=int(now[:,0].reshape(-1,2).all(1).sum()))
    if "word" in pred:
        out.update(matched=int(pred["matched"].sum()),
                   correct_retrievals=int(((pred["word"]==y)&pred["matched"]).sum()),
                   other_triggers=int(pred["triggers"].sum()-pred["matched"].sum()))
    return out


def evaluate(run,out,batch=32,model=None):
    start=time.monotonic()
    plan=json.loads((out/"plan.json").read_text())
    data=probes(plan,run)
    net=checkpoint(model)
    block=net.model.layers[LAYER]
    results={k:dict(n=d["target"].size,groups=len(np.unique(d["group"])),
                    positions=d["ids"].size,rows={}) for k,d in data.items()}
    refs={}
    def measure(name):
        for tag,d in data.items():
            dest=run/tag
            dest.mkdir(exist_ok=True)
            a=predict(net,d,batch)
            if name=="intact":
                refs[tag]=a
            np.savez(dest/(name+".npz"),**a)
            r=paired(d,refs[tag],a,plan)
            results[tag]["rows"][name]=r
            print(f"{tag:10s} {name:12s} {r['hits']:4}/{d['target'].size}  "
                  f"{r['accuracy']:.2%}  logp {r['logp']:+.3f}  slots {r['by_slot']}  "
                  f"{time.monotonic()-start:.1f}s",flush=True)
            dump(out/(tag+".json"),results[tag])

    measure("intact")
    original=sum(p.numel() for p in net.parameters())
    removed=sum(p.numel() for p in block.self_attn.parameters())
    block.self_attn=NullBranch()
    measure("zero")
    ring=SharedRing.load(out/"selected.npz",net.device)
    install(net,ring)
    remaining=sum(p.numel() for p in net.parameters())
    assert original-remaining==removed==plan["capture"]["attention_parameters"]
    assert block.self_attn is ring and not list(ring.parameters())
    assert not any(n.startswith("model.layers.16.self_attn.") for n,_ in net.named_parameters())
    memory={}
    for name in plan["chosen"]:
        replace_weights(ring,out/(name+".npz"))
        weights=[v for v in (ring.left,ring.right) if v is not None]
        memory[name]=dict(weights=sum(v.numel() for v in weights),
                          bytes=(out/(name+".npz")).stat().st_size,
                          buffer_bytes=sum(x.numel()*x.element_size() for x in ring.buffers()))
        measure(name)
    for mode in ("no_binding","no_ring"):
        replace_weights(ring,out/"selected.npz",mode)
        measure(mode)
    dump(out/"audit.json",dict(layer=LAYER,model_parameters=original,other_parameters=remaining,
         removed=removed,removed_bfloat16_bytes=2*removed,replacements=memory,
         total_ring_positions=ring.tokens,calls=ring.calls,
         measured_seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path)
    p.add_argument("--run",type=Path,default=Path("runs/qwen3_06"))
    p.add_argument("--output",type=Path,default=Path("results/qwen3_06"))
    p.add_argument("--batch",type=int,default=32)
    a=p.parse_args()
    evaluate(a.run,a.output,a.batch,a.model)
