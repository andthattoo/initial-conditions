"""Follow-up: isolate heads using only training induction rows.

After discovery, vary the repeated cue length on paired held-out inputs and
zero the chosen head writes at the final position. Inspect the same heads'
uncompressed outputs via the primary geometry screen.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from check_env import model, snapshot
from survey import dump, survey


def paired_cues(data, rows, seed):
    """Match the earlier 1..6 symbols at the final position.

    Use a shared set of unique distractors for all six variants of each row.
    The earlier cue, its next token, the gap and the final token stay fixed.
    """
    rng=np.random.default_rng(seed)
    pool=np.unique(data["ids"][data["family"]=="random"])
    blocks=[]
    for r in rows:
        ids=data["ids"][r]
        p=len(ids)-1-data["gap"][r]
        assert p>=5 and data["gap"][r]>6
        base=ids.copy()
        base[-6:-1]=rng.choice(np.setdiff1d(pool,ids),size=5,replace=False)
        cases=[]
        for width in range(1,7):
            x=base.copy()
            x[-width:]=ids[p+1-width:p+1]
            assert x[p+1]==data["target"][r]
            cases.append(x)
        blocks.extend(cases)
    return np.stack(blocks)


@torch.inference_mode()
def identify(net,data):
    select=(data["split"]=="train")&(data["cue_len"]==6)
    indices=np.flatnonzero(select)
    if not len(indices):
        raise ValueError("No six-token cues in train")
    net.set_attn_implementation("eager")
    masses=[]
    for start in range(0,len(indices),16):
        ix=indices[start:start+16]
        ids=torch.as_tensor(data["ids"][ix],device=net.device)
        after=ids.shape[1]-data["gap"][ix]
        out=net.model(ids,output_attentions=True,use_cache=False)
        at=torch.as_tensor(after,device=net.device)[:,None,None]
        mass=torch.stack([a[:,:,-1,:].gather(-1,at.expand(-1,a.shape[1],1)).squeeze(-1)
                          for a in out.attentions],dim=1)
        masses.append(mass.float().cpu().numpy())
        del out
    net.set_attn_implementation("sdpa")
    means=np.concatenate(masses).mean(0)
    top=[tuple(map(int,np.unravel_index(i,means.shape))) for i in np.argsort(-means.ravel())[:4]]
    controls=[]
    for layer,_ in top:
        available=[(layer,int(k)) for k in np.argsort(abs(means[layer]-np.median(means[layer])))
                   if (layer,k) not in top+controls]
        controls.append(available[0])
    def info(heads):
        return [dict(layer=l,head=h,mass=float(means[l,h])) for l,h in heads]
    return top,controls,{"train_count":len(indices),"top":info(top),"controls":info(controls)}


def hooks(net,heads,record=None):
    hd=net.config.head_dim
    def callback(layer,head,index):
        def modify(module,args):
            x=args[0]
            sl=slice(hd*head,hd*(head+1))
            if record is None:
                changed=x.clone()
                changed[:,-1,sl]=0
                return (changed,)
            record[index]=x[:,:,sl]
        return modify
    return [net.model.layers[l].self_attn.o_proj.register_forward_pre_hook(callback(l,h,j))
            for j,(l,h) in enumerate(heads)]


@torch.inference_mode()
def assess(net,ids,targets,heads):
    results=[]
    handles=hooks(net,heads)
    try:
        for i in range(0,len(ids),32):
            x=torch.as_tensor(ids[i:i+32],device=net.device)
            target=torch.as_tensor(targets[i:i+32],device=net.device)
            logits=net(x,use_cache=False,logits_to_keep=1).logits[:,-1].float()
            top=logits.argmax(-1)
            logp=logits.log_softmax(-1).gather(1,target[:,None])[:,0]
            results.append(torch.stack([top==target,logp],dim=-1).cpu().numpy())
    finally:
        for handle in handles:
            handle.remove()
    all_rows=np.concatenate(results).reshape(-1,6,2)
    return [{"width":i+1, "n":len(all_rows),"hits":int(v[:,0].sum()),
             "mean_logp":float(v[:,1].mean())} for i,v in enumerate(all_rows.transpose(1,0,2))]


@torch.inference_mode()
def capture(net,data,heads,path,source):
    ids=data["ids"]
    count,length=ids.shape
    x=np.lib.format.open_memmap(path/f"{source}.npy",dtype=np.float16,mode="w+",
              shape=(len(heads),1,count,length,net.config.head_dim))
    buf={}
    handles=hooks(net,heads,buf)
    try:
        for i in range(0,count,32):
            inputs=torch.as_tensor(ids[i:i+32],device=net.device)
            net.model(inputs,use_cache=False)
            x[:,0,i:i+32]=torch.stack([buf[j] for j in range(len(heads))]).half().cpu().numpy()
            buf.clear()
    finally:
        for h in handles:
            h.remove()
    x.flush()


def run(args):
    import shutil
    path=snapshot(args.model)
    data=dict(np.load(args.run/"tokens.npz",allow_pickle=False))
    meta=json.loads((args.run/"run.json").read_text())
    sub=args.run/"individual_heads"
    sub.mkdir(exist_ok=True)
    seed=meta["seed"]
    if path.name!=meta["revision"]:
        raise ValueError("Different checkpoint")
    net=model(path)
    top,controls,report=identify(net,data)
    print("Selected on train:",report,flush=True)
    rows=np.flatnonzero((data["split"]=="test")&(data["target"]>=0))
    ids=paired_cues(data,rows,seed+987)
    targets=np.repeat(data["target"][rows],6)
    report["test"]={}
    for kind,heads in [("intact",[]),("top_one",top[:1]),("top_four",top),("control_four",controls)]:
        scores=assess(net,ids,targets,heads)
        report["test"][kind]=scores
        print(kind,[s["hits"] for s in scores],flush=True)

    # Reuse the primary split, target projections, controls and thresholds.
    heads=top+controls
    capture(net,data,heads,sub,"qwen")
    del net
    torch.manual_seed(seed+1)
    net=model(path,random_init=True)
    capture(net,data,heads,sub,"random_init")
    del net
    for name in ("tokens.npz","qwen_targets.npy","random_init_targets.npy"):
        shutil.copyfile(args.run/name,sub/name)
    meta.update(streams=[f"L{l}H{h}" for l,h in heads],layers=1,features=128,
                description="Read layer and head from stream label. Single-slot layer axis.")
    dump(sub/"run.json",meta)
    args.output.mkdir(parents=True,exist_ok=True)
    dump(args.output/"intervention.json",report)
    survey(sub,args.output,workers=2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    run(p.parse_args())
