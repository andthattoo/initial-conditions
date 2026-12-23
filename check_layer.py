"""Audit causality and full-vocabulary next-token behavior within interior sequences."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from collect_layer import checkpoint,LAYER
from layer_ring import SharedRing,install
from validate_layer import dump,replace_weights


@torch.inference_mode()
def dense(net,d,batch,baseline=None):
    """All 127 known next tokens per input. The final row has no next token."""
    ids=torch.as_tensor(d["ids"],device=net.device)
    at=torch.as_tensor(d["at"],device=ids.device)
    query=torch.zeros_like(ids,dtype=torch.bool).scatter_(1,at,True)
    after=torch.zeros_like(ids,dtype=torch.bool).scatter_(1,at+1,True)
    hidden=[]
    outputs=[]
    predictions=[]
    layer=net.model.layers[LAYER].self_attn
    grabbed=[]
    def record(module,args,out):
        grabbed.append(out[0].detach())
    hook=layer.register_forward_hook(record)
    try:
        for i in range(0,len(ids),batch):
            sl=slice(i,i+batch)
            h=net.model(input_ids=ids[sl],use_cache=False).last_hidden_state
            output,=grabbed
            grabbed.clear()
            if baseline is None:
                hidden.append(h.cpu())
                outputs.append(output.cpu())
            else:
                teacher=baseline[0][sl].to(ids.device)
                ref=baseline[1][sl].to(ids.device).float()
            y=ids[sl,1:].reshape(-1)
            z=h[:,:-1].reshape(len(y),-1)
            if baseline is not None:
                original=teacher[:,:-1].reshape(len(y),-1)
            for j in range(0,len(y),256):
                s=slice(j,j+256)
                ll=net.lm_head(z[s]).float().log_softmax(-1)
                top=ll.argmax(-1)
                nll=-ll.gather(1,y[s,None])[:,0]
                if baseline is not None:
                    teacher_ll=net.lm_head(original[s]).float().log_softmax(-1)
                    agreement=teacher_ll.argmax(-1)==top
                    kl=(teacher_ll.exp()*(teacher_ll-ll)).sum(-1)
                    del teacher_ll
                else:
                    agreement=torch.ones_like(top,dtype=torch.bool)
                    kl=torch.zeros_like(nll)
                predictions.append(torch.stack((top==y[s],nll,agreement,kl,top),dim=1).cpu())
                del ll
            if baseline is not None:
                err=(ref-output.float()).square().sum(-1)
                outputs.append(torch.stack((err,ref.square().sum(-1)),dim=-1).cpu())
            if i%(batch*8)==0:
                print("Dense",i,len(ids),flush=True)
    finally:
        hook.remove()
    all_stats=torch.cat(predictions).reshape(len(ids),ids.shape[1]-1,5).double()
    if not torch.isfinite(all_stats).all():
        raise ValueError("Nonfinite dense scores")
    masks=dict(all=torch.ones_like(query),query=query,nonquery=~query,
               following_answer=after,other=~(after|query))
    summary={}
    if baseline is not None:
        residuals=torch.cat(outputs).double()
    for key,mask in masks.items():
        subset=all_stats[mask[:,:-1].cpu()]
        summary[key]=dict(n=len(subset),hits=int(subset[:,0].sum()),accuracy=float(subset[:,0].mean()),
            nll=float(subset[:,1].mean()),agreement=float(subset[:,2].mean()),kl=float(subset[:,3].mean()))
        if baseline is not None:
            err,power=residuals[mask.cpu()].sum(0)
            summary[key]["relative_branch_l2"]=float((err/power).sqrt())
    return summary,all_stats.numpy(),(torch.cat(hidden),torch.cat(outputs)) if baseline is None else None


@torch.inference_mode()
def causal_audit(net,d,batch):
    branch=net.model.layers[LAYER].self_attn
    ids=torch.as_tensor(d["ids"],device=net.device)
    at=torch.as_tensor(d["at"],device=net.device)
    target=torch.as_tensor(d["target"],device=net.device)
    # Strictly truncate the inputs, scoring every query before exposing its answer.
    truncated=torch.empty_like(target)
    full=torch.empty_like(target)
    for i in range(0,len(ids),batch):
        sl=slice(i,i+batch)
        h=net.model(input_ids=ids[sl],use_cache=False).last_hidden_state
        full[sl]=net.lm_head(h[torch.arange(len(h),device=ids.device)[:,None],at[sl]]).argmax(-1)
    for position in at.unique().tolist():
        rows,cols=(at==position).nonzero(as_tuple=True)
        for i in range(0,len(rows),batch):
            r=rows[i:i+batch]
            ll=net(input_ids=ids[r,:position+1],use_cache=False,logits_to_keep=1).logits
            truncated[r,cols[i:i+batch]]=ll[:,0].argmax(-1)
    # Check every lattice output with future tokens changed, including the answer.
    small=ids[:8]
    ref=branch.run(small)[0]
    suffix_error=0.
    for t in (0,1,2,17,31,58,80,99,126):
        x=small.clone()
        x[:,t+1:]=branch.alphabet[(torch.searchsorted(branch.alphabet,x[:,t+1:].contiguous())+1)%192]
        altered=branch.run(x)[0]
        suffix_error=max(suffix_error,float((ref[:,:t+1]-altered[:,:t+1]).abs().max()))
    if suffix_error!=0:
        raise RuntimeError("Suffix affected an earlier write")
    # Real DynamicCache decode at one input token per step with the module installed.
    cache=None
    accumulated=[]
    top=[]
    writes=[]
    def record(module,args,out):
        writes.append(out[0].clone())
    handle=branch.register_forward_hook(record)
    try:
        for j in range(small.shape[1]):
            result=net(input_ids=small[:,j:j+1],past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=result.past_key_values
            top.append(result.logits[:,0].argmax(-1))
            accumulated.append(branch.last[2])
    finally:
        handle.remove()
    seq=torch.stack(top,dim=1)
    a=seq.gather(1,at[:len(small)])
    streamed=torch.cat(writes,dim=1)
    relative=float((streamed.float()-ref.bfloat16().float()).norm()/ref.bfloat16().float().norm())
    if cache._lattice16.count!=128 or relative>0.005:
        raise ValueError("Streaming state diverged")
    return dict(trimmed_queries=at.numel(),trimmed_hits=int((truncated==target).sum()),
                full_hits=int((full==target).sum()),trimmed_top_changed=int((truncated!=full).sum()),
                max_suffix_effect=suffix_error,cache_sequences=len(small),cache_steps=128,
                cache_queries=a.numel(),cache_hits=int((a==target[:len(small)]).sum()),
                cache_top_changed=int((a!=full[:len(small)]).sum()),cache_relative_branch_l2=relative,
                cache_state_bytes=cache._lattice16.field[0].numel()*cache._lattice16.field.element_size())


def main(args):
    d=dict(np.load(args.run/"interior.npz",allow_pickle=False))
    plan=json.loads((args.output/"plan.json").read_text())
    net=checkpoint(args.model)
    report={}
    report["intact"],values,baseline=dense(net,d,args.batch)
    np.save(args.run/"interior"/"dense_intact.npy",values)
    print("Intact",report["intact"]["all"],flush=True)
    ring=SharedRing.load(args.output/"selected.npz",net.device)
    install(net,ring)
    for name in ("selected","compact"):
        if name not in plan["chosen"]:
            continue
        replace_weights(ring,args.output/(name+".npz"))
        report[name],values,_=dense(net,d,args.batch,baseline)
        np.save(args.run/"interior"/("dense_"+name+".npy"),values)
        print(name,report[name]["all"],flush=True)
        dump(args.output/"dense.json",report)
    replace_weights(ring,args.output/"selected.npz")
    check=causal_audit(net,d,args.batch)
    print("Causal checks",check,flush=True)
    dump(args.output/"causality.json",check)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path)
    p.add_argument("--run",type=Path,default=Path("runs/qwen3_06"))
    p.add_argument("--output",type=Path,default=Path("results/qwen3_06"))
    p.add_argument("--batch",type=int,default=32)
    main(p.parse_args())
