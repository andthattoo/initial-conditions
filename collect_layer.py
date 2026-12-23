"""Capture the full layer-16 attention branch on training data only."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from check_env import model, snapshot
import torch

LAYER=16
REVISION="c1899de289a04d12100db370d81485cdf75e47ca"


def checkpoint(location=None):
    path=snapshot(location)
    if path.name!=REVISION:
        raise ValueError("Unexpected Qwen revision")
    net=model(path)
    c=net.config
    if (c.num_hidden_layers,c.num_attention_heads,c.head_dim,c.hidden_size)!=(28,16,128,1024):
        raise ValueError("Unexpected Qwen layout")
    return net


def inputs():
    return dict(np.load("runs/qwen3_02/examples.npz",allow_pickle=False))


def main(args):
    start=time.monotonic()
    run=args.run
    run.mkdir(parents=True,exist_ok=True)
    examples=inputs()
    ix=np.flatnonzero(examples["split"]=="train")
    ids=examples["ids"][ix]
    y=examples["target"][ix]
    net=checkpoint(args.model)
    branch=net.model.layers[LAYER].self_attn
    params={name:p.numel() for name,p in branch.named_parameters()}
    print("Replacing",params,flush=True)
    # The cache contains no test examples. Store post-projection residuals at all times.
    projected=np.lib.format.open_memmap(run/"train_branch.npy",mode="w+",dtype="<f2",
                                         shape=(*ids.shape,net.config.hidden_size))
    grads=[]
    tops=[]
    recorded=[]
    def record(module,inputs,out):
        v=out[0].detach().requires_grad_(True)
        recorded.append(v)
        return v,out[1]
    handle=branch.register_forward_hook(record)
    try:
        for i in range(0,len(ids),args.batch):
            sl=slice(i,i+args.batch)
            x=torch.as_tensor(ids[sl],device=net.device)
            target=torch.as_tensor(y[sl],device=net.device)
            logits=net(x,use_cache=False,logits_to_keep=1).logits[:,-1].float()
            v,=recorded
            recorded.clear()
            projected[sl]=v.detach().half().cpu().numpy()
            own=logits.gather(1,target[:,None])[:,0]
            other=logits.scatter(1,target[:,None],float("-inf"))
            g,=torch.autograd.grad((own-torch.logsumexp(other,dim=1)).sum(),v)
            grads.append(g[:,-1].float().cpu().numpy())
            tops.append(logits.detach().argmax(-1).cpu().numpy())
            del logits,own,other,g,v
            if (i+args.batch)%(args.batch*16)==0 or i+args.batch>=len(ids):
                print("Teacher",min(i+args.batch,len(ids)),len(ids),round(time.monotonic()-start,1),flush=True)
    finally:
        handle.remove()
    projected.flush()
    grad=np.concatenate(grads)
    if not np.isfinite(grad).all() or not all(np.isfinite(projected[i:i+32]).all() for i in range(0,len(ids),32)):
        raise ValueError("Nonfinite teacher measurements")
    np.savez(run/"train.npz",ix=ix,ids=ids,gradient=grad,target=y,top=np.concatenate(tops))
    report=dict(revision=REVISION,layer=LAYER,heads=16,head_width=128,
                train_sequences=len(ids),tokens=ids.size,projection_parameters=params,
                attention_parameters=sum(params.values()),model_parameters=sum(p.numel() for p in net.parameters()),
                gradient="labelled training log odds, final token, post o_proj",
                seconds=time.monotonic()-start)
    (run/"capture.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--run",type=Path,default=Path("runs/qwen3_06"))
    main(p.parse_args())
