"""Select the layer-16 replacement on the existing validation split only."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from collect_layer import inputs,checkpoint
from layer_ring import D,LAYER,SharedRing,install
from fit_layer import candidate


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")


class NullBranch(nn.Module):
    def forward(self,hidden_states,**kwargs):
        return torch.zeros_like(hidden_states),None


def replace_weights(ring,path,mode="ring"):
    source=SharedRing.load(path)
    if not torch.equal(source.alphabet,ring.alphabet.cpu()):
        raise ValueError("Unexpected alphabet")
    ring.readout(source.left,source.right)
    ring.policy=source.policy
    ring.mode=mode


@torch.inference_mode()
def score(net,ids,y,batch):
    acc=[]
    ll=[]
    for i in range(0,len(ids),batch):
        sl=slice(i,i+batch)
        target=torch.as_tensor(y[sl],device=net.device)
        x=torch.as_tensor(ids[sl],device=net.device)
        logits=net(x,use_cache=False,logits_to_keep=1).logits[:,0].float()
        acc.append((logits.argmax(-1)==target).cpu())
        ll.append(logits.log_softmax(-1).gather(1,target[:,None]).cpu())
    return dict(n=len(y),hits=int(torch.cat(acc).sum()),logp=float(torch.cat(ll).mean()))


def select(rows,names):
    return max(names,key=lambda k:(rows[k]["hits"],rows[k]["logp"],-rows[k]["bytes"]))


def validate(run,out,batch=32,model=None):
    out.mkdir(parents=True,exist_ok=True)
    (run/"validation").mkdir(parents=True,exist_ok=True)
    data=inputs()
    ix=data["split"]=="val"
    ids,y=data["ids"][ix],data["target"][ix]
    net=checkpoint(model)
    weights=dict(np.load(run/"fit.npz"))
    np.testing.assert_array_equal(weights["alphabet"],data["alphabet"])
    block=net.model.layers[LAYER]
    native=sum(p.numel() for p in net.parameters())
    removed=sum(p.numel() for p in block.self_attn.parameters())
    rows={}
    def measure(name,**info):
        rows[name]=dict(**score(net,ids,y,batch),**info)
        print(name,rows[name],flush=True)

    measure("intact")
    block.self_attn=NullBranch()
    measure("zero")
    ring=SharedRing(data["alphabet"]).to(net.device)
    install(net,ring)
    assert native-sum(p.numel() for p in net.parameters())==removed
    def trial(s,r):
        name=f"scale{s}_rank{r}"
        m=candidate(**weights,scale=s,rank=r,device=net.device)
        file=run/"validation"/(name+".npz")
        m.save(file)
        replace_weights(ring,file)
        measure(name,scale=s,rank=r,bytes=file.stat().st_size)
        return name

    grid=[trial(s,D) for s in (0,2,4,8,12,16,24,32)]
    pick=select(rows,grid)
    ranks=[trial(rows[pick]["scale"],rank) for rank in (32,64,128,256,384)]
    winner=select(rows,grid+ranks)
    # A secondary size comparison can be at most one point below the best validation hit rate.
    eligible=[k for k in grid+ranks if rows[k]["hits"]>=max(rows["intact"]["hits"],
                    rows[winner]["hits"]-.01*len(ids))]
    compact=min(eligible,key=lambda k:rows[k]["bytes"]) if eligible else None
    names=dict(selected=winner,distilled=grid[0])
    if compact and compact!=winner:
        names["compact"]=compact
    for name,k in names.items():
        (out/(name+".npz")).write_bytes((run/"validation"/(k+".npz")).read_bytes())
    capture=json.loads((run/"capture.json").read_text())
    fit=json.loads((run/"fit.json").read_text())
    dump(out/"plan.json",dict(capture=capture,fit=fit,validation=rows,chosen=names,
         selection="Most validation hits, then highest mean log probability, then smaller file.",
         seed=6119,groups=1024,interior_seed=6128,interior_groups=256,
         bootstrap=5000,bootstrap_seed=6117))
    print("Selected",names,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path)
    p.add_argument("--run",type=Path,default=Path("runs/qwen3_06"))
    p.add_argument("--output",type=Path,default=Path("results/qwen3_06"))
    p.add_argument("--batch",type=int,default=32)
    a=p.parse_args()
    validate(a.run,a.output,a.batch,a.model)
