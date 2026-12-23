"""Distill one 1,024-wide residual stream into a shared token oscillator readout."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn.functional import normalize

from collect_layer import inputs, REVISION
from layer_ring import D, N, FEATURES, PREFIX, SharedRing


@torch.no_grad()
def fit(run,batch=64,device="cuda"):
    data=inputs()
    t=dict(np.load(run/"train.npz",allow_pickle=False))
    train=np.flatnonzero(data["split"]=="train")
    y=np.load(run/"train_branch.npy",mmap_mode="r")
    plan=json.loads((run/"capture.json").read_text())
    assert plan["revision"]==REVISION and plan["layer"]==16
    np.testing.assert_array_equal(train,t["ix"])
    for k in ("ids","target"):
        np.testing.assert_array_equal(t[k],data[k][train])
    ring=SharedRing(data["alphabet"]).to(device)
    gram=torch.zeros(FEATURES,FEATURES,dtype=torch.float64,device=device)
    cross=torch.zeros(FEATURES,D,dtype=torch.float64,device=device)
    stats=[]
    last=[]
    for i in range(0,len(train),batch):
        sl=slice(i,i+batch)
        ids=torch.as_tensor(t["ids"][sl],device=device)
        f,_,(word,conf,match)=ring.scan(ids)
        stats.append(((ring.alphabet[word[:,-1]]==torch.as_tensor(t["target"][sl],device=device)) &
                      match[:,-1]).sum().item())
        last.append(conf.cpu().numpy())
        dest=torch.as_tensor(np.array(y[sl]),device=device,dtype=torch.float32)
        f=f.flatten(0,1)
        gram+=(f.T@f).double()
        cross+=(f.T@dest.flatten(0,1)).double()
    confidence=np.concatenate(last)
    # Regularize each feature in proportion to its training energy.
    gram.diagonal().add_(.002*gram.diagonal()+.75)
    base=torch.linalg.solve(gram,cross).float()
    # Each row of the direction array belongs to a retrieved symbol. Average
    # gradients over training contexts before using it as a residual correction.
    g=torch.as_tensor(t["gradient"],device=device)
    labels=torch.searchsorted(ring.alphabet,torch.as_tensor(t["target"],device=device))
    ascent=torch.zeros(N,D,device=device)
    ascent.index_add_(0,labels,normalize(g,dim=1))
    direction=normalize(ascent,dim=1)
    print("Match hits",sum(stats),"ordinary triggers",int((confidence[:,:-1]>.5).sum()),
          "copy coefficient median norm",base[-N:].norm(dim=1).median().item(),flush=True)
    metadata=dict(train=len(train),positions=int(t["ids"].size),regression_features=FEATURES,
                  match_hits=sum(stats),other_triggers=int((confidence[:,:-1]>.5).sum()),
                  symbols_with_label=int(labels.unique().numel()),
                  threshold=ring.threshold,training_ridge=[.002,.75],layer=16,revision=REVISION)
    np.savez(run/"fit.npz",base=base.cpu().numpy(),direction=direction.cpu().numpy(),
             gram=gram.cpu().numpy(),alphabet=data["alphabet"])
    (run/"fit.json").write_text(json.dumps(metadata,indent=2)+"\n")
    return metadata


def candidate(alphabet,base,direction,gram,scale,rank,device="cuda"):
    # Rank truncation in the metric of the training features, including ridge.
    weight=torch.as_tensor(base,device=device).clone()
    weight[-N:]+=float(scale)*torch.as_tensor(direction,device=device)
    ring=SharedRing(alphabet)
    if rank==D:
        return ring.readout(weight.cpu())
    if not 1<=rank<D:
        raise ValueError("Invalid rank")
    w=weight.double()
    cov=w.T@torch.as_tensor(gram,device=device)@w
    _,eig=torch.linalg.eigh(cov)
    modes=eig[:,-rank:]
    return ring.readout((w@modes).cpu(),modes.T.cpu())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path("runs/qwen3_06"))
    p.add_argument("--batch",type=int,default=64)
    args=p.parse_args()
    print(fit(args.run,args.batch))
