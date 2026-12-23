"""Local end-to-end GPU prefill comparison, including the lattice input path."""
from pathlib import Path
import time
import numpy as np
import torch

from collect_layer import checkpoint
from layer_ring import SharedRing,install
from validate_layer import dump


@torch.inference_mode()
def measure(net,x):
    timings=[]
    for i in range(13):
        torch.cuda.synchronize()
        then=time.perf_counter()
        out=net(x,use_cache=False,logits_to_keep=1)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-then
        if i>=3:
            timings.append(elapsed*1000)
        del out
    return dict(median_ms=float(np.median(timings)),samples_ms=timings)


def main():
    out=Path("results/qwen3_06")
    net=checkpoint()
    d=dict(np.load("runs/qwen3_06/onset/fresh.npz"))
    x=torch.as_tensor(d["ids"][:32],device=net.device)
    report=dict(device=torch.cuda.get_device_name(),batch=len(x),tokens=x.shape[1],
                warmup=3,measured=10,cache=False,logits_to_keep=1)
    report["intact"]=measure(net,x)
    ring=SharedRing.load(out/"onset.npz",net.device)
    install(net,ring)
    report["onset"]=measure(net,x)
    dump(out/"latency.json",report)
    for k in ("intact","onset"):
        print(k,report[k]["median_ms"])


if __name__=="__main__":
    main()
