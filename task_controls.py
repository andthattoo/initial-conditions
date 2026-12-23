"""Matched controls for the half-width, two-bit copy objective."""
import argparse
from dataclasses import replace
from pathlib import Path
import json

from experiment_values import measure, dump
from phase_memory import Memory
from value_laws import basis
from task_values import generate
import numpy as np


def main(args):
    from check_env import model, snapshot
    from trace_heads import NAMES
    task=args.output/"task"
    out=args.output/"controls"
    run=args.runs/"qwen3_05"
    path=snapshot(args.model)
    plan=json.loads((task/"plan.json").read_text())
    if path.name!=plan["revision"] or NAMES!=plan["heads"]:
        raise ValueError("Mismatched teacher")
    out.mkdir(parents=True,exist_ok=True)
    src=args.output.parent/"qwen3_04/poly31.npz"
    base=Memory.load(src)
    t=base.table[:].astype(float)
    phi=basis(np.arange(len(t)),"spread",48)
    signal=(phi.T@t.reshape(len(t),-1)).reshape(96,4,128)
    spec=dict(pairs=48,amplitude=1.5,bits=2)
    plain=generate(t,phi,(signal,np.zeros_like(signal)),0.,1.5,2)
    replace(base,table=plain).save(out/"norm2_48.npz")
    names={"norm2_48":0.0,"lift2_48":0.5,"grad2_48":1.0}
    for name in ("lift2_48","grad2_48"):
        if plan["specs"][name]!=dict(spec,mix=names[name]):
            raise ValueError("Incompatible matched control")
        fn=name+".npz"
        (out/fn).write_bytes((run/"task"/"validation"/fn).read_bytes())
        assert Memory.load(out/fn).table.nbytes==plain.nbytes
    dump(out/"plan.json",dict(**spec,mix=names,seed=plan["seed"],groups=plan["groups"],
         description="Half of the real Fourier coordinates at two bits per coefficient"))
    d=dict(np.load(args.runs/"qwen3_02/examples.npz"))
    fresh=dict(np.load(run/"task/fresh.npz"))
    net=model(path)
    for tag,data,ix in (("test",d,np.flatnonzero(d["split"]=="test")),
                        ("fresh",fresh,np.arange(len(fresh["ids"])))):
        measure(net,data,ix,base,src,list(names),run/"controls",out,tag,args.workers)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--output",type=Path,default=Path("results/qwen3_05"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--model",type=Path)
    main(p.parse_args())
