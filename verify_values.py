"""Streaming verification, bit-exact reference and a scale correction follow-up."""
import argparse
from pathlib import Path
import json
import time

from compress_values import compare, dump, label
from packed_values import exact_pack, load_packed, pack, rescale, save_packed
from phase_memory import Memory, apply_readout, decode, stream, tokenize
import numpy as np


def screen(net, baseline, d, ix, files, run, batch, tag, outputs):
    from trace_heads import forward
    x = tokenize(d["ids"][ix],baseline.alphabet)
    # Once per split, perform the exact deployed step-by-step updates used
    # by Experiment 02. Every candidate has identical codes and dynamics.
    state = np.concatenate([stream(x[j:j+batch],baseline.code,baseline.law)
                            for j in range(0,len(ix),batch)])
    read = decode(x, state, baseline.code, baseline.law)
    answers = baseline.alphabet[read["first"]]
    groups=len(ix)//4
    draws = np.random.default_rng(2029).integers(groups,size=(5000,groups))
    save_dir=run/"streaming"/tag
    save_dir.mkdir(parents=True,exist_ok=True)
    stats={}
    print(tag,"streaming recall",int((answers==d["target"][ix]).sum()),"/",len(ix),flush=True)
    for name,file in files.items():
        m = baseline if name=="fp32" else load_packed(file)
        for k in ("alphabet","code","gains","bias"):
            np.testing.assert_array_equal(getattr(m,k),getattr(baseline,k))
        assert m.law==baseline.law
        w=apply_readout(x,read,m.table,m.gains,m.bias)
        if name=="lossless":
            # Byte identity proves identical model inputs even around BF16 rounding ties.
            assert w.tobytes()==reference.tobytes()
            result=ref
        else:
            result=forward(net,d,ix,batch,patch=w)
        if name=="fp32":
            ref=result
            reference=w
        np.savez(save_dir/(name+".npz"),**result)
        s=compare(ref,result,d,ix,draws)
        s.update(artifact_bytes=file.stat().st_size,table_bytes=m.table.nbytes,
                 relative_write_error=(np.linalg.norm(w-reference,axis=(0,2))/
                                       np.linalg.norm(reference,axis=(0,2))).tolist())
        stats[name]=s
        print(tag,name,s["table_bytes"],s["hits"],"delta",s["gained"]-s["lost"],
              "changed",s["changed"],"logp",round(s["delta_logp"],5),flush=True)
    report=dict(n=len(ix),groups=groups,standalone=int((answers==d["target"][ix]).sum()),rows=stats)
    dump(outputs/("stream_"+tag+".json"),report)
    return stats


def projection_curve(args, net, baseline, d, new, batch):
    """Secondary sweep on the same splits to measure the effect of rescaling.

    Compare to the original convolution sweep, using its paired predictions.
    No candidate in this analysis changes the earlier streaming selections.
    """
    from trace_heads import forward
    from phase_memory import terminal
    results={}
    projections={}
    for q in (2,3,4,5):
        table=rescale(baseline.table,pack(baseline.table,(q,)*4),"projection")
        filename=args.run/"scale"/f"projection_q{q}.npz"
        save_packed(baseline,table,filename)
        if q == 3:
            (args.output/"projection_q3.npz").write_bytes(filename.read_bytes())
        projections[f"projection_q{q}"]=load_packed(filename),filename
    for tag,data,ix in (("validation",d,np.flatnonzero(d["split"]=="val")),
                        ("test",d,np.flatnonzero(d["split"]=="test")),
                        ("fresh",new,np.arange(len(new["ids"])))):
        x=tokenize(data["ids"][ix],baseline.alphabet)
        read=decode(x,terminal(x,baseline.code,baseline.law),baseline.code,baseline.law)
        ref=dict(np.load(args.run/tag/"fp32.npz"))
        groups=len(ix)//4
        draws=np.random.default_rng(2029).integers(groups,size=(5000,groups))
        results[tag]={}
        for key,(m,filename) in projections.items():
            y=apply_readout(x,read,m.table,m.gains,m.bias)
            pred=forward(net,data,ix,batch,patch=y)
            np.savez(args.run/tag/(key+".npz"),**pred)
            row=compare(ref,pred,data,ix,draws)
            row.update(artifact_bytes=filename.stat().st_size,table_bytes=m.table.nbytes)
            results[tag][key]=row
            print(tag,key,row["hits"],row["changed"],round(row["delta_logp"],5),flush=True)
    dump(args.output/"projection.json",results)


def run(args):
    from check_env import model, snapshot
    from trace_heads import NAMES
    t=time.monotonic()
    out,work=args.output,args.run
    plan=json.loads((out/"plan.json").read_text())
    path=snapshot(args.model)
    if path.name!=plan["checkpoint"] or NAMES!=plan["heads"]:
        raise ValueError("Unexpected checkpoint or heads")
    base_file=args.source/"memory.npz"
    baseline=Memory.load(base_file)
    d=dict(np.load(args.examples))
    new=dict(np.load(work/"fresh.npz"))
    np.testing.assert_array_equal(new["alphabet"],baseline.alphabet)
    batch=plan["batch"]
    net=model(path)
    if args.projection_curve:
        return projection_curve(args,net,baseline,d,new,batch)
    exact=exact_pack(baseline.table)
    save_packed(baseline,exact,out/"lossless.npz")
    assert baseline.table.tobytes()==load_packed(out/"lossless.npz").table[:].tobytes()
    fixed={"fp32":base_file,"lossless":out/"lossless.npz"}
    compact=plan["selected"]["compact"]
    if compact!="fp32":
        fixed[compact]=out/(compact+".npz")
    candidates={}
    cache={}
    (work/"scale").mkdir(exist_ok=True)
    # No extra codebook or gain parameters. Also try the sensitivity ordering
    # identified in the first validation pass for a 3.5 bit allocation.
    ranks = json.loads((out/"validation.json").read_text())["rows"]
    mixed=min((r["bits"] for k,r in ranks.items()
               if k.startswith("mix_") and sum(r["bits"])==14), default=None)
    grid=[(q,)*4 for q in (2,3,4,5)]
    if mixed:
        grid.append(tuple(mixed))
    for bits in grid:
        raw = pack(baseline.table,bits,cache)
        for mode in ("norm","projection"):
            name=mode+"_"+label(bits)
            file=work/"scale"/(name+".npz")
            save_packed(baseline,rescale(baseline.table,raw,mode),file)
            candidates[name]=file
    va=screen(net,baseline,d,np.flatnonzero(d["split"]=="val"),
              {**fixed,**candidates},work,batch,"validation",out)
    # In each family, require no validation accuracy decrease, mean loss
    # increase <= 0.01 nat and at least 96.5% top-token agreement. Nominate
    # the smallest eligible table. Failed families are left out.
    chosen=[]
    for mode in ("norm","projection"):
        valid=[k for k in candidates if k.startswith(mode+"_") and va[k]["delta"]>=0
               and va[k]["delta_logp"]>=-.01 and va[k]["changed"]<=.035*va[k]["n"]]
        if valid:
            best=min(valid,key=lambda k:va[k]["table_bytes"])
            chosen.append(best)
            fixed[best]=out/(best+".npz")
            fixed[best].write_bytes(candidates[best].read_bytes())
    print("Selected from validation",chosen,flush=True)
    dump(out/"scale_plan.json",dict(selected=chosen,formats=list(fixed)))
    screen(net,baseline,d,np.flatnonzero(d["split"]=="test"),fixed,work,batch,"test",out)
    screen(net,baseline,new,np.arange(len(new["ids"])),fixed,work,batch,"fresh",out)
    print("Elapsed seconds",round(time.monotonic()-t,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("results/qwen3_02"))
    p.add_argument("--examples",type=Path,default=Path("runs/qwen3_02/examples.npz"))
    p.add_argument("--run",type=Path,default=Path("runs/qwen3_03"))
    p.add_argument("--output",type=Path,default=Path("results/qwen3_03"))
    p.add_argument("--model",type=Path)
    p.add_argument("--projection-curve",action="store_true")
    run(p.parse_args())
