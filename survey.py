"""Cross-validated survey of compressed hidden states and matched controls."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import csv
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from geometry import analyze, fit_sites
from viewer import write_viewer

SPLITS = ("train","val","test")
RANKS = (8,9,12)
SOURCES = ("qwen","random_init","shuffle","gaussian")
# Exploratory practical thresholds fixed before the checkpoint survey, not p-values.
LIMITS = dict(min_gap=1.2, max_energy=.10, max_radius=.10, min_coverage=.10,
              max_within_over_between=1., min_r2=0., max_control_fraction=.75)


def dump(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def views(y, start, order=None):
    """16 readout probes at t, 8 at t+1 and 8 at t+4. No context wrap."""
    cur = y[:,start:]
    if order is not None:
        cur = np.take_along_axis(cur,order[:,:,None],axis=1)
    return np.concatenate([cur[:,:-4,:16],cur[:,1:-3,16:24],cur[:,4:,24:]],axis=2)


def flatten_by_split(values, selections):
    return [np.ascontiguousarray(values[sel].reshape(-1,values.shape[-1]),dtype=np.float64)
            for sel in selections]


def gaussian(xs,fs,rng):
    # Draw iid pairs from the training JOINT covariance, preserving linear
    # dependence in expectation. No test moments or eigenvectors are reused.
    joint=np.column_stack([xs[0],fs[0]])
    mu=joint.mean(axis=0)
    joint-=mu
    e,U=np.linalg.eigh(joint.T@joint/len(joint))
    root=U*np.sqrt(np.maximum(e,0.))
    xs_out,fs_out=[],[]
    for x in xs:
        g=rng.standard_normal((len(x),len(mu)))@root.T+mu
        xs_out.append(g[:,:x.shape[1]])
        fs_out.append(g[:,x.shape[1]:])
    return xs_out,fs_out


def passes(row, split, controls):
    if row["status"]!="ok":
        return False
    limits=LIMITS
    energy=row[split+"_null"]
    if any(v is None for v in controls):
        return False
    return (row["null_gap"]>=limits["min_gap"]
            and energy<=limits["max_energy"]
            and row[split+"_radius"]<=limits["max_radius"]
            and row["min_coverage"]>=limits["min_coverage"]
            and row["eig_spread"]<=limits["max_within_over_between"]*row["eig_gap"]
            and row[split+"_r2"]>limits["min_r2"]
            and energy <= limits["max_control_fraction"]*min(controls))


def survey(run, output, workers=4, max_layers=None):
    start_time=time.monotonic()
    run=Path(run)
    output=Path(output)
    output.mkdir(exist_ok=True,parents=True)
    meta=json.loads((run/"run.json").read_text())
    data=dict(np.load(run/"tokens.npz",allow_pickle=False))
    count,length=data["ids"].shape
    seq=np.arange(count)
    # Analyze every post-prefix position with a complete target window.
    start=int(data["prefix_len"])
    selections=[seq[data["split"]==s] for s in SPLITS]
    rng=np.random.default_rng(meta["seed"]+74)
    order=np.argsort(rng.uniform(size=(count,length-start)),axis=1)
    ys={s:np.load(run/f"{s}_targets.npy") for s in SOURCES[:2]}
    targets={s:flatten_by_split(views(y,start),selections) for s,y in ys.items()}
    targets["shuffle"]=flatten_by_split(views(ys["qwen"],start,order),selections)
    measurements={s:np.load(run/f"{s}.npy",mmap_mode="r") for s in SOURCES[:2]}
    n_layers=min(max_layers or meta["layers"],meta["layers"])
    meta.update(analysis_start=start, analysis_horizon=4,
                rows_by_split={s:len(y) for s,y in zip(SPLITS,targets["qwen"])},
                ranks=RANKS, controls=SOURCES[1:], criteria=LIMITS, surveyed_layers=n_layers)

    def evaluate(job):
        si,layer=job
        seed=meta["seed"]+si*1000+layer
        output_rows=[]
        xq=measurements["qwen"][si,layer,:,start:,:]
        for source in SOURCES:
            x=xq if source!="random_init" else measurements[source][si,layer,:,start:,:]
            if source=="shuffle":
                x=np.take_along_axis(x,order[:,:,None],axis=1)
            xs=flatten_by_split(x[:,:-4],selections)
            fs=targets["qwen" if source=="gaussian" else source]
            if source=="gaussian":
                xs,fs=gaussian(xs,fs,np.random.default_rng(seed+955))
            rows=analyze(*xs,*fs,ranks=RANKS,seed=seed)
            for row in rows:
                output_rows.append(dict(source=source,stream=meta["streams"][si],layer=layer,**row))
        lut={(r["source"],r["rank"],r["dim"]):r for r in output_rows}
        for row in output_rows:
            row["passes_val"]=False
            row["passes_test"]=False
            if row["source"]!="qwen":
                continue
            def check(split):
                # The time shuffle preserves static structure. It is not a
                # geometry null. Require gain over both trained-moment Gaussian
                # and randomly initialized network controls here.
                controls=[lut[s,row["rank"],row["dim"]][split+"_null"]
                          for s in ("gaussian","random_init")]
                return passes(row,split,controls)
            row["passes_val"]=check("val")
            row["passes_test"]=row["passes_val"] and check("test")
        return output_rows

    jobs=[(s,l) for s in range(len(meta["streams"])) for l in range(n_layers)]
    rows=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,batch in enumerate(pool.map(evaluate,jobs),1):
            rows.extend(batch)
            if i%10==0 or i==len(jobs):
                print(f"screened {i}/{len(jobs)} stream/layer pairs, {time.monotonic()-start_time:.1f}s",flush=True)
    with (output/"scores.csv").open("w",encoding="utf-8",newline="") as fp:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer=csv.DictWriter(fp,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    real=[r for r in rows if r["source"]=="qwen"]
    meta["n_candidates"]=len(real)
    meta["status_by_source"]={s:dict(Counter(r["status"] for r in rows if r["source"]==s)) for s in SOURCES}
    meta["validation_survivors"]=sum(r["passes_val"] for r in real)
    meta["test_survivors"]=sum(r["passes_test"] for r in real)
    meta["survey_seconds"]=time.monotonic()-start_time
    print(meta["status_by_source"],flush=True)
    print("Passing validation/test:",meta["validation_survivors"],meta["test_survivors"],flush=True)
    dump(output/"summary.json",meta)
    intervention = output/"heads"/"intervention.json"
    if intervention.exists():
        meta["ablation"]=json.loads(intervention.read_text(encoding="utf-8"))["test"]
    write_viewer(rows,meta,output/"index.html")

    # Run an interaction fit only for 3D geometry passing validation. Never
    # use a held-out score to choose the layer or rank.
    candidates=[r for r in real if r["passes_val"] and r["dim"]==3]
    dynamics={"status":"No validated 3D candidates", "results":[]}
    if candidates:
        from dynamics import compare_rollouts
        dynamics["status"]="Validation-screened 3D candidates"
        # Index a fixed token table. No dependence on validation/test vocabularies.
        token_features=np.random.default_rng(meta["seed"]+115).normal(size=(meta["base_vocab"],8))
        inputs=token_features[data["ids"][:,start:]]
        for row in candidates:
            si=meta["streams"].index(row["stream"])
            layer=row["layer"]
            x=measurements["qwen"][si,layer,:,start:,:]
            xt=flatten_by_split(x[:,:-4],selections[:1])[0]
            mapper=fit_sites(xt,targets["qwen"][0],row["rank"],3,meta["seed"]+si*1000+layer)
            spins=mapper(x)
            metrics=compare_rollouts(spins,inputs,data["split"])
            dynamics["results"].append({"stream":row["stream"],"layer":layer,"rank":row["rank"],"metrics":metrics})
    dump(output/"dynamics.json",dynamics)
    return rows,meta


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--max-layers",type=int)
    args=p.parse_args()
    survey(args.run,args.output,args.workers,args.max_layers)
