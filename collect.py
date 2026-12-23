"""Experiment 01. Generate continuations, then replay identical tokens through both models."""
import argparse
import gc
import json
import os
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
import torch
import transformers

from check_env import Vocabulary, model, snapshot
from stimuli import make_data

STREAMS = ("residual","norm","head","mlp","key","value")
MODEL_NAME = "Qwen/Qwen3-0.6B"


def dump(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def batches(indices, size):
    for i in range(0,len(indices),size):
        yield indices[i:i+size]


@torch.inference_mode()
def generate(net, data, vocab, device, batch, seed, top_k, temperature):
    ids = data["ids"]
    start = int(data["prefix_len"])
    groups = list(batches(np.flatnonzero(data["generate"]),batch))
    # Keep generator state independent of checkpoint initialization.
    generator = torch.Generator(device=device).manual_seed(seed)
    begin = time.monotonic()
    for b, group in enumerate(groups,1):
        block = torch.as_tensor(ids[group], device=device)
        inp = block[:,:start]
        cache = None
        for t in range(start,ids.shape[1]):
            out = net(inp, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            # Fixed-length base-vocabulary sampling. No chat or control tokens.
            logits, tokens = out.logits[:, -1, :vocab].topk(top_k, dim=-1)
            probs = torch.softmax(logits.float() / temperature, -1)
            # Sample by an exponential race, avoiding per-token host synchronization.
            noise = torch.empty_like(probs).exponential_(generator=generator)
            pick = (probs / noise).argmax(-1, keepdim=True)
            inp = tokens.gather(1,pick)
            block[:,t:t+1] = inp
        ids[group] = block.cpu().numpy()
        del out,cache
        print(f"generation batch {b}/{len(groups)}, {time.monotonic()-begin:.1f}s", flush=True)
    if ids.min() < 0 or ids.max() >= net.config.vocab_size:
        raise ValueError("Invalid tokens after generation")


def projection(width, k, seed, net):
    rng = np.random.default_rng(seed)
    return torch.as_tensor(rng.normal(size=(width,k)) / np.sqrt(width),
                           dtype=net.dtype, device=net.device)


def insert_hooks(net, features, seed, store):
    """Cache fixed sketches. Project each position independently before transfer."""
    hooks, matrices = [], {}
    for li, layer in enumerate(net.model.layers):
        def capture(channel, source="out", li=li):
            def func(module, args, output):
                x = args[0] if source=="in" else output
                width = x.shape[-1]
                if width not in matrices:
                    matrices[width] = projection(width,features,seed+width,net)
                store["buf"][channel,li].copy_(x @ matrices[width])
            return func
        for channel, (member,source) in enumerate((
                (layer.input_layernorm,"in"),(layer.input_layernorm,"out"),
                (layer.self_attn.o_proj,"in"),(layer.mlp,"out"),
                (layer.self_attn.k_proj,"out"),(layer.self_attn.v_proj,"out"))):
            hooks.append(member.register_forward_hook(capture(channel, source)))
    return hooks


def stats(data,pred,ranks):
    valid=data["target"]>=0
    def score(mask):
        correct=pred[mask]==data["target"][mask]
        return dict(n=int(mask.sum()), accuracy=float(correct.mean()),
                    top10=float((ranks[mask]<=10).mean()),mrr=float(np.mean(1/ranks[mask])))
    report={"overall":score(valid)}
    for attr in ("split","cue_len","gap"):
        if attr in data:
            for v in np.unique(data[attr][valid]):
                report[f"{attr}={v}"]=score(valid & (data[attr]==v))
    return report


@torch.inference_mode()
def replay(net, data, outdir, source, batch, features, seed):
    ids=data["ids"]
    count,length=ids.shape
    nl=len(net.model.layers)
    begin=time.monotonic()
    measurements=np.lib.format.open_memmap(outdir/f"{source}.npy", mode="w+",
              shape=(len(STREAMS),nl,count,length,features),dtype=np.float16)
    readouts=np.empty((count,length,32),dtype=np.float32)
    projection_y=projection(net.config.hidden_size,32,seed+2121,net)
    predictions=np.empty(count,dtype=np.int64)
    ranks=np.empty(count,dtype=np.int64)
    buf={}
    hooks=insert_hooks(net,features,seed,buf)
    try:
        for i in range(0,count,batch):
            sl=slice(i,min(i+batch,count))
            tokens=torch.as_tensor(ids[sl],device=net.device)
            target=torch.as_tensor(data["target"][sl].astype(np.int64),device=net.device).clamp_min(0)
            buf["buf"]=torch.full((len(STREAMS),nl,len(tokens),length,features),
                                   torch.nan,device=net.device,dtype=torch.float16)
            y=net.model(tokens, use_cache=False).last_hidden_state
            logits=net.lm_head(y[:,-1]).float()
            gt=logits.gather(1,target[:,None])
            predictions[sl]=logits.argmax(-1).cpu().numpy()
            ranks[sl]=((logits>gt).sum(-1)+1).cpu().numpy()
            readouts[sl]=(y@projection_y).float().cpu().numpy()
            if not torch.isfinite(buf["buf"]).all().item():
                raise FloatingPointError(f"Unfilled or nonfinite hook on batch {i}")
            measurements[:,:,sl]=buf.pop("buf").cpu().numpy()
            if i%(batch*4)==0 or sl.stop==count:
                print(f"{source} replay {sl.stop}/{count}, {time.monotonic()-begin:.1f}s",flush=True)
    finally:
        for h in hooks:
            h.remove()
    measurements.flush()
    del measurements
    if not np.isfinite(readouts).all():
        raise FloatingPointError("Nonfinite target")
    np.save(outdir/f"{source}_targets.npy",readouts)
    np.savez(outdir/f"{source}_induction.npz",prediction=predictions,rank=ranks)
    return stats(data,predictions,ranks)


def collect(args):
    t0=time.monotonic()
    path=snapshot(args.model)
    outdir=args.run
    outdir.mkdir(parents=True,exist_ok=True)
    if (outdir/"run.json").exists():
        raise FileExistsError("Completed run exists. Use a fresh --run path.")
    tokenizer=Vocabulary(path)
    torch.manual_seed(args.seed)
    net=model(path,device=args.device)
    print(f"{net.config.model_type}, {net.dtype}, {net.device}, {len(net.model.layers)} layers",flush=True)
    meta=dict(model=MODEL_NAME, revision=path.name, seed=args.seed, batch=args.batch,
              torch=str(torch.__version__),transformers=transformers.__version__,numpy=np.__version__,
              device=torch.cuda.get_device_name() if args.device=="cuda" else "CPU",
              layers=len(net.model.layers), dtype=str(net.dtype), streams=list(STREAMS),features=args.features,
              temperature=args.temperature, top_k=args.top_k, base_vocab=tokenizer.size)
    data=make_data(tokenizer,n=args.n,length=args.length,seed=args.seed)
    data["ids"]=np.array(data["ids"],dtype=np.int64)
    generate(net,data,tokenizer.size,args.device,args.batch,args.seed,args.top_k,args.temperature)
    np.savez(outdir/"tokens.npz",**data)
    meta["tokens"]=int(data["ids"].size)
    meta["generated"]=int(data["generate"].sum()*(args.length-int(data["prefix_len"])))
    meta["sequence_length"]=args.length
    meta["sequences"]=len(data["ids"])
    meta["counts"]={k:int(np.sum(data["family"]==k)) for k in np.unique(data["family"])}
    meta["induction"]={}
    for source in ("qwen","random_init"):
        if source=="random_init":
            torch.manual_seed(args.seed+1)
            net=model(path,random_init=True,device=args.device)
        meta["induction"][source]=replay(net,data,outdir,source,args.batch,args.features,args.seed)
        print(source,meta["induction"][source]["overall"],flush=True)
        del net
        gc.collect()
        if args.device=="cuda":
            torch.cuda.empty_cache()
    meta["induction_accuracy"]=meta["induction"]["qwen"]["overall"]["accuracy"]
    meta["seconds"]=time.monotonic()-t0
    if args.device=="cuda":
        meta["peak_gpu_mib"]=round(torch.cuda.max_memory_allocated()/2**20,2)
    dump(outdir/"run.json",meta)
    print("Capture complete",meta["tokens"],"positions",round(meta["seconds"],1),"s",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--n",type=int,default=160,help="Sequences per family")
    p.add_argument("--length",type=int,default=128)
    p.add_argument("--seed",type=int,default=1234)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--features",type=int,default=48)
    p.add_argument("--device",default="cuda",choices=["cuda","cpu"])
    p.add_argument("--top-k",type=int,default=50)
    p.add_argument("--temperature",type=float,default=.85)
    collect(p.parse_args())
