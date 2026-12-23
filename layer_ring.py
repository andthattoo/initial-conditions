"""Streaming, token-driven replacement for one complete Qwen attention branch."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn.functional import one_hot
from phase_rules import PhaseRule

N=192
W=32
D=1024
LAYER=16
# Token lags, global and local oscillator observations, position, match, successor.
POS=12
PREFIX=4*N+6*W+POS
FEATURES=PREFIX+1+N


@dataclass
class RingState:
    field: torch.Tensor
    first: torch.Tensor
    prev: torch.Tensor
    older: torch.Tensor
    count: int
    last_bound: torch.Tensor | None = None


class SharedRing(nn.Module):
    """One coupled oscillator field per sequence. No hidden-state or attention inputs."""
    def __init__(self,alphabet,law=(2*np.pi/160,.0015,.999),threshold=.50,policy="pair"):
        super().__init__()
        a=torch.as_tensor(alphabet,dtype=torch.long)
        if a.shape!=(N,) or not bool((a[1:]>a[:-1]).all()):
            raise ValueError("Expected 192 sorted token IDs")
        self.register_buffer("alphabet",a)
        self.omega,self.coupling,self.decay=map(float,law)
        self.threshold=float(threshold)
        if policy not in ("pair","onset"):
            raise ValueError("Unknown match policy")
        self.policy=policy
        v,c=PhaseRule("poly31").banks(W)
        self.register_buffer("values",torch.from_numpy(v[:]),persistent=False)
        self.register_buffer("cues",torch.from_numpy(c[:]),persistent=False)
        self.register_buffer("pole",torch.tensor(self.decay*np.exp(1j*self.omega),dtype=torch.complex64),persistent=False)
        self.register_buffer("left",None)
        self.register_buffer("right",None)
        self.mode="ring"
        self.pending=None
        self.calls=0
        self.tokens=0
        self.last=None
        self.layer_idx=LAYER
        self.sliding_window=None

    def readout(self,left,right=None):
        device=self.alphabet.device
        l=torch.as_tensor(left,device=device).detach().half().contiguous()
        r=None if right is None else torch.as_tensor(right,device=device).detach().half().contiguous()
        if l.ndim!=2 or l.shape[0]!=FEATURES or (r is None and l.shape[1]!=D) or (
                 r is not None and r.shape!=(l.shape[1],D)):
            raise ValueError("Bad readout dimensions")
        if not torch.isfinite(l).all() or (r is not None and not torch.isfinite(r).all()):
            raise ValueError("Nonfinite readout")
        self.left,self.right=l,r
        return self

    def save(self,path):
        def array(x):
            return x.detach().cpu().numpy()
        np.savez(path,version=2 if self.policy=="onset" else 1,layer=LAYER,alphabet=array(self.alphabet),
                 law=[self.omega,self.coupling,self.decay],threshold=self.threshold,
                 left=array(self.left),right=array(self.right) if self.right is not None else np.empty(0,"f2"))

    @classmethod
    def load(cls,path,device="cpu"):
        with np.load(path,allow_pickle=False) as z:
            if z["version"] not in (1,2) or z["layer"]!=LAYER:
                raise ValueError("Unknown layer file")
            ring=cls(z["alphabet"],z["law"],float(z["threshold"]),
                     "onset" if z["version"]==2 else "pair")
            right=z["right"]
            return ring.readout(z["left"],right if right.size else None).to(device)

    def scan(self,ids,state=None):
        """Write and read each prefix before the next symbol enters the field."""
        if ids.ndim!=2 or ids.shape[0]==0 or ids.shape[1]==0:
            raise ValueError("Expected nonempty [batch,time] IDs")
        x=torch.searchsorted(self.alphabet,ids.contiguous())
        if not torch.equal(self.alphabet[x.clamp_max(N-1)],ids):
            raise ValueError("Token outside the 192-word experimental alphabet")
        b,t=x.shape
        rows=torch.arange(b,device=x.device)
        if state is None:
            field=self.values.new_zeros(b,N,2,W)
            sentinel=x.new_full((b,),N)
            state=RingState(field,x[:,0].clone(),sentinel,sentinel,0)
        if len(state.first)!=b or state.count+t>128:
            raise ValueError("Expected the same batch and at most 128 tokens per stream")
        history=torch.cat((state.older[:,None],state.prev[:,None],x),dim=1)
        z=state.field
        observations=[]
        k=self.coupling
        for j in range(t):
            if state.count+j>=2:
                z=self.pole*((1-2*k)*z+k*(z.roll(1,1)+z.roll(-1,1)))
                v=self.values[x[:,j]]
                impulse=torch.stack((v,v*self.cues[history[:,j]]),dim=1)
                z[rows,history[:,j+1]]+=impulse
            local=z[rows,x[:,j]]
            observations.append(torch.cat((z[:,:,0].sum(1),local[:,0],
                                    local[:,1]*self.cues[history[:,j+1].clamp_max(N-1)].conj()),dim=1))
        obs=torch.stack(observations,dim=1)
        time=torch.arange(state.count,state.count+t,device=x.device,dtype=torch.float32)
        obs[:,:,:W]/=torch.sqrt(time.clamp_min(1))[None,:,None]
        # Correlate with the fixed symbol alphabet, never with later positions.
        scores=(obs[:,:,2*W:]@self.values.conj().T).abs()/W
        confidence,word=scores.max(-1)
        bound=confidence>self.threshold
        match=bound
        if self.policy=="onset":
            # At the start of a repeated span the first token can already
            # predict the second. Stop extending after a two-token match.
            raw=(obs[:,:,W:2*W]@self.values.conj().T).abs()/W
            strength,alternative=raw.max(-1)
            word=torch.where(bound,word,alternative)
            confidence=torch.where(bound,confidence,strength)
            prev=state.last_bound
            if prev is None:
                prev=torch.zeros_like(bound[:,0])
            inhibit=torch.cat((prev[:,None],bound[:,:-1]),dim=1)
            match=(confidence>self.threshold)&~inhibit
        new=RingState(z,state.first,x[:,-1].clone(),history[:,-2].clone(),state.count+t,
                      bound[:,-1].clone())
        indices=torch.stack((x,history[:,1:-1],history[:,:-2],state.first[:,None].expand_as(x)),dim=-1)
        f=one_hot(indices,N+1)[...,:N].flatten(2).float()
        u=time/128
        pos=torch.stack((torch.ones_like(u),u,u**2,torch.log1p(time)/5,
                         (time==0).float(),(time==1).float(),(time==2).float(),
                         torch.exp(-time/4),torch.exp(-time/16),torch.exp(-time/64),
                         (time/8).cos(),(time/8).sin()),dim=-1)
        common=torch.cat((f,torch.view_as_real(obs).flatten(2),pos.expand(b,t,-1)),dim=2)
        binding=torch.cat((match[...,None].float(),one_hot(word,N).float()*match[...,None]),dim=2)
        return torch.cat((common,binding),dim=2),new,(word,confidence,match)

    def project(self,f):
        if self.left is None:
            raise ValueError("Missing fitted layer")
        # Evaluation on a CPU-only installation also works.
        dtype=torch.float16 if f.is_cuda else torch.float32
        y=f.to(dtype)@self.left.to(dtype)
        if self.right is not None:
            y=y@self.right.to(dtype)
        return y.float()

    def run(self,ids,state=None):
        f,state,read=self.scan(ids,state)
        if self.mode=="no_binding":
            f[:,:,PREFIX:]=0
        elif self.mode=="no_ring":
            f[:,:,4*N:4*N+6*W]=0
            f[:,:,PREFIX:]=0
        elif self.mode!="ring":
            raise ValueError("Unknown readout condition")
        return self.project(f),state,read

    def forward(self,hidden_states,past_key_values=None,attention_mask=None,**kwargs):
        ids,self.pending=self.pending,None
        if ids is None or ids.shape!=hidden_states.shape[:2]:
            raise RuntimeError("Run through the installed model with token IDs")
        state=getattr(past_key_values,"_lattice16",None)
        y,state,self.last=self.run(ids,state)
        if past_key_values is not None:
            past_key_values._lattice16=state
        self.calls+=1
        self.tokens+=ids.numel()
        return y.to(hidden_states.dtype),None


def install(net,ring):
    """Drop layer 16 Q/K/V, Q/K norms, softmax and O projection. Route raw IDs."""
    backbone=net.model
    block=backbone.layers[LAYER]
    if getattr(backbone,"_ring_input",None) is not None:
        raise RuntimeError("Layer replacement already installed")
    def supply(module,args,kwargs):
        ids=kwargs.get("input_ids")
        if ids is None and args:
            ids=args[0]
        if ids is None or kwargs.get("inputs_embeds") is not None:
            raise ValueError("Expected token IDs")
        mask=kwargs.get("attention_mask")
        if mask is not None and (not torch.is_tensor(mask) or mask.ndim!=2 or not torch.all(mask==1)):
            raise ValueError("Only unpadded left-to-right streams are supported")
        ring.pending=ids
    block.self_attn=ring
    backbone._ring_input=backbone.register_forward_pre_hook(supply,with_kwargs=True)
    return net
