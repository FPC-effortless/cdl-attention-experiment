"""Bounded geometric cross-layer bus for PR159 NativeLM('HH').
Geometry is routing metadata, never a native memory write or delete predicate.
"""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

@dataclass
class BusState:
    payload: torch.Tensor  # B,L,G,C: source-separated slots on shared logical channels
    lo: torch.Tensor       # B,G,K
    hi: torch.Tensor
    seen: torch.Tensor     # B,G bool
    pending: torch.Tensor  # B,L,C; incomplete block accumulator
    phase: int = 0
    epoch: int = 0

class GeoBus(nn.Module):
    def __init__(self, d=128, layers=2, groups=4, width=16, axes=8, block=32,
                 reset=64, mode='geo', strength=0.5):
        super().__init__()
        assert mode in ('local','cross','geo','centroid')
        assert min(d,layers,groups,width,axes,block,reset)>0
        self.d,self.L,self.G,self.C,self.K,self.block,self.reset=d,layers,groups,width,axes,block,reset
        self.mode,self.strength=mode,strength
        self.publish=nn.ModuleList(nn.Linear(d,width) for _ in range(layers))
        self.route=nn.ModuleList(nn.Linear(width,groups) for _ in range(layers))
        self.admit=nn.ModuleList(nn.Linear(width,1) for _ in range(layers))
        self.query=nn.ModuleList(nn.Linear(d,groups) for _ in range(layers))
        self.readout=nn.ModuleList(nn.Linear(width,d,bias=False) for _ in range(layers))
        gen=torch.Generator().manual_seed(2301)
        self.register_buffer('directions',F.normalize(torch.randn(axes,width,generator=gen),dim=-1))
    def initial(self,x):
        b=x.shape[0]; z=lambda *s: x.new_zeros(b,*s)
        return BusState(z(self.L,self.G,self.C),z(self.G,self.K),z(self.G,self.K),torch.zeros(b,self.G,device=x.device,dtype=torch.bool),z(self.L,self.C))
    def read(self,i,h,s):
        v=s.payload[:,i] if self.mode=='local' else s.payload.mean(1)
        gate=self.query[i](h).sigmoid()/self.G
        return self.readout[i](gate@v)
    def collect(self,i,h):
        return self.publish[i](h).tanh().sum(1)
    def advance(self,s,parts,n):
        assert 0<n<=self.block-s.phase
        p=s.pending+torch.stack(parts,1)
        if s.phase+n<self.block:
            return BusState(s.payload,s.lo,s.hi,s.seen,p,s.phase+n,s.epoch)
        x=p/self.block
        logits=torch.stack([f(x[:,i]) for i,f in enumerate(self.route)],1)
        z=x@self.directions.T
        lo,hi,seen=s.lo,s.hi,s.seen
        if s.epoch==0:  # periodic envelope reset; payload remains intact
            lo,hi,seen=torch.zeros_like(lo),torch.zeros_like(hi),torch.zeros_like(seen)
        if self.mode=='geo':
            cost=((z[:,:,None,:]-hi[:,None]).relu()+(lo[:,None]-z[:,:,None,:]).relu()).mean(-1)
            logits=logits-self.strength*torch.where(seen[:,None],cost,0.).tanh()
        elif self.mode=='centroid':
            # Matched geometry control: distance to current channel payload centroid.
            c=s.payload.mean(1)
            cost=(x[:,:,None]-c[:,None]).square().mean(-1)
            logits=logits-self.strength*cost.tanh()
        w=logits.softmax(-1)
        a=torch.stack([f(x[:,i]).sigmoid() for i,f in enumerate(self.admit)],1)
        # Every source owns its slot; no cross-source destructive collision.
        g=(w*a).unsqueeze(-1)
        payload=s.payload+g*(x[:,:,None]-s.payload)
        # Envelope tracks hard assignments; training payload routing stays soft.
        # Detached metadata prevents long autograd chains through extrema.
        with torch.no_grad():
            choice=w.argmax(-1)
            mask=F.one_hot(choice,self.G).bool() # B,L,G
            zz=z[:,:,None,:].expand(-1,-1,self.G,-1)
            mn=zz.masked_fill(~mask[...,None],float('inf')).amin(1)
            mx=zz.masked_fill(~mask[...,None],-float('inf')).amax(1)
            hit=mask.any(1)
            nlo=torch.where(hit[...,None],torch.where(seen[...,None],torch.minimum(lo,mn),mn),lo)
            nhi=torch.where(hit[...,None],torch.where(seen[...,None],torch.maximum(hi,mx),mx),hi)
        return BusState(payload,nlo,nhi,seen|hit,torch.zeros_like(p),0,(s.epoch+1)%self.reset)

class FusedHH(nn.Module):
    """Wrap a PR159 HH native model. State includes native state and bus state.
    Calls can split at arbitrary token boundaries; bus commits at global block boundaries.
    """
    def __init__(self,native,bus=None):
        super().__init__(); assert native.kind=='HH'; self.native=native
        self.bus=GeoBus(layers=len(native.core.blocks)) if bus is None else bus
    def forward(self,x,state=None,carry=False):
        native,bus=(None,None) if state is None else state
        out=[]; off=0
        while off<x.shape[1]:
            phase=0 if bus is None else bus.phase
            n=min(x.shape[1]-off,self.bus.block-phase)
            h,last,ax=self.native.local(x[:,off:off+n],self.native.core.emb,None if native is None else native[1])
            if bus is None: bus=self.bus.initial(h)
            ss=[]; parts=[]
            for i,l in enumerate(self.native.core.blocks):
                side=self.bus.read(i,h,bus)
                h,s=l(h,ax,self.native.payload_map[i],None if native is None else native[0][i],side)
                ss.append(s);parts.append(self.bus.collect(i,h))
            out.append(F.linear(self.native.core.norm(h),self.native.core.emb.weight))
            native=(ss,last);bus=self.bus.advance(bus,parts,n);off+=n
        y=torch.cat(out,1);return (y,(native,bus)) if carry else y
