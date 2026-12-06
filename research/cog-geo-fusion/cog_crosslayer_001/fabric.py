"""Delayed bounded channel exchange on native HH. No temporal attention.
Fixed publication blocks; arbitrary caller chunking preserves semantics up to FP rounding.
"""
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
class Carry(NamedTuple):
    native: object
    bank: torch.Tensor
    pending: torch.Tensor
    phase: int

class CrossLayer(nn.Module):
    def __init__(self, base, mode='cross', width=16, block=32):
        super().__init__()
        if mode not in ('cross','local','off') or block<1: raise ValueError('invalid mode/block')
        if base.kind!='HH' or len(base.core.blocks)!=2: raise ValueError('HH two-layer only')
        self.base,self.mode,self.width,self.block=base,mode,width,block
        d=base.core.emb.embedding_dim
        self.write=nn.ModuleList([nn.Linear(d,2*width) for _ in range(2)])
        self.admit=nn.ModuleList([nn.Linear(d,2) for _ in range(2)])
        self.read=nn.ModuleList([nn.Linear(2*width,d,bias=False) for _ in range(2)])
        self.subscribe=nn.ModuleList([nn.Linear(d,2) for _ in range(2)])
        self.retain=nn.Parameter(torch.full((2,2,1),2.0))
    def init(self,x):
        bank=self.base.core.emb.weight.new_zeros(x.size(0),2,2,self.width)
        return Carry(None,bank,torch.zeros_like(bank),0)
    def read_bank(self,h,bank,i):
        other=1-i if self.mode=='cross' else i
        selected=torch.stack((bank[:,i,0],bank[:,other,1]),dim=1)
        gate=self.subscribe[i](h).sigmoid().unsqueeze(-1)
        out=self.read[i]((selected[:,None]*gate).flatten(-2))
        return out if self.mode!='off' else out*0
    def forward(self,x,state=None,carry=False,trace=False):
        if x.ndim!=2 or x.shape[1]==0: raise ValueError('nonempty B,T input required')
        s=self.init(x) if state is None else state
        if not 0<=s.phase<self.block: raise ValueError('invalid publication phase')
        outputs=[]; traces=[]; pos=0
        while pos<x.size(1):
            n=min(self.block-s.phase,x.size(1)-pos); ids=x[:,pos:pos+n]; native=s.native
            h,last,ax=self.base.local(ids,self.base.core.emb,None if native is None else native[1]); ss=[]; proposals=[]; reads=[]
            for i,l in enumerate(self.base.core.blocks):
                r=self.read_bank(h,s.bank,i);reads.append(r)
                h,st=l(h,ax,self.base.payload_map[i],None if native is None else native[0][i],r);ss.append(st)
                payload=self.write[i](h).unflatten(-1,(2,self.width)).tanh()
                gate=self.admit[i](h).sigmoid().unsqueeze(-1)
                proposals.append((payload*gate).sum(dim=1))
            pending=s.pending+torch.stack(proposals,dim=1); phase=s.phase+n; bank=s.bank
            if phase==self.block:
                a=self.retain.sigmoid(); bank=a*bank+(1-a)*pending/self.block
                pending=torch.zeros_like(pending);phase=0
            outputs.append(F.linear(self.base.core.norm(h),self.base.core.emb.weight));traces.append(tuple(reads));s=Carry((ss,last),bank,pending,phase);pos+=n
        z=torch.cat(outputs,dim=1)
        if trace:return z,s,tuple(torch.cat([r[i] for r in traces],dim=1) for i in range(2))
        return (z,s) if carry else z
