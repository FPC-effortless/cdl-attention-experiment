"""Bounded COG loop-memory adapter; experimental, not faithful MoLT/MoLA."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from model import D

MODES = ('direct','residual','depth','prefix','separate','depth_separate')
@dataclass
class Carry:
    native: object
    prefix: tuple = ()
    schedule: str = 'fixed'
    depth: int = 0

class LoopMemory(nn.Module):
    def __init__(self, base, slots=4):
        super().__init__()
        if base.kind not in ('HH','U'): raise ValueError('HH/U only')
        if slots < 1: raise ValueError('slots must be positive')
        self.base, self.slots = base, slots
        self.norm = nn.LayerNorm(D)
        self.transition = nn.Linear(3*D, D)
        self.gate = nn.Linear(3*D, D)
        self.depth_write = nn.Linear(D,D,bias=False)
        self.depth_read = nn.Linear(slots*D,D,bias=False)
        self.decoder = nn.Linear(D,D,bias=False)
        nn.init.normal_(self.decoder.weight, std=.01)

    def step(self, h, anchor, read):
        v = torch.cat((self.norm(h),anchor,read),-1)
        return h + torch.sigmoid(self.gate(v))*torch.tanh(self.transition(v))

    def output(self, h, separate=False):
        h=self.norm(h)
        if separate: h=h+self.decoder(h)
        return F.linear(h,self.base.core.emb.weight)

    def local_loop(self, h, anchor, k, depth, separate, read_all=False, erase=False):
        bank=h.new_zeros((*h.shape[:-1],self.slots,D)) if depth else None
        for i in range(k):
            read=h.new_zeros(h.shape)
            if depth:
                bank=torch.cat((bank[...,1:,:],self.depth_write(h).unsqueeze(-2)),-2)
                if not erase: read=self.depth_read(bank.flatten(-2))
            h=self.step(h,anchor,read)
            if read_all and i+1<k: self.output(h,separate)
        return self.output(h,separate)

    def prefix_loop(self,h0,anchor,k,history=()):
        # No dependency on same-position previous-depth h. One prior position only.
        if history and len(history)!=k+1: raise ValueError('depth mismatch')
        if not history: history=tuple(h0.new_zeros((h0.shape[0],1,D)) for _ in range(k+1))
        h=h0; nxt=[h0[:,-1:].clone()]
        for j in range(k):
            previous=torch.cat((history[j],h[:,:-1]),dim=1)
            h=self.step(h0,anchor,previous)
            nxt.append(h[:,-1:].clone())
        return h,tuple(nxt)

    def prefix_online(self,h0,anchor,last):
        # One step per token; recursively feeds preceding token's final state.
        # Not equivalent to fixed-depth loop forcing.
        if last is None: last=h0.new_zeros((h0.shape[0],1,D))
        ys=[]
        for t in range(h0.shape[1]):
            last=self.step(h0[:,t:t+1],anchor[:,t:t+1],last)
            ys.append(last)
        return torch.cat(ys,1), (last.clone(),)

    def forward(self,x,carry=None,mode='direct',k=0,schedule='fixed',read_all=False,erase_depth=False):
        if mode not in MODES or k<0 or schedule not in ('fixed','online') or x.ndim!=2 or x.size(1)==0:
            raise ValueError('invalid arguments')
        if mode!='prefix' and schedule!='fixed': raise ValueError('online only for prefix')
        if carry is not None and (carry.schedule!=schedule or carry.depth!=k): raise ValueError('incompatible carry')
        native=None if carry is None else carry.native
        z,n,h=self.base(x,state=native,carry=True,features=True)
        if mode=='direct' or k==0: return z,Carry(n,(),schedule,k)
        anchor=h  # immutable contextual input; raw embedding ablation in next phase
        if mode=='prefix':
            old=() if carry is None else carry.prefix
            if schedule=='fixed':
                h,p=self.prefix_loop(h,anchor,k,old)
            else:
                if old and len(old)!=1: raise ValueError('online history mismatch')
                h,p=self.prefix_online(h,anchor,old[0] if old else None)
            return self.output(h,True),Carry(n,p,schedule,k)
        z=self.local_loop(h,anchor,k,mode in ('depth','depth_separate'),mode in ('separate','depth_separate'),read_all,erase_depth)
        return z,Carry(n,(),schedule,k)

    def hybrid_prefill(self,x,k):
        if k<1: raise ValueError('hybrid needs positive depth')
        z,c=self(x,mode='prefix',k=k)
        return z,Carry(c.native,(c.prefix[-1],),'online',k)
