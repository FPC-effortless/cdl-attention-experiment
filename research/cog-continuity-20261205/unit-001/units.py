"""Independent COG units on a fixed two-neighbor relay graph."""
import torch
from torch import nn
from torch.nn import functional as F
class Units(nn.Module):
    def __init__(self,d=16):
        super().__init__()
        self.d=d
        rand=lambda *shape:nn.Parameter(torch.randn(*shape)*.26)
        self.in_w=rand(15,2,d)
        self.in_b=nn.Parameter(torch.zeros(15,d))
        self.score_q=rand(7,d,d)
        self.score_k=rand(7,d,d)
        self.side=rand(7,2,d)
        self.message=rand(7,d,d)
        self.msg_bias=rand(7,d)
        self.self_w=rand(7,d,d)
        self.update_w=rand(7,d,d)
        self.gate=rand(7,d,d)
        self.read=nn.Sequential(nn.Linear(d,32),nn.Tanh(),nn.Linear(32,2))
    def initial(self,x):
        return (torch.einsum('bni,nid->bnd',x,self.in_w)+self.in_b).tanh()
    def advance(self,s,step,mode,trace=False):
        if step not in (0,1,2): raise ValueError('invalid relay stage')
        if mode not in ('sparse','dense','local','no_message','reversed'): raise ValueError(mode)
        start,end=((3,7),(1,3),(0,1))[step]
        N=end-start
        own=s[:,start:end]
        if mode in ('local','no_message'):
            # Scripted no-message ablation / fit uses only the same local update.
            msg=torch.zeros_like(own)
            idx=None
        else:
            children=s[:,2*start+1:2*end+1].reshape(len(s),N,2,self.d)
            q=torch.einsum('bni,nid->bnd',own,self.score_q[start:end])
            k=torch.einsum('bnci,nid->bncd',children,self.score_k[start:end])+self.side[start:end]
            logits=torch.einsum('bnd,bncd->bnc',q,k)*self.d**-.5
            idx=logits.argmax(-1)
            if mode=='reversed': idx=1-idx
            if mode=='dense' or (mode=='sparse' and self.training):
                p=logits.softmax(-1)
                if mode=='sparse':
                    # Training computes both payloads for straight-through gradients.
                    p=F.one_hot(idx,2).to(p.dtype)+(p-p.detach())
                m=(torch.einsum('bnci,nid->bncd',children,self.message[start:end])+self.msg_bias[start:end,None]).tanh()
                msg=(p[...,None]*m).sum(-2)
            else:
                # Inference selects the sender before the nonlinear payload transform.
                selected=children.gather(2,idx[...,None,None].expand(-1,-1,1,self.d)).squeeze(2)
                msg=(torch.einsum('bni,nid->bnd',selected,self.message[start:end])+self.msg_bias[start:end]).tanh()
        delta=(torch.einsum('bni,nid->bnd',own,self.self_w[start:end])+
               torch.einsum('bni,nid->bnd',msg,self.update_w[start:end])).tanh()
        g=torch.einsum('bni,nid->bnd',own,self.gate[start:end]).sigmoid()
        next_state=torch.cat((s[:,:start],own+g*delta,s[:,end:]),dim=1)
        if trace:
            return next_state,idx
        return next_state
    def forward(self,x,mode='sparse',cycles=3):
        s=self.initial(x)
        for step in range(cycles):s=self.advance(s,step,mode)
        return self.read(s[:,0])

def reached(r):
    pointer=torch.zeros(len(r),dtype=torch.long,device=r.device)
    for _ in range(3):
        pointer=2*pointer+1+r.gather(1,pointer[:,None]).squeeze(1)
    return pointer-7

def labels(r,v,l):
    i=reached(r)
    return v.gather(1,i[:,None]).squeeze(1)^l

def features(r,v,l):
    x=torch.zeros(len(r),15,2,device=r.device)
    x[:,:7,0]=(2*r-1).float()
    x[:,7:,1]=(2*v-1).float()
    x[:,0,1]=(2*l-1).float()
    return x

def make_families(n,seed,split):
    if split not in ('train','heldout'):raise ValueError(split)
    g=torch.Generator().manual_seed(seed)
    # Train sees every destination but only a subset of joint instruction masks.
    masks=torch.tensor([m for m in range(128) if ((m>>1)%5==0)==(split=='heldout')])
    mask=masks[torch.randint(len(masks),(n,),generator=g)]
    r=(mask[:,None]>>torch.arange(7))&1
    v=torch.randint(2,(n,8),generator=g)
    l=torch.randint(2,(n,),generator=g)
    i=reached(r); ids=torch.arange(n)
    flip=v.clone();flip[ids,i]^=1
    distract=v.clone();distract[ids,(i+1)%8]^=1
    r2=r.clone();r2[:,0]^=1
    # Only change the route instruction between these two counterfactuals;
    # give the two reached leaves opposite values in both.
    v2=v.clone(); alternate=reached(r2)
    v2[ids,alternate]=v2[ids,i]^1
    cases=((r,v,l),(r,flip,l),(r,distract,l),(r,v2,l),(r2,v2,l))
    return torch.stack([features(*c) for c in cases],1),torch.stack([labels(*c) for c in cases],1),mask
