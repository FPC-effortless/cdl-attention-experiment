"""COG independent units: read local content, not a supplied branch."""
import torch
from torch import nn
from torch.nn import functional as F

D, W, K = 16, 8, 5
LEVELS = ((3,7),(1,3),(0,1))

def leaf(route):
    node=torch.zeros(len(route),device=route.device,dtype=torch.long)
    for _ in LEVELS:
        node=2*node+1+route.gather(1,node[:,None]).squeeze(1)
    return node

def fixtures(n,seed,held=False,near=False):
    g=torch.Generator().manual_seed(seed)
    bits=torch.randint(2,(n,7,W-1),generator=g)
    a=torch.cat([bits,(bits.sum(-1,keepdim=True)%2)^int(held)],-1)
    mask=torch.zeros_like(a)
    if near:
        mask.scatter_(-1,torch.rand(n,7,W,generator=g).argsort(-1)[...,:2],1)
    else:
        h=torch.randint(1,1<<(W-1),(n,7,1),generator=g)
        raw=(h>>torch.arange(W-1))&1
        mask=torch.cat([raw,raw.sum(-1,keepdim=True)%2],-1)
    b=a^mask
    route=torch.randint(2,(n,7),generator=g)
    l=torch.randint(2,(n,),generator=g)
    t=torch.arange(n)
    x=torch.zeros(n,15,2,dtype=torch.long)
    vals=x.clone(); vals[:,7:,1]=torch.randint(2,(n,8),generator=g);vals[:,0,1]=l
    tags=torch.zeros(n,15,W,dtype=torch.long)
    tags[:,1::2]=torch.where(route[...,None].bool(),b,a)
    tags[:,2::2]=torch.where(route[...,None].bool(),a,b)
    cue=torch.zeros_like(tags);cue[:,:7]=a
    dest=leaf(route); r2=route.clone();r2[:,0]^=1; alt=leaf(r2)
    # Make the root cue switch decisive, even if the model leaks both leaf values.
    vals[t,alt,1]=1-vals[t,dest,1]
    changed=vals.clone();changed[t,dest,1]^=1
    irrelevant=vals.clone()
    other=(dest-7+1)%8+7
    irrelevant[t,other,1]^=1
    cue2=cue.clone();cue2[:,0]=b[:,0]
    # Exchange complete root subtrees with cues, tags and contents together.
    order=[0,2,1,5,6,3,4,11,12,13,14,7,8,9,10]
    stack=lambda *x:torch.stack(x,1)
    v=stack(vals,changed,irrelevant,vals,vals[:,order])
    q=stack(cue,cue,cue,cue2,cue[:,order])
    k=stack(tags,tags,tags,tags,tags[:,order])
    actual=vals[t,dest,1]^l
    y=stack(actual,1-actual,actual,1-actual,actual)
    return (v.float().mul(2).sub(1),q.float().mul(2).sub(1),k.float().mul(2).sub(1)),y

class Relay(nn.Module):
    def __init__(self):
        super().__init__()
        self.init=nn.Linear(2,D)
        self.q=nn.ModuleList(nn.Linear(W,K,bias=False) for _ in LEVELS)
        self.k=nn.ModuleList(nn.Linear(W,K,bias=False) for _ in LEVELS)
        self.msg=nn.ModuleList(nn.Linear(D,D) for _ in LEVELS)
        self.update=nn.ModuleList(nn.Linear(2*D,D) for _ in LEVELS)
        self.gate=nn.ModuleList(nn.Linear(D,D) for _ in LEVELS)
        self.out=nn.Sequential(nn.Linear(D,D),nn.Tanh(),nn.Linear(D,2))

    def advance(self,state,cues,tags,i,mode):
        s,e=LEVELS[i]
        old=state[:,s:e]
        candidate=tags[:,2*s+1:2*e+1].reshape(-1,e-s,2,W)
        children=state[:,2*s+1:2*e+1].reshape(-1,e-s,2,D)
        q=cues[:,s:e]
        if mode=='zero': msg=torch.zeros_like(old); pick=torch.zeros_like(old[:,:,0],dtype=torch.long)
        else:
            if mode=='exact':
                logits=(q.unsqueeze(-2)*candidate).sum(-1)
            else:
                if mode=='blank_cue': q=torch.zeros_like(q)
                logits=(self.q[i](q).unsqueeze(-2)*self.k[i](candidate)).sum(-1)*K**-.5
            pick=logits.argmax(-1)
            if mode=='reverse':pick=1-pick
            if mode=='dense' or (mode=='st' and self.training):
                p=logits.softmax(-1)
                if mode=='st':p=F.one_hot(pick,2).to(p.dtype)+(p-p.detach())
                msg=(self.msg[i](children).tanh()*p.unsqueeze(-1)).sum(-2)
            else:
                chosen=children.gather(2,pick[...,None,None].expand(-1,-1,1,D)).squeeze(2)
                msg=self.msg[i](chosen).tanh()
        updated=old+self.gate[i](old).sigmoid()*self.update[i](torch.cat([old,msg],-1)).tanh()
        return torch.cat([state[:,:s],updated,state[:,e:]],dim=1),pick

    def forward(self,v,q,k,mode='hard',cycles=3,trace=False):
        state=self.init(v).tanh()
        steps=[]
        for i in range(cycles):
            state,pick=self.advance(state,q,k,i,mode)
            steps.append(pick)
        return (self.out(state[:,0]),torch.cat(steps[::-1],-1)) if trace else self.out(state[:,0])

def target(q,k):
    return (q[:,:7,None,:]==k[:,1:].reshape(-1,7,2,W)).all(-1).long().argmax(-1)

def flatten(x):return tuple(a.flatten(0,1) for a in x)
