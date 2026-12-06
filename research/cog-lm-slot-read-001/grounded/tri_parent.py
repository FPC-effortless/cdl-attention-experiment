"""COG-TRI-001: new byte LM candidate, not a COG-040 checkpoint release.
H = COG-040-derived Native, U = H + REPAIR-009 Unified side, A = full MHA.
References and known changes in README.md. PyTorch reference, not optimized kernels.
"""
import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

VOCAB = 256
SLOTS, SYMBOL, ADDR, PAYLOAD = 8, 8, 24, 32
SCALES = {"1.7m": (1_700_000, 128, 8, 4), "17m": (17_000_000, 384, 12, 6), "170m": (170_000_000, 768, 24, 12)}

def hard(p):
    return F.one_hot(p.argmax(-1), p.size(-1)).to(p.dtype) + (p-p.detach())

def scan(z, a, s=None):
    if s is None: s = torch.zeros_like(z[:, 0])
    out = []
    for zc, ac in zip(z.split(64, 1), a.split(64, 1)):
        A, C, j = ac, (1-ac)*zc, 1
        while j < zc.shape[1]:
            A, C = torch.cat((A[:, :j], A[:, j:]*A[:, :-j]), 1), torch.cat((C[:, :j], C[:, j:]+A[:, j:]*C[:, :-j]), 1)
            j *= 2
        y = A*s[:, None]+C; s = y[:, -1]; out.append(y)
    return torch.cat(out, 1), s

def delta(k, v, q, g, s, chunk=32):
    # FP32 solve and accumulation even under autocast; avoids unsupported low-precision solves.
    dtype = v.dtype
    with torch.autocast(device_type=k.device.type, enabled=False):
        k,v,q,g,s = (x.float() for x in (k,v,q,g,s))
        out = []
        for kk,vv,qq,gg in zip(k.split(chunk,1),v.split(chunk,1),q.split(chunk,1),g.split(chunk,1)):
            gg = gg[...,None]
            system = (gg*(kk@kk.transpose(-1,-2))).tril(-1)
            rhs = gg*(vv-kk@s)
            u = torch.linalg.solve_triangular(system,rhs,upper=False,unitriangular=True)
            out.append(qq@s+(qq@kk.transpose(-1,-2)).tril()@u)
            s = s+kk.transpose(-1,-2)@u
    return torch.cat(out,1).to(dtype),s

class Local(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(5*d,96),nn.GELU(),nn.LayerNorm(96))
        self.key,self.val,self.typ = nn.Linear(96,32),nn.Linear(96,32),nn.Linear(96,4)
        self.keyhead,self.valhead,self.out = nn.Linear(32,8),nn.Linear(32,8),nn.Linear(64,d,bias=False)
    def forward(self,x,emb,last=None):
        if last is None: last = x.new_zeros((x.size(0),4))
        ids = torch.cat((last,x),1); a = emb(ids)
        h = self.trunk(torch.cat([a[:,i:i+x.size(1)] for i in range(5)],-1))
        k,v,ty = self.key(h),self.val(h),self.typ(h); p = ty.softmax(-1)
        z = self.out(torch.cat([k*p[...,1:].sum(-1,keepdim=True),v*p[...,1:2]],-1))
        return a[:,4:]+z,ids[:,-4:].clone(),(ty,self.keyhead(k),self.valhead(v))

class Side(nn.Module):
    def __init__(self,d):
        super().__init__(); self.norm=nn.LayerNorm(d); self.inp=nn.Linear(d,16); self.action=nn.Linear(d,3)
        self.axes=nn.Parameter(torch.randn(2,8)); self.initial=nn.Parameter(torch.randn(8)*.02)
        self.proj=nn.Linear(16,d,bias=False)
        self.register_buffer('retention',torch.logit(torch.tensor([.75,.75,.97,.97,.997,.997,.9999,.9999])))
    def forward(self,h,state=None):
        u=self.norm(h); z,a=self.inp(u).chunk(2,-1)
        slow,ss=scan(z.tanh(),(a+self.retention).sigmoid(),None if state is None else state[0])
        k=F.normalize(self.axes[0],dim=-1); w=F.normalize(self.axes[1]-(self.axes[1]@k)*k,dim=-1)
        v=.5*k+math.sqrt(.75)*w; axes=torch.stack([k,v]); p=hard(self.action(u).softmax(-1))
        eye=torch.eye(8,device=h.device,dtype=h.dtype); Hs=eye[None]-2*axes[:,:,None]*axes[:,None,:]
        A=torch.einsum('bti,ijk->btjk',p,torch.cat([eye[None],Hs],0))
        s=self.initial[None].expand(len(h),-1) if state is None else state[1]; out=[]
        for block in A.split(64,1):
            j=1
            while j<block.size(1):
                block=torch.cat([block[:,:j],block[:,j:]@block[:,:-j]],1);j*=2
            y=(block@s[:,None,:,None]).squeeze(-1);s=y[:,-1];out.append(y)
        return self.proj(torch.cat([slow,torch.cat(out,1)],-1)),(ss,s)

class Native(nn.Module):
    def __init__(self,d,ff,unified=False):
        super().__init__(); self.d=d; self.side=Side(d) if unified else None
        self.norm=nn.LayerNorm(d); self.inp=nn.Linear(d,2*d)
        self.address=nn.Linear(d,ADDR);self.readaddr=nn.Linear(d,ADDR)
        self.payload=nn.Linear(d,PAYLOAD);self.write=nn.Linear(d,1);self.direct=nn.Linear(PAYLOAD,d)
        self.payload_map=nn.Linear(SYMBOL,SYMBOL)
        self.combine=nn.Linear(d,d);self.out=nn.Linear(d,d)
        self.norm2=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Linear(ff,d))
    def forward(self,h,ax,state=None):
        typ,key,val=ax;role=hard(typ.softmax(-1));addr=hard(key.softmax(-1));w=role[...,1:2]+role[...,3:4];rd=role[...,2:3]
        gate=w*addr;u=self.norm(h);z,g=self.inp(u).chunk(2,-1);g=.5+.49*g.sigmoid()
        g=g.unflatten(-1,(self.d//2,2)).mean(-1,keepdim=True).expand(*g.shape[:-1],self.d//2,2).flatten(-2)
        r,rs=scan(z.tanh(),g,None if state is None else state[0])
        slot=h.new_zeros((h.size(0),SLOTS,SYMBOL)) if state is None else state[1]
        bg=torch.zeros((h.size(0),ADDR,PAYLOAD),device=h.device,dtype=torch.float32) if state is None else state[2]
        payload=self.payload_map(val.softmax(-1)).tanh()*role[...,1:2]
        zz=payload.unsqueeze(-2).expand(-1,-1,SLOTS,-1)
        if self.training:
            aa=(1-gate).unsqueeze(-1).expand_as(zz)
            seq,ns=scan(zz.flatten(-2),aa.flatten(-2),slot.flatten(-2));seq=seq.unflatten(-1,(SLOTS,SYMBOL));ns=ns.unflatten(-1,(SLOTS,SYMBOL))
        else:
            t=h.size(1);idx=((torch.arange(t,device=h.device)[None,:,None]+1)*gate.long()).cummax(1).values
            seq=torch.cat([slot[:,None],zz],1).gather(1,idx[...,None].expand(-1,-1,-1,SYMBOL));ns=seq[:,-1].clone()
        msg=(addr.unsqueeze(-1)*seq).sum(-2)*(rd+w)
        k=F.normalize(self.address(u),dim=-1);q=F.normalize(self.readaddr(u),dim=-1)
        v=self.payload(u).tanh();gb=self.write(u).squeeze(-1).sigmoid().square()*role[...,0]
        mb,nb=delta(k,v,q,gb,bg)
        msg=F.pad(msg,(0,PAYLOAD-SYMBOL))+mb*role[...,0:1]
        out=r+self.combine(u+r).sigmoid()*self.direct(msg)
        side_state=None
        if self.side is not None:
            extra,side_state=self.side(h,None if state is None else state[3]);out=out+extra
        h=h+self.out(out);h=h+self.ff(self.norm2(h))
        return h,(rs,ns,nb,side_state)

class MHA(nn.Module):
    def __init__(self,d,ff,heads):
        super().__init__();self.heads=heads;self.hd=d//heads;assert d%heads==0 and self.hd%2==0
        self.norm=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d,bias=False);self.out=nn.Linear(d,d,bias=False)
        self.norm2=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Linear(ff,d))
        self.register_buffer('freq',torch.exp(-math.log(10000)*torch.arange(0,self.hd,2)/self.hd),persistent=False)
    def forward(self,h,state=None):
        b,t,d=h.shape;p=0 if state is None else state[0].size(2)
        q,k,v=[x.reshape(b,t,self.heads,self.hd).transpose(1,2) for x in self.qkv(self.norm(h)).chunk(3,-1)]
        theta=torch.arange(p,p+t,device=h.device,dtype=torch.float32)[:,None]*self.freq.float()
        co,si=theta.cos().to(q.dtype),theta.sin().to(q.dtype)
        def rot(w):
            a,b=w.unflatten(-1,(-1,2)).unbind(-1);return torch.stack((a*co-b*si,a*si+b*co),-1).flatten(-2)
        q,k=rot(q),rot(k)
        if state is not None:k=torch.cat((state[0],k),2);v=torch.cat((state[1],v),2)
        mask=None if p==0 or t==1 else torch.arange(p+t,device=h.device)[None,:]<=torch.arange(p,p+t,device=h.device)[:,None]
        z=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=p==0 and t>1).transpose(1,2).reshape(b,t,d)
        h=h+self.out(z);return h+self.ff(self.norm2(h)),(k,v)

class GRU(nn.Module):
    def __init__(self,d,ff):
        super().__init__();self.norm=nn.LayerNorm(d);self.rnn=nn.GRU(d,d,batch_first=True);self.out=nn.Linear(d,d)
        self.norm2=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Linear(ff,d))
    def forward(self,h,state=None):
        z,s=self.rnn(self.norm(h),state);h=h+self.out(z);return h+self.ff(self.norm2(h)),s

@dataclass(frozen=True)
class Config:
    d:int; layers:str; ff:int; heads:int; vocab:int=VOCAB

class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg
        self.emb=nn.Embedding(cfg.vocab,cfg.d);self.local=Local(cfg.d);self.norm=nn.LayerNorm(cfg.d)
        self.blocks=nn.ModuleList([Native(cfg.d,cfg.ff,c=='U') if c in 'HU' else MHA(cfg.d,cfg.ff,cfg.heads) if c=='A' else GRU(cfg.d,cfg.ff) if c=='R' else None for c in cfg.layers]);assert all(x is not None for x in self.blocks)
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m,nn.Linear):
                    m.weight.normal_(0,1/math.sqrt(m.in_features))
                    if m.bias is not None:m.bias.zero_()
                elif isinstance(m,nn.Embedding):m.weight.normal_(0,.02)
            for m in self.blocks:
                if isinstance(m,Native):
                    nn.init.eye_(m.payload_map.weight);nn.init.zeros_(m.payload_map.bias)
                    if m.side is not None:nn.init.zeros_(m.side.proj.weight)
    def forward(self,x,state=None,carry=False):
        h,last,ax=self.local(x,self.emb,None if state is None else state[1]);states=[]
        for i,(kind,block) in enumerate(zip(self.cfg.layers,self.blocks)):
            st=None if state is None else state[0][i]
            h,s=block(h,ax,st) if kind in 'HU' else block(h,st);states.append(s)
        logits=F.linear(self.norm(h),self.emb.weight)
        return (logits,(tuple(states),last)) if carry else logits

def count(m):return sum(p.numel() for p in m.parameters())

def config(scale,layers=None):
    target,d,n,heads=SCALES[scale];layers=layers or 'HHUA'*(n//4)
    assert len(layers)==n and set(layers)<=set('HUAR')
    with torch.device('meta'):
        base=count(Model(Config(d,layers,1,heads)))
    slope=n*(2*d+1);ff=max(1,1+round((target-base)/slope))
    cfg=Config(d,layers,ff,heads)
    with torch.device('meta'):
        actual=count(Model(cfg))
    assert abs(actual-target)/target<.002,(cfg,actual,target)
    return cfg,actual

def build(scale,layers=None,seed=9301):
    cfg,_=config(scale,layers)
    torch.manual_seed(seed);return Model(cfg)
