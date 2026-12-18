"""CMT-002 differentiable causal decoder. Independent implementation of CMT-001.
No prior Woyengi model code or weights. Engineering reference; no fused-kernel claims.
"""
from dataclasses import dataclass, asdict
from typing import Optional
import hashlib, json, math
import torch
from torch import nn
from torch.nn import functional as F

@dataclass(frozen=True)
class Config:
    vocab:int=256
    width:int=384
    layers:int=12
    q_heads:int=6
    kv_heads:int=2
    ff:int=896
    block:int=64
    recent_blocks:int=8
    max_cells:int=128
    mode:str="contrast"  # full, local, mean, contrast
    axis_seed:int=1729
    eps:float=1e-6
    def __post_init__(self):
        if min(self.vocab,self.width,self.layers,self.q_heads,self.kv_heads,self.ff,self.block,self.recent_blocks,self.max_cells)<1:
            raise ValueError("nonpositive config")
        if self.width%self.q_heads or self.q_heads%self.kv_heads or (self.width//self.q_heads)%2:
            raise ValueError("incompatible heads")
        if self.mode not in ("full","local","mean","contrast") or not math.isfinite(self.eps) or self.eps<=0:
            raise ValueError("invalid mode/epsilon")
    @property
    def hd(self): return self.width//self.q_heads
    @property
    def recent(self): return self.block*self.recent_blocks

def stat_dtype(x):
    return torch.float64 if x.dtype==torch.float64 else torch.float32

@dataclass(frozen=True)
class Cell:
    n:int; start:int; end:int
    mk:torch.Tensor; mv:torch.Tensor
    var:Optional[torch.Tensor]=None
    ck:Optional[torch.Tensor]=None
    cv:Optional[torch.Tensor]=None
    @staticmethod
    def from_block(k,v,axis,start,mode):
        # [batch, kv_heads, time, head_dim]; all old-statistic computations >= FP32.
        kd=k.to(stat_dtype(k));vd=v.to(stat_dtype(v))
        mk=kd.mean(2);mv=vd.mean(2)
        n=k.shape[2]
        if mode=="mean":
            return Cell(n,start,start+n,mk,mv)
        dk=kd-mk.unsqueeze(2);dv=vd-mv.unsqueeze(2)
        z=(dk*axis.to(kd.dtype)[None,:,None,:]).sum(-1)
        return Cell(n,start,start+n,mk,mv,z.square().mean(2),
                    (dk*z.unsqueeze(-1)).mean(2),(dv*z.unsqueeze(-1)).mean(2))
    def merge(self,b,axis):
        if self.end!=b.start or (self.var is None)!=(b.var is None):
            raise ValueError("incompatible merge")
        n=self.n+b.n
        wa=self.n/n;wb=b.n/n
        dk=b.mk-self.mk;dv=b.mv-self.mv
        mk=self.mk+wb*dk;mv=self.mv+wb*dv
        if self.var is None: return Cell(n,self.start,b.end,mk,mv)
        dz=(dk*axis.to(dk.dtype)[None,:,:]).sum(-1)
        return Cell(n,self.start,b.end,mk,mv,
                    wa*self.var+wb*b.var+wa*wb*dz.square(),
                    wa*self.ck+wb*b.ck+wa*wb*dk*dz.unsqueeze(-1),
                    wa*self.cv+wb*b.cv+wa*wb*dv*dz.unsqueeze(-1))
    def poles(self,eps):
        if self.var is None:
            return self.mk.unsqueeze(2),self.mv.unsqueeze(2),(math.log(self.n),)
        # clamp before sqrt so backward cannot evaluate 1/sqrt(0), even on inactive sites.
        scale=self.var.clamp_min(eps*eps).sqrt().unsqueeze(-1)
        valid=(self.var>eps*eps).unsqueeze(-1)
        dk=torch.where(valid,self.ck/scale,torch.zeros_like(self.ck))
        dv=torch.where(valid,self.cv/scale,torch.zeros_like(self.cv))
        return torch.stack((self.mk-dk,self.mk+dk),2),torch.stack((self.mv-dv,self.mv+dv),2),(math.log(self.n/2),)*2

@dataclass(frozen=True)
class Carry:
    pos:int
    raw_start:int
    k:torch.Tensor
    v:torch.Tensor
    cells:tuple=()

def rope(x,pos):
    # x [B,H,T,D]
    dt=stat_dtype(x)
    freq=10000.0**(-torch.arange(0,x.shape[-1],2,device=x.device,dtype=dt)/x.shape[-1])
    phase=torch.arange(pos,pos+x.shape[2],device=x.device,dtype=dt)[:,None]*freq[None,:]
    c=phase.cos().to(x.dtype)[None,None];s=phase.sin().to(x.dtype)[None,None]
    a=x[...,::2];b=x[...,1::2]
    return torch.stack((a*c-b*s,a*s+b*c),dim=-1).flatten(-2)

class RMS(nn.Module):
    def __init__(self,d):
        super().__init__();self.weight=nn.Parameter(torch.ones(d))
    def forward(self,x):
        norm=x.to(stat_dtype(x)).square().mean(-1,keepdim=True).add(1e-5).rsqrt()
        return (x*norm.to(x.dtype))*self.weight.to(x.dtype)

class Attention(nn.Module):
    def __init__(self,c,i):
        super().__init__();self.c=c
        self.q=nn.Linear(c.width,c.width,bias=False)
        self.k=nn.Linear(c.width,c.kv_heads*c.hd,bias=False)
        self.v=nn.Linear(c.width,c.kv_heads*c.hd,bias=False)
        self.o=nn.Linear(c.width,c.width,bias=False)
        g=torch.Generator().manual_seed(c.axis_seed+i)
        axis=F.normalize(torch.randn(c.kv_heads,c.hd,generator=g),dim=-1)
        self.register_buffer("axis",axis,persistent=True)
    def init_carry(self,x):
        c=self.c
        # KV dtype follows projections under autocast, not residual input.
        empty=x.new_empty((x.shape[0],c.kv_heads,0,c.hd))
        return Carry(0,0,empty,empty)
    def forward(self,x,old):
        c=self.c;b,t,_=x.shape
        q=rope(self.q(x).view(b,t,c.q_heads,c.hd).transpose(1,2),old.pos)
        k=rope(self.k(x).view(b,t,c.kv_heads,c.hd).transpose(1,2),old.pos)
        v=self.v(x).view(b,t,c.kv_heads,c.hd).transpose(1,2)
        rawk=torch.cat((old.k.to(k.dtype),k),2)
        rawv=torch.cat((old.v.to(v.dtype),v),2)
        ak=[];av=[];mass=[]
        for cell in old.cells:
            a,z,m=cell.poles(c.eps);ak.append(a.to(q.dtype));av.append(z.to(q.dtype));mass.extend(m)
        archive_len=len(mass)
        # One normalization over all archive poles and exact raw keys; no secondary reader.
        keys=torch.cat((*ak,rawk),2) if ak else rawk
        vals=torch.cat((*av,rawv),2) if av else rawv
        rep=c.q_heads//c.kv_heads
        keys=keys.repeat_interleave(rep,dim=1)
        vals=vals.repeat_interleave(rep,dim=1)
        raw_len=rawk.shape[2]
        if c.mode=="full" and old.pos==0:
            y=F.scaled_dot_product_attention(q,keys,vals,is_causal=True,dropout_p=0.)
        else:
            # The same absolute positions, even when stream calls cross block boundaries.
            qp=torch.arange(old.pos,old.pos+t,device=q.device)
            rp=torch.arange(old.raw_start,old.raw_start+raw_len,device=q.device)
            allow=rp[None,:]<=qp[:,None]
            if c.mode=="local":
                allow &= rp[None,:]>qp[:,None]-c.recent
            bias=q.new_zeros((t,archive_len+raw_len))
            if archive_len:
                bias[:,:archive_len]=torch.tensor(mass,device=q.device,dtype=q.dtype)
            bias[:,archive_len:]=bias[:,archive_len:].masked_fill(~allow,float("-inf"))
            y=F.scaled_dot_product_attention(q,keys,vals,attn_mask=bias,dropout_p=0.)
        out=self.o(y.transpose(1,2).contiguous().view(b,t,c.width))
        pos=old.pos+t;rs=old.raw_start;cells=old.cells
        if c.mode=="local":
            # Exactly bounded logical/backing state; make own compact storage.
            trim=max(0,raw_len-c.recent)
            rawk=rawk[:,:,trim:].contiguous().clone();rawv=rawv[:,:,trim:].contiguous().clone()
            rs+=trim
        elif c.mode in ("contrast","mean") and pos%c.block==0 and raw_len>=c.recent:
            assert raw_len==c.recent
            new=Cell.from_block(rawk[:,:,:c.block],rawv[:,:,:c.block],self.axis,rs,c.mode)
            cells=cells+(new,)
            if len(cells)>c.max_cells:
                j=min(range(len(cells)-1),key=lambda i:(cells[i].n+cells[i+1].n,i))
                cells=cells[:j]+(cells[j].merge(cells[j+1],self.axis),)+cells[j+2:]
            # clone tensors so ephemeral backing storage is not carried into inference
            rawk=rawk[:,:,c.block:].contiguous().clone()
            rawv=rawv[:,:,c.block:].contiguous().clone();rs+=c.block
        return out,Carry(pos,rs,rawk,rawv,cells)

class Layer(nn.Module):
    def __init__(self,c,i):
        super().__init__();self.n1=RMS(c.width);self.n2=RMS(c.width);self.attn=Attention(c,i)
        self.up=nn.Linear(c.width,c.ff,bias=False);self.gate=nn.Linear(c.width,c.ff,bias=False)
        self.down=nn.Linear(c.ff,c.width,bias=False)
    def forward(self,x,old):
        z,s=self.attn(self.n1(x),old);x=x+z
        z=self.n2(x);return x+self.down(self.up(z)*F.silu(self.gate(z))),s

class Transformer(nn.Module):
    def __init__(self,c=Config()):
        super().__init__();self.c=c;self.emb=nn.Embedding(c.vocab,c.width)
        self.blocks=nn.ModuleList([Layer(c,i) for i in range(c.layers)]);self.norm=RMS(c.width)
        self.apply(self._init)
    @staticmethod
    def _init(m):
        if isinstance(m,(nn.Embedding,nn.Linear)):nn.init.normal_(m.weight,mean=0.,std=.02)
    def forward(self,tokens,state=None,return_state=False):
        if tokens.ndim!=2 or tokens.shape[1]==0 or tokens.dtype!=torch.long:raise ValueError("tokens")
        c=self.c;x0=self.emb(tokens[:,:1])
        if state is None: state=tuple(l.attn.init_carry(x0) for l in self.blocks)
        if len(state)!=c.layers or any(s.pos!=state[0].pos or s.k.shape[0]!=tokens.shape[0] for s in state):
            raise ValueError("session shape/cursor mismatch")
        chunks=[];off=0
        while off<tokens.shape[1]:
            pos=state[0].pos
            take=tokens.shape[1]-off if c.mode=="full" else min(tokens.shape[1]-off,c.block-pos%c.block)
            x=self.emb(tokens[:,off:off+take]);new=[]
            for l,s in zip(self.blocks,state):
                x,s=l(x,s);new.append(s)
            state=tuple(new);chunks.append(F.linear(self.norm(x),self.emb.weight));off+=take
        logits=torch.cat(chunks,1)
        return (logits,state) if return_state else logits
    def parameters_count(self):return sum(p.numel() for p in self.parameters())
    def identity(self):
        h=hashlib.sha256(json.dumps(asdict(self.c),sort_keys=True).encode())
        for name,t in self.state_dict().items():
            x=t.detach().cpu().contiguous()
            h.update(name.encode());h.update(str(x.dtype).encode());h.update(json.dumps(list(x.shape)).encode())
            h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

def state_payload(state):
    """Tensor backing bytes at inference boundary (not allocator/device peak)."""
    unique={}
    for s in state:
        tensors=[s.k,s.v]
        for cell in s.cells:tensors.extend(x for x in (cell.mk,cell.mv,cell.var,cell.ck,cell.cv) if x is not None)
        for t in tensors:
            if t.numel():
                st=t.untyped_storage();unique[(str(t.device),st.data_ptr())]=st.nbytes()
    return sum(unique.values())

def export_carry(model,state):
    def entry(s):
        return {"pos":s.pos,"raw_start":s.raw_start,"k":s.k.detach().cpu(),"v":s.v.detach().cpu(),
                "cells":[{k:(v.detach().cpu() if torch.is_tensor(v) else v) for k,v in vars(c).items()} for c in s.cells]}
    return {"schema":1,"identity":model.identity(),"layers":[entry(s) for s in state]}

def import_carry(model,data):
    c=model.c; dev=next(model.parameters()).device
    if data["schema"]!=1 or data["identity"]!=model.identity() or len(data["layers"])!=c.layers:
        raise ValueError("session identity")
    out=[]
    for s in data["layers"]:
        pos,rs=s["pos"],s["raw_start"]
        k=s["k"].to(dev);v=s["v"].to(dev)
        if not (0<=rs<=pos) or k.ndim!=4 or k.shape!=v.shape or k.shape[1:]!=(c.kv_heads,pos-rs,c.hd):
            raise ValueError("raw shape")
        if not torch.isfinite(k).all() or not torch.isfinite(v).all():raise ValueError("raw finite")
        if c.mode!="full" and pos-rs>c.recent:raise ValueError("raw capacity")
        cells=[];cursor=0
        for obj in s["cells"]:
            cell=Cell(**{key:val.to(dev) if torch.is_tensor(val) else val for key,val in obj.items()})
            if cell.start!=cursor or cell.end-cell.start!=cell.n or cell.n<=0:
                raise ValueError("cell partition")
            shape=(k.shape[0],c.kv_heads,c.hd)
            if cell.mk.shape!=shape or cell.mv.shape!=shape:raise ValueError("moment shape")
            if c.mode=="contrast":
                if cell.var is None or cell.ck is None or cell.cv is None or cell.var.shape!=shape[:-1] or cell.ck.shape!=shape or cell.cv.shape!=shape:
                    raise ValueError("contrast shape")
                if (cell.var<0).any():raise ValueError("variance")
            elif c.mode!="mean" or any(x is not None for x in (cell.var,cell.ck,cell.cv)):raise ValueError("mode")
            if any(not torch.isfinite(t).all() for t in (cell.mk,cell.mv,cell.var,cell.ck,cell.cv) if t is not None):raise ValueError("moment finite")
            cursor=cell.end;cells.append(cell)
        if len(cells)>c.max_cells or (c.mode in ("mean","contrast") and cursor!=rs) or (c.mode=="full" and rs!=0):
            raise ValueError("archive capacity/partition")
        out.append(Carry(pos,rs,k,v,tuple(cells)))
    if len({s.pos for s in out})!=1 or len({s.k.shape[0] for s in out})!=1:raise ValueError("layer cursor/batch")
    return tuple(out)
