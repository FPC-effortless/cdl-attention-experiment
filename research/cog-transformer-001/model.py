"""COG-TRANSFORMER-001: matched hybrid reference implementations.
Native COG blocks and scans are imported from the frozen STRUCTURE parent.
No checkpoint conversion or performance claim.
"""
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cog-structure-002"))
import runtime as rt
P = rt.ref.parent

MODES = ("gqa", "gqa_frontend", "native", "hybrid_full", "hybrid_local", "hybrid_assisted", "hybrid_fifo", "hybrid_assisted_hard")

def recall_prior(score,ids,fade_width=.01):
    """Continuous sparse weight at the top-k boundary; no extra KV blocks."""
    n=ids.size(-1)
    prior=score.log_softmax(-1).gather(-1,ids)+math.log(score.size(-1))
    if n==score.size(-1): return prior
    cutoff=score.topk(n+1,dim=-1).values[...,-1:]
    margin=((score.gather(-1,ids)-cutoff)/fade_width).clamp(0,1)
    weight=margin.square()*(3-2*margin)
    return (prior+weight.clamp_min(1e-30).log()).masked_fill(weight==0,float("-inf"))

class GQA(nn.Module):
    def __init__(self, d, ff, heads, kv_heads, mode, block=64, recent=8, archive=32, topk=2):
        super().__init__()
        if d % heads or heads % kv_heads or (d // heads) % 2:
            raise ValueError("incompatible heads")
        if min(block, recent, archive, topk) < 1 or topk > archive:
            raise ValueError("invalid cache configuration")
        self.heads, self.kv_heads, self.hd = heads, kv_heads, d // heads
        self.mode, self.block, self.recent, self.archive, self.topk = mode, block, recent, archive, topk
        self.norm, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, kv_heads*self.hd, bias=False)
        self.v = nn.Linear(d, kv_heads*self.hd, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        if mode == "assisted":
            self.gate = nn.Linear(d, self.hd)
        self.register_buffer("freq", torch.exp(-math.log(10000)*torch.arange(0,self.hd,2)/self.hd), persistent=False)

    def rotate(self, x, pos):
        theta = torch.arange(pos,pos+x.size(2),device=x.device,dtype=torch.float32)[:,None]*self.freq.float()
        co, si = theta.cos().to(x.dtype), theta.sin().to(x.dtype)
        a,b = x.unflatten(-1,(-1,2)).unbind(-1)
        return torch.stack((a*co-b*si,a*si+b*co),-1).flatten(-2)

    def local_attention(self,q,k,v,p):
        t = q.size(2)
        mask = None if p == 0 or t == 1 else torch.arange(k.size(2),device=q.device)[None,:] <= torch.arange(p,p+t,device=q.device)[:,None]
        return F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=p==0 and t>1,enable_gqa=self.heads!=self.kv_heads)

    def recall_attention_oracle(self,q,k,v,p,bank,r):
        # Candidate routing scans bounded block summaries, not all historical tokens.
        # Exact attention is computed only over local tokens and selected archived blocks.
        b,h,t,d = q.shape
        n = min(self.topk,len(bank))
        if self.mode == "assisted":
            summaries = torch.stack([z[2] for z in bank],1).float()
            score = 8*torch.einsum("btd,bmd->btm",F.normalize(r.float(),dim=-1),F.normalize(summaries,dim=-1))
            ids = score.topk(n,dim=-1).indices
            prior = recall_prior(score,ids)
        else:
            ids = torch.arange(len(bank)-n,len(bank),device=q.device).view(1,1,n).expand(b,t,n)
            prior = q.new_zeros(b,t,n)
        ix = torch.arange(b,device=q.device)[:,None,None]
        # Gather raw, position-encoded KV for selected blocks only.
        rk = torch.stack([z[0] for z in bank],1)[ix,ids]  # B,T,N,KV,C,D
        rv = torch.stack([z[1] for z in bank],1)[ix,ids]
        def arrange(z):
            return z.permute(0,3,1,2,4,5).flatten(3,4).repeat_interleave(h//self.kv_heads,1)
        rk,rv = arrange(rk),arrange(rv)
        k,v = (z.repeat_interleave(h//self.kv_heads,1) for z in (k,v))
        local = torch.einsum("bhtd,bhsd->bhts",q.float(),k.float())/math.sqrt(d)
        mask = torch.arange(k.size(2),device=q.device)[None,:] <= torch.arange(p,p+t,device=q.device)[:,None]
        local = local.masked_fill(~mask,float("-inf"))
        remote = torch.einsum("bhtd,bhtsd->bhts",q.float(),rk.float())/math.sqrt(d)
        remote = remote+prior[:,None].repeat_interleave(self.block,-1)
        w = torch.cat((local,remote),-1).softmax(-1)
        wl,wr = w.split((local.size(-1),remote.size(-1)),-1)
        return (torch.einsum("bhts,bhsd->bhtd",wl,v.float())+torch.einsum("bhts,bhtsd->bhtd",wr,rv.float())).to(q.dtype)

    def recall_attention(self,q,k,v,p,bank,r):
        # Candidate routing scans bounded block summaries, not all historical tokens.
        # Exact attention is computed only over local tokens and selected archived blocks.
        b,h,t,d = q.shape
        n = min(self.topk,len(bank))
        if self.mode == "assisted":
            summaries = torch.stack([z[2] for z in bank],1).float()
            score = 8*torch.einsum("btd,bmd->btm",F.normalize(r.float(),dim=-1),F.normalize(summaries,dim=-1))
            ids = score.topk(n,dim=-1).indices
            prior = recall_prior(score,ids)
        else:
            ids = torch.arange(len(bank)-n,len(bank),device=q.device).view(1,1,n).expand(b,t,n)
            prior = q.new_zeros(b,t,n)
        ix = torch.arange(b,device=q.device)[:,None,None]
        # Gather raw, position-encoded KV for selected blocks only.
        rk = torch.stack([z[0] for z in bank],1)[ix,ids]  # B,T,N,KV,C,D
        rv = torch.stack([z[1] for z in bank],1)[ix,ids]
        # Keep KV grouped: avoid materializing repeated KV tensors per query head.
        groups = h//self.kv_heads
        qg = q.reshape(b,self.kv_heads,groups,t,d).float()
        rk = rk.permute(0,3,1,2,4,5).flatten(3,4).float()
        rv = rv.permute(0,3,1,2,4,5).flatten(3,4).float()
        local = torch.einsum("bkgtd,bksd->bkgts",qg,k.float())/math.sqrt(d)
        mask = torch.arange(k.size(2),device=q.device)[None,:] <= torch.arange(p,p+t,device=q.device)[:,None]
        local = local.masked_fill(~mask,float("-inf"))
        remote = torch.einsum("bkgtd,bktsd->bkgts",qg,rk)/math.sqrt(d)
        remote = remote+prior[:,None,None].repeat_interleave(self.block,-1)
        w = torch.cat((local,remote),-1).softmax(-1)
        wl,wr = w.split((local.size(-1),remote.size(-1)),-1)
        result = torch.einsum("bkgts,bksd->bkgtd",wl,v.float())+torch.einsum("bkgts,bktsd->bkgtd",wr,rv)
        return result.reshape(b,h,t,d).to(q.dtype)


    def recall_attention_hard(self,q,k,v,p,bank,r):
        # Candidate routing scans bounded block summaries, not all historical tokens.
        # Exact attention is computed only over local tokens and selected archived blocks.
        b,h,t,d = q.shape
        n = min(self.topk,len(bank))
        if self.mode == "assisted":
            summaries = torch.stack([z[2] for z in bank],1).float()
            score = 8*torch.einsum("btd,bmd->btm",F.normalize(r.float(),dim=-1),F.normalize(summaries,dim=-1))
            ids = score.topk(n,dim=-1).indices
            prior = score.log_softmax(-1).gather(-1,ids)+math.log(len(bank))
        else:
            ids = torch.arange(len(bank)-n,len(bank),device=q.device).view(1,1,n).expand(b,t,n)
            prior = q.new_zeros(b,t,n)
        ix = torch.arange(b,device=q.device)[:,None,None]
        # Gather raw, position-encoded KV for selected blocks only.
        rk = torch.stack([z[0] for z in bank],1)[ix,ids]  # B,T,N,KV,C,D
        rv = torch.stack([z[1] for z in bank],1)[ix,ids]
        # Keep KV grouped: avoid materializing repeated KV tensors per query head.
        groups = h//self.kv_heads
        qg = q.reshape(b,self.kv_heads,groups,t,d).float()
        rk = rk.permute(0,3,1,2,4,5).flatten(3,4).float()
        rv = rv.permute(0,3,1,2,4,5).flatten(3,4).float()
        local = torch.einsum("bkgtd,bksd->bkgts",qg,k.float())/math.sqrt(d)
        mask = torch.arange(k.size(2),device=q.device)[None,:] <= torch.arange(p,p+t,device=q.device)[:,None]
        local = local.masked_fill(~mask,float("-inf"))
        remote = torch.einsum("bkgtd,bktsd->bkgts",qg,rk)/math.sqrt(d)
        remote = remote+prior[:,None,None].repeat_interleave(self.block,-1)
        w = torch.cat((local,remote),-1).softmax(-1)
        wl,wr = w.split((local.size(-1),remote.size(-1)),-1)
        result = torch.einsum("bkgts,bksd->bkgtd",wl,v.float())+torch.einsum("bkgts,bktsd->bkgtd",wr,rv)
        return result.reshape(b,h,t,d).to(q.dtype)


    def forward(self,h,state=None):
        b,t,d = h.shape
        if t < 1:
            raise ValueError("nonempty sequence required")
        pos = 0 if state is None else state["pos"]
        u = self.norm(h)
        def project(m,n): return m(u).reshape(b,t,n,self.hd).transpose(1,2)
        qr,kr,v = project(self.q,self.heads),project(self.k,self.kv_heads),project(self.v,self.kv_heads)
        q,k = self.rotate(qr,pos),self.rotate(kr,pos)
        if self.mode == "full":
            if state is not None:
                k,v = torch.cat((state["k"],k),2),torch.cat((state["v"],v),2)
            y = self.local_attention(q,k,v,pos)
            st = {"pos":pos+t,"k":k.clone(),"v":v.clone()}
        else:
            recent = [] if state is None else list(state["recent"])
            bank = [] if state is None else list(state["bank"])
            partial = None if state is None else state["partial"]
            carry = None if state is None else state["route"]
            routes = None
            if self.mode == "assisted":
                z = qr.float().mean(1).tanh()
                a = .5+.499*self.gate(u).float().sigmoid()
                routes,carry = rt.scalar_scan(z,a,carry)
            outputs,offset = [],0
            while offset < t:
                length = min(t-offset,self.block-(pos+offset)%self.block)
                sl = slice(offset,offset+length)
                kk,vv = k[:,:,sl],v[:,:,sl]
                raw_sum = kr[:,:,sl].float().sum((1,2)) if self.mode == "assisted" else None
                if partial is not None:
                    kk,vv = torch.cat((partial[0],kk),2),torch.cat((partial[1],vv),2)
                    if raw_sum is not None: raw_sum = raw_sum+partial[2]
                allk = torch.cat([z[0] for z in recent]+[kk],2)
                allv = torch.cat([z[1] for z in recent]+[vv],2)
                p = allk.size(2)-length
                if bank and self.mode in ("assisted","fifo"):
                    outputs.append(self.recall_attention(q[:,:,sl],allk,allv,p,bank,None if routes is None else routes[:,sl]))
                else:
                    outputs.append(self.local_attention(q[:,:,sl],allk,allv,p))
                if kk.size(2) == self.block:
                    summary = None if raw_sum is None else raw_sum/(self.block*self.kv_heads)
                    recent.append((kk.clone(),vv.clone(),summary))
                    partial = None
                    if len(recent)>self.recent:
                        old = recent.pop(0)
                        if self.mode in ("assisted","fifo"):
                            bank.append(old)
                            if len(bank)>self.archive: bank.pop(0)
                else:
                    partial = (kk.clone(),vv.clone(),raw_sum)
                offset += length
            y = torch.cat(outputs,2)
            st = {"pos":pos+t,"recent":tuple(recent),"bank":tuple(bank),"partial":partial,"route":carry}
        h = h+self.out(y.transpose(1,2).reshape(b,t,d))
        return h+self.ff(self.norm2(h)),st

@dataclass(frozen=True)
class Config:
    mode: str
    d: int
    depth: int
    heads: int
    kv_heads: int
    ff: int
    block: int = 64
    recent: int = 8
    archive: int = 32
    topk: int = 2
    stride: int = 4

class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        if cfg.mode not in MODES or cfg.depth<1 or cfg.stride<2 or cfg.d%2:
            raise ValueError("invalid config")
        self.cfg = cfg
        self.emb = nn.Embedding(256,cfg.d)
        self.local = None if cfg.mode == "gqa" else P.Local(cfg.d)
        if cfg.mode == "gqa_frontend":
            # Only native H layers consume the auxiliary key/val logits. Use
            # parameter-free passthroughs in the attention-only frontend so the
            # original h/last transform is unchanged and every parameter is active.
            self.local.keyhead = nn.Identity()
            self.local.valhead = nn.Identity()
        self.norm = nn.LayerNorm(cfg.d)
        self.kinds = tuple("A" if cfg.mode.startswith("gqa") or (cfg.mode.startswith("hybrid") and ((i+1)%cfg.stride==0 or i==cfg.depth-1)) else "H" for i in range(cfg.depth))
        amode = {"hybrid_local":"local","hybrid_assisted":"assisted","hybrid_assisted_hard":"assisted","hybrid_fifo":"fifo"}.get(cfg.mode,"full")
        self.blocks = nn.ModuleList([P.Native(cfg.d,cfg.ff) if kind=="H" else GQA(cfg.d,cfg.ff,cfg.heads,cfg.kv_heads,amode,cfg.block,cfg.recent,cfg.archive,cfg.topk) for kind in self.kinds])
        if cfg.mode == "hybrid_assisted_hard":
            for kind,m in zip(self.kinds,self.blocks):
                if kind=="A": m.recall_attention=m.recall_attention_hard
        rt.optimize(SimpleNamespace(blocks=[m for kind,m in zip(self.kinds,self.blocks) if kind=="H"]),"native")
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m,nn.Linear):
                    m.weight.normal_(0,1/math.sqrt(m.in_features))
                    if m.bias is not None: m.bias.zero_()
                elif isinstance(m,nn.Embedding): m.weight.normal_(0,.02)
            for m in self.blocks:
                if isinstance(m,P.Native):
                    nn.init.eye_(m.payload_map.weight)
                    nn.init.zeros_(m.payload_map.bias)

    def forward(self,x,state=None,carry=False):
        if x.ndim!=2 or x.size(1)==0:
            raise ValueError("expected nonempty [batch,time] byte IDs")
        if self.local is None: h,last,ax = self.emb(x),None,None
        else: h,last,ax = self.local(x,self.emb,None if state is None else state[1])
        states = []
        for i,(kind,m) in enumerate(zip(self.kinds,self.blocks)):
            st = None if state is None else state[0][i]
            h,s = m(h,ax,st) if kind=="H" else m(h,st)
            states.append(s)
        logits = F.linear(self.norm(h),self.emb.weight)
        return (logits,(tuple(states),last)) if carry else logits

def count(m): return sum(p.numel() for p in m.parameters())

def build(mode,seed=17,target=17_000_000,d=384,depth=12,heads=6,kv_heads=2,**kw):
    # All blocks share the FFN width within an arm; match total trainable count.
    with torch.device("meta"):
        base = count(Model(Config(mode,d,depth,heads,kv_heads,1,**kw)))
    ff = max(1,1+round((target-base)/(depth*(2*d+1))))
    torch.manual_seed(seed)
    m = Model(Config(mode,d,depth,heads,kv_heads,ff,**kw))
    if abs(count(m)-target)/target>.002:
        raise ValueError("cannot match requested parameter budget")
    return m

def state_bytes(state):
    # Count actual underlying storage, deduplicating views.
    seen=set()
    def walk(x):
        if isinstance(x,torch.Tensor):
            s=x.untyped_storage()
            key=(str(x.device),s.data_ptr())
            if key in seen: return 0
            seen.add(key)
            return s.nbytes()
        if isinstance(x,dict): return sum(walk(v) for v in x.values())
        if isinstance(x,(list,tuple)): return sum(walk(v) for v in x)
        return 0
    return walk(state)
