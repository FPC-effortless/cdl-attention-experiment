"""Isolated inference-only candidates, never change training or parent sources."""
import types
import torch
from model import GQA

def delta_one(k,v,q,g,s,chunk=32):
    if k.size(1)!=1:
        from model import P
        return P.delta(k,v,q,g,s,chunk)
    dtype=v.dtype
    with torch.autocast(device_type=k.device.type,enabled=False):
        k,v,q,g,s=(x.float() for x in (k,v,q,g,s))
        u=g[...,None]*(v-k@s)
        out=q@s+(q@k.transpose(-1,-2))@u
        new=s+k.transpose(-1,-2)@u
    return out.to(dtype),new

def native_install(model):
    originals=[]
    for kind,block in zip(model.kinds,model.blocks):
        if kind!="H":continue
        old=block.forward
        fn=old.__func__
        scope=dict(fn.__globals__)
        scope["delta"]=delta_one
        new=types.FunctionType(fn.__code__,scope,fn.__name__,fn.__defaults__,fn.__closure__)
        block.forward=types.MethodType(new,block)
        originals.append((block,old))
    return originals

def restore(originals):
    for block,old in originals:block.forward=old

def preallocated_forward(self,h,state=None):
    if state is None or "capacity" not in state:
        return GQA.forward(self,h,state)
    if self.training or torch.is_grad_enabled() or self.mode!="full":
        raise RuntimeError("preallocated cache is inference-only and single-owner")
    b,t,d=h.shape;pos=state["pos"]
    if pos+t>state["capacity"]:raise ValueError("cache capacity exhausted")
    u=self.norm(h)
    def project(m,n):return m(u).reshape(b,t,n,self.hd).transpose(1,2)
    qr,kr,v=project(self.q,self.heads),project(self.k,self.kv_heads),project(self.v,self.kv_heads)
    q,k=self.rotate(qr,pos),self.rotate(kr,pos)
    state["k"][:,:,pos:pos+t].copy_(k)
    state["v"][:,:,pos:pos+t].copy_(v)
    y=self.local_attention(q,state["k"][:,:,:pos+t],state["v"][:,:,:pos+t],pos)
    h=h+self.out(y.transpose(1,2).reshape(b,t,d))
    return h+self.ff(self.norm2(h)),{"pos":pos+t,"k":state["k"],"v":state["v"],"capacity":state["capacity"]}

def preallocated_install(model,state,extra):
    if torch.is_grad_enabled() or model.training:raise RuntimeError("inference only")
    old=[];layers,last=state;new=[]
    for block,s in zip(model.blocks,layers):
        if not isinstance(block,GQA) or block.mode!="full":raise ValueError("full-GQA control only")
        pos=s["pos"];cap=pos+extra
        k=s["k"].new_empty((*s["k"].shape[:2],cap,s["k"].shape[-1]))
        v=s["v"].new_empty((*s["v"].shape[:2],cap,s["v"].shape[-1]))
        k[:,:,:pos].copy_(s["k"]);v[:,:,:pos].copy_(s["v"])
        old.append((block,block.forward));block.forward=types.MethodType(preallocated_forward,block)
        new.append({"pos":pos,"k":k,"v":v,"capacity":cap})
    return tuple(new),last,old
