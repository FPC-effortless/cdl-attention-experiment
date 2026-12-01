"""Calibration adapters; exact COG vendor and upstream nanoGPT, new GRU and Liquid-style controls."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from vendor.cog009 import NativeLM
from vendor.nanogpt import GPT, GPTConfig

ARMS=("HH","U","UA","AU","A0","nanoGPT","GRU","LFM-style")

class GRULM(nn.Module):
    def __init__(self,d=288):
        super().__init__()
        self.emb=nn.Embedding(256,d)
        self.gru=nn.GRU(d,d,2,batch_first=True)
        self.norm=nn.LayerNorm(d)
    def forward(self,x,state=None,carry=False):
        h,s=self.gru(self.emb(x),state)
        logits=F.linear(self.norm(h),self.emb.weight)
        return (logits,s) if carry else logits

class GatedConv(nn.Module):
    def __init__(self,d=128,k=7):
        super().__init__();self.k=k
        self.inp=nn.Linear(d,3*d,bias=False); self.out=nn.Linear(d,d,bias=False)
        self.conv=nn.Conv1d(d,d,k,groups=d,bias=False)
    def forward(self,x,state=None):
        b,c,u=self.inp(x).chunk(3,dim=-1); z=b*u
        h=z.new_zeros(z.size(0),self.k-1,z.size(-1)) if state is None else state
        z=torch.cat((h,z),dim=1)
        y=self.conv(z.transpose(1,2)).transpose(1,2)
        return self.out(c*y),z[:,-(self.k-1):].clone()

class Attention(nn.Module):
    def __init__(self,d=128,heads=4,kv=2,window=None):
        super().__init__();self.heads=heads;self.kv=kv;self.hd=d//heads;self.window=window
        self.q=nn.Linear(d,d,bias=False);self.k=nn.Linear(d,kv*self.hd,bias=False)
        self.v=nn.Linear(d,kv*self.hd,bias=False);self.out=nn.Linear(d,d,bias=False)
        rot=self.hd if window else self.hd//2;self.rot=rot
        theta=10000 if window else 1000000
        self.register_buffer("freq",torch.exp(-math.log(theta)*torch.arange(0,rot,2)/rot),persistent=False)
    def rope(self,x,pos):
        f=pos[:,None]*self.freq[None,:]; c=f.cos().to(x.dtype);s=f.sin().to(x.dtype)
        a,b=x[...,:self.rot].unflatten(-1,(-1,2)).unbind(-1)
        return torch.cat((torch.stack((a*c-b*s,a*s+b*c),dim=-1).flatten(-2),x[...,self.rot:]),dim=-1)
    def forward(self,x,state=None):
        b,t,d=x.shape;p=0 if state is None else state[2]
        pos=torch.arange(p,p+t,device=x.device)
        q=self.rope(self.q(x).view(b,t,self.heads,self.hd).transpose(1,2),pos)
        k=self.rope(self.k(x).view(b,t,self.kv,self.hd).transpose(1,2),pos)
        v=self.v(x).view(b,t,self.kv,self.hd).transpose(1,2)
        if state is not None: k=torch.cat((state[0],k),2);v=torch.cat((state[1],v),2)
        kp=torch.arange(p+t-k.size(2),p+t,device=x.device); gap=pos[:,None]-kp[None,:]
        mask=gap>=0
        if self.window: mask=mask&(gap<self.window)
        repeat=self.heads//self.kv
        h=F.scaled_dot_product_attention(q,k.repeat_interleave(repeat,1),v.repeat_interleave(repeat,1),attn_mask=mask)
        keep=self.window-1 if self.window else k.size(2)
        return self.out(h.transpose(1,2).reshape(b,t,d)),(k[:,:,-keep:].clone(),v[:,:,-keep:].clone(),p+t)

class HybridBlock(nn.Module):
    def __init__(self,kind,d=128,ff=528):
        super().__init__(); self.norms=nn.ModuleList([nn.RMSNorm(d,eps=1e-5) for _ in range(4)])
        self.mix=GatedConv(d) if kind=="C" else Attention(d,window=256 if kind=="S" else None)
        self.up=nn.Linear(d,ff,bias=False);self.gate=nn.Linear(d,ff,bias=False);self.down=nn.Linear(ff,d,bias=False)
    def forward(self,x,state=None):
        y,s=self.mix(self.norms[0](x),state);u=x+self.norms[1](y);v=self.norms[2](u)
        return u+self.norms[3](self.down(F.silu(self.gate(v))*self.up(v))),s

class LiquidStyleLM(nn.Module):
    """Independent scaled C/S/C/G control, NOT official LFM3 weights or exact architecture."""
    def __init__(self,d=128):
        super().__init__();self.emb=nn.Embedding(256,d)
        self.blocks=nn.ModuleList([HybridBlock(k,d) for k in "CSCG"])
        self.norm=nn.RMSNorm(d,eps=1e-5)
    def forward(self,x,state=None,carry=False):
        h=self.emb(x);ss=[]
        for i,block in enumerate(self.blocks):
            h,s=block(h,None if state is None else state[i]);ss.append(s)
        y=F.linear(self.norm(h),self.emb.weight)
        return (y,ss) if carry else y

def build(arm,seed,context=1024,scale="calibration"):
    if scale!="calibration": raise ValueError("10M adapters not yet admitted; do not silently widen historical COG")
    torch.manual_seed(seed)
    if arm in ("HH","U","UA","AU","A0"): return NativeLM(arm)
    if arm=="nanoGPT": return GPT(GPTConfig(block_size=context,vocab_size=256,n_layer=3,n_head=6,n_embd=156,dropout=0.,bias=False))
    if arm=="GRU": return GRULM()
    if arm=="LFM-style": return LiquidStyleLM()
    raise ValueError("unknown arm")

def logits(model,x):
    if isinstance(model,GPT):
        # Pinned upstream GPT.forward uses targets.view(-1); sliced B>1 inputs
        # are non-contiguous. Preserve the upstream model and normalize layout.
        x=x.contiguous()
        return model(x,x)[0]
    return model(x)

def parameters(model): return sum(p.numel() for p in model.parameters())

def preflight(arm,seed=9001):
    m=build(arm,seed);m.eval()
    x=torch.arange(29)[None]%256;z=x.clone();z[:,17:]=(z[:,17:]+71)%256
    with torch.no_grad():
        y=logits(m,x);v=logits(m,z);causal=(y[:,:17]-v[:,:17]).abs().max().item()
        chunk=None
        if arm!="nanoGPT":
            a,s=m(x[:,:11],carry=True);b,_=m(x[:,11:],s,True)
            chunk=(torch.cat((a,b),1)-y).abs().max().item()
    if not (causal<1e-4 and (chunk is None or chunk<1e-4)): raise ValueError("causal/chunk parity failed")
    n=parameters(m)
    if abs(n-1080000)/1080000>0.02: raise ValueError("parameter mismatch: "+str(n))
    m.train();loss=F.cross_entropy(logits(m,x[:,:-1]).flatten(0,1),x[:,1:].flatten());loss.backward()
    gradients=[p.grad for p in m.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all().item() for g in gradients): raise ValueError("invalid gradients")
    return {"arm":arm,"seed":seed,"parameters":n,"causal_error":causal,"chunk_error":chunk,"finite_gradient":True,"gradient_parameter_elements":sum(g.numel() for g in gradients)}
