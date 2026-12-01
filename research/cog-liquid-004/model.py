"""COG-Liquid-001: experimental scale-aware adaptation of REPAIR-009 HH.
Not a checkpoint-compatible port. Historical source: 99a97c1b2ff9c669f4e45356b02083d3bc29a621.
"""
import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

SCHEDULES = {
    'liquid': 'CCMSCMCSCMCS', # 6 convolution, 3 memory, 3 sliding
    'free':   'CCMMCMCMCMCM',
    'lfm':    'CCGSCGCSCGCS',
    'native': 'M'*12,
    'unified':'U'*12,
    'gqa':    'A'*12,
    'gru':    'R'*12,
}
# Use consistent shared vocabulary and depth across all comparisons.
@dataclass(frozen=True)
class Config:
    d: int
    ff: int
    arm: str = 'liquid'
    vocab: int = 4096
    window: int = 256
    kernel: int = 7
    heads: int = 4
    kv_heads: int = 2
    @property
    def slots(self): return max(8,self.d//32)
    @property
    def key(self): return max(24,self.d//4)
    @property
    def payload(self): return max(8,self.d//16)

def hard(p):
    return F.one_hot(p.argmax(-1),p.size(-1)).to(p.dtype) + (p-p.detach())

def scan(z,a,s=None):
    # Historical affine prefix-scan; blockwise to bound temporary memory.
    if s is None: s=torch.zeros_like(z[:,0])
    out=[]
    for zz,aa in zip(z.split(64,1),a.split(64,1)):
        A,C=aa,(1-aa)*zz
        j=1
        while j<zz.size(1):
            A,C=(torch.cat((A[:,:j],A[:,j:]*A[:,:-j]),1),
                 torch.cat((C[:,:j],C[:,j:]+A[:,j:]*C[:,:-j]),1))
            j*=2
        y=A*s[:,None]+C; s=y[:,-1];out.append(y)
    return torch.cat(out,1),s

def delta(k,v,q,g,s,chunk=32):
    # REPAIR-009 causal delta-rule solve, includes current token's update.
    # FP32 solve for stability, including under autocast.
    typ=v.dtype; out=[]
    with torch.autocast(device_type=v.device.type,enabled=False):
        k,v,q,g,s=[x.float() for x in (k,v,q,g,s)]
        for kk,vv,qq,gg in zip(k.split(chunk,1),v.split(chunk,1),q.split(chunk,1),g.split(chunk,1)):
            gg=gg[...,None]; system=(gg*(kk@kk.transpose(-1,-2))).tril(-1)
            rhs=gg*(vv-kk@s)
            u=torch.linalg.solve_triangular(system,rhs,upper=False,unitriangular=True)
            out.append(qq@s+(qq@kk.transpose(-1,-2)).tril()@u)
            s=s+kk.transpose(-1,-2)@u
    return torch.cat(out,1).to(typ),s

class Conv(nn.Module):
    def __init__(self,c):
        super().__init__();d=c.d; self.k=c.kernel
        self.inp=nn.Linear(d,3*d,bias=False);self.conv=nn.Conv1d(d,d,self.k,groups=d,bias=False);self.out=nn.Linear(d,d,bias=False)
    def forward(self,x,state=None):
        b,c,u=self.inp(x).chunk(3,-1);z=b*u
        if state is None: state=z.new_zeros(z.size(0),self.k-1,z.size(-1))
        z=torch.cat((state,z),1);y=self.conv(z.transpose(1,2)).transpose(1,2)
        return self.out(c*y),z[:,-(self.k-1):].contiguous()

class Attention(nn.Module):
    def __init__(self,c,local,plain=False):
        super().__init__();self.plain=plain;self.local=local;self.window=c.window;self.h=c.heads;self.kv=c.kv_heads;self.hd=c.d//c.heads
        assert c.d%c.heads==0 and self.h%self.kv==0 and self.hd%4==0
        self.rot=self.hd if local or plain else self.hd//2
        self.q=nn.Linear(c.d,c.d,bias=False);self.k=nn.Linear(c.d,self.kv*self.hd,bias=False);self.v=nn.Linear(c.d,self.kv*self.hd,bias=False)
        self.g=None if plain else nn.Linear(c.d,self.h,bias=False);self.out=nn.Linear(c.d,c.d,bias=False)
        self.register_buffer('freq',torch.exp(-math.log(10000 if local or plain else 1000000)*torch.arange(0,self.rot,2).float()/self.hd),persistent=False)
    def forward(self,x,state=None):
        b,t,d=x.shape; p=0 if state is None else state[2]
        def shape(a,h):return a.view(b,t,h,self.hd).transpose(1,2)
        q,k,v=shape(self.q(x),self.h),shape(self.k(x),self.kv),shape(self.v(x),self.kv)
        theta=torch.arange(p,p+t,device=x.device)[:,None].float()*self.freq.float();co,si=theta.cos().to(q.dtype),theta.sin().to(q.dtype)
        def rotate(w):
            a,b=w[...,:self.rot].unflatten(-1,(-1,2)).unbind(-1)
            return torch.cat((torch.stack((a*co-b*si,a*si+b*co),-1).flatten(-2),w[...,self.rot:]),-1)
        q,k=rotate(q),rotate(k)
        if state is not None:k=torch.cat((state[0],k),2);v=torch.cat((state[1],v),2)
        # Sliding attention is tiled by query blocks; no full T^2 local mask.
        # Full attention uses optimized SDPA causal path for uncached prefill.
        rep=self.h//self.kv; start=p+t-k.size(2)
        if not self.local and state is None:
            y=F.scaled_dot_product_attention(q,k.repeat_interleave(rep,1),v.repeat_interleave(rep,1),is_causal=True)
        else:
            pieces=[];block=self.window if self.local else t
            for a in range(0,t,block):
                e=min(t,a+block);lo=max(0,p+a-self.window+1-start) if self.local else 0;hi=p+e-start
                qp=torch.arange(p+a,p+e,device=x.device)[:,None];kp=torch.arange(start+lo,start+hi,device=x.device)[None,:]
                mask=kp<=qp
                if self.local:mask=mask&(kp>qp-self.window)
                pieces.append(F.scaled_dot_product_attention(q[:,:,a:e],k[:,:,lo:hi].repeat_interleave(rep,1),v[:,:,lo:hi].repeat_interleave(rep,1),attn_mask=mask))
            y=torch.cat(pieces,2)
        if self.g is not None:y=y*self.g(x).sigmoid().transpose(1,2).unsqueeze(-1)
        keep=self.window-1 if self.local else k.size(2)
        return self.out(y.transpose(1,2).reshape(b,t,d)),(k[:,:,-keep:].contiguous(),v[:,:,-keep:].contiguous(),p+t)

class Memory(nn.Module):
    """HH-derived typed slots + temporal recurrence + causal associative delta."""
    def __init__(self,c,unified=False):
        super().__init__();self.c=c;self.unified=unified;d=c.d;s,k,p=c.slots,c.key,c.payload
        L=lambda a,b:nn.Linear(a,b,bias=False)
        self.temporal=L(d,2*d);self.route=L(d,s);self.role=L(d,4);self.payload=L(d,p);self.key=L(d,k);self.query=L(d,k);self.value=L(d,p);self.write=L(d,1);self.direct=L(p,d);self.combine=L(d,d);self.out=L(d,d)
        if unified:
            self.slow=L(d,16);self.action=L(d,3);self.axes=nn.Parameter(torch.randn(2,8));self.initial=nn.Parameter(torch.randn(8)*.02);self.side=L(16,d)
            self.register_buffer('retention',torch.logit(torch.tensor([.75,.75,.97,.97,.997,.997,.9999,.9999])))
    def forward(self,x,state=None):
        b,t,d=x.shape;c=self.c;z,a=self.temporal(x).chunk(2,-1);a=.5+.49*a.sigmoid();a=a.unflatten(-1,(-1,2)).mean(-1,keepdim=True).expand(*a.shape[:-1],d//2,2).flatten(-2)
        r,rs=scan(z.tanh(),a,None if state is None else state[0]);addr=hard(self.route(x).softmax(-1));role=hard(self.role(x).softmax(-1));w=role[...,1:2]+role[...,3:4];rd=role[...,2:3];g=w*addr
        v=self.payload(x).tanh()*role[...,1:2];zz=v.unsqueeze(-2).expand(-1,-1,c.slots,-1);aa=(1-g).unsqueeze(-1).expand_as(zz)
        old=x.new_zeros(b,c.slots,c.payload) if state is None else state[1]
        seq,ns=scan(zz.flatten(-2),aa.flatten(-2),old.flatten(-2));seq=seq.unflatten(-1,(c.slots,c.payload));ns=ns.unflatten(-1,(c.slots,c.payload));msg=(addr.unsqueeze(-1)*seq).sum(-2)
        k=F.normalize(self.key(x),dim=-1);q=F.normalize(self.query(x),dim=-1);v=self.value(x).tanh();gate=self.write(x).squeeze(-1).sigmoid().square()*role[...,0];old=x.new_zeros(b,c.key,c.payload,dtype=torch.float32) if state is None else state[2]
        m,ms=delta(k,v,q,gate,old);msg=msg*(rd+w)+m*role[...,0:1];y=r+self.combine(x+r).sigmoid()*self.direct(msg);ss=(rs,ns,ms)
        if self.unified:
            z,a=self.slow(x).chunk(2,-1);slow,st=scan(z.tanh(),(a+self.retention).sigmoid(),None if state is None else state[3]);k=F.normalize(self.axes[0],dim=-1);w=F.normalize(self.axes[1]-(self.axes[1]@k)*k,dim=-1);v=.5*k+math.sqrt(.75)*w;axes=torch.stack([k,v]);eye=torch.eye(8,device=x.device,dtype=x.dtype);hs=eye[None]-2*axes[:,:,None]*axes[:,None,:];mat=torch.einsum('bti,ijk->btjk',hard(self.action(x).softmax(-1)),torch.cat((eye[None],hs),0));s=self.initial[None].expand(b,-1) if state is None else state[4];out=[]
            for block in mat.split(64,1):
                j=1
                while j<block.size(1):block=torch.cat((block[:,:j],block[:,j:]@block[:,:-j]),1);j*=2
                q=(block@s[:,None,:,None]).squeeze(-1);s=q[:,-1];out.append(q)
            y=y+self.side(torch.cat((slow,torch.cat(out,1)),-1));ss=ss+(st,s)
        return self.out(y),ss

class GRU(nn.Module):
    def __init__(self,c):super().__init__();self.r=nn.GRU(c.d,c.d,batch_first=True,bias=False)
    def forward(self,x,state=None):return self.r(x,state)

class Block(nn.Module):
    def __init__(self,c,kind):
        super().__init__();d=c.d;self.mix={'C':Conv,'M':Memory,'U':lambda c:Memory(c,True),'S':lambda c:Attention(c,True),'G':lambda c:Attention(c,False),'A':lambda c:Attention(c,False,True),'R':GRU}[kind](c)
        self.n1=nn.RMSNorm(d);self.n2=nn.Identity() if kind=='A' else nn.RMSNorm(d);self.n3=nn.RMSNorm(d);self.n4=nn.Identity() if kind=='A' else nn.RMSNorm(d)
        self.up=nn.Linear(d,2*c.ff,bias=False);self.down=nn.Linear(c.ff,d,bias=False)
    def forward(self,x,state=None):
        y,s=self.mix(self.n1(x),state);x=x+self.n2(y);a,b=self.up(self.n3(x)).chunk(2,-1);return x+self.n4(self.down(F.silu(a)*b)),s

def compact_inference_state(state):
    """Copy only excess-storage or non-contiguous views; never mutate state."""
    if isinstance(state, torch.Tensor):
        if not state.is_contiguous() or state.storage_offset() or state.untyped_storage().nbytes()!=state.numel()*state.element_size():
            return state.clone(memory_format=torch.contiguous_format)
        return state
    if isinstance(state, tuple): return tuple(compact_inference_state(s) for s in state)
    if isinstance(state, list): return [compact_inference_state(s) for s in state]
    return state

class Model(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c;self.emb=nn.Embedding(c.vocab,c.d);self.layers=nn.ModuleList(Block(c,k) for k in SCHEDULES[c.arm]);self.norm=nn.RMSNorm(c.d)
        nn.init.normal_(self.emb.weight,std=.02)
    def forward(self,ids,state=None,carry=False):
        x=self.emb(ids);ss=[]
        for i,l in enumerate(self.layers):x,s=l(x,None if state is None else state[i]);ss.append(s)
        z=F.linear(self.norm(x),self.emb.weight)
        if carry and not torch.is_grad_enabled(): ss=compact_inference_state(ss)
        return (z,ss) if carry else z

def count(model):return sum(p.numel() for p in model.parameters())

def fit(target,d,arm='liquid'):
    # Each FF expansion unit adds exactly 3*d*12 parameters.
    with torch.device('meta'):
        fixed=count(Model(Config(d,1,arm))) - 3*d*len(SCHEDULES[arm])
    ff=max(1,round((target-fixed)/(3*d*len(SCHEDULES[arm]))))
    c=Config(d,ff,arm)
    with torch.device('meta'):n=count(Model(c))
    return c,n

SIZES={1700000:96,17000000:320,170000000:1024}
if __name__=='__main__':
    for target,d in SIZES.items():
        for arm in SCHEDULES:
            c,n=fit(target,d,arm);print(target,arm,c.d,c.ff,n,round((n/target-1)*100,4))
