"""COG-GEO-BIND-002: isolated reference ablations, no training claims."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model import GeoLM, GeoMemory, evolve


def route(logits, topk=0):
    soft = logits.softmax(-1)
    if not topk:
        return soft
    ids = logits.topk(topk, dim=-1).indices
    masked = torch.full_like(logits, -torch.inf).scatter(-1, ids, logits.gather(-1, ids))
    hard = masked.softmax(-1)
    # Exact sparse forward, dense surrogate gradient. Dense computation remains.
    return hard.detach() + (soft - soft.detach())


def joint_scan(a, g, rot, value, initial):
    """J[t,s,f,r] = (1-w) exp(i theta) J[t-1] + w * value[t,r]."""
    coefficient = (a * rot[:, :, None])[..., None]
    offset = (g[..., None] * value[:, :, None, None, :]).to(coefficient.dtype)
    offset = offset.expand(-1, -1, -1, rot.shape[-1], -1)
    return evolve(coefficient, offset, initial)


class BoundMemory(GeoMemory):
    def __init__(self, d=128, slots=32, key=16, value=32, phases=4,
                 rotation='fixed', phase_read=True, chunk=128, rank=0,
                 topk=0, normalize=False):
        super().__init__(d, slots, key, value, phases, rotation, phase_read, chunk)
        if rank < 0 or rank > value or topk < 0 or topk > slots:
            raise ValueError('invalid rank or topk')
        if rank and not phase_read:
            raise ValueError('joint read requires phase_read')
        self.rank, self.topk, self.normalize = rank, topk, normalize
        if rank:
            self.compress = nn.Linear(value, rank, bias=False) if rank != value else nn.Identity()
            self.joint_out = nn.Linear(rank, d, bias=False)
            nn.init.zeros_(self.joint_out.weight) # baseline-compatible initialization

    def initial(self, x):
        p,c,z = super().initial(x)
        if self.rank:
            return p,c,z,z.new_zeros(*z.shape,self.rank)
        return p,c,z

    def forward(self, x, state=None):
        if x.ndim != 3 or not x.size(1):
            raise ValueError('expected nonempty [batch,time,channels]')
        state = self.initial(x) if state is None else state
        p,c,z = state[:3]
        j = state[3] if self.rank else None
        proto = F.normalize(self.prototypes,dim=-1)
        k = F.normalize(self.write_key(x),dim=-1)
        q = F.normalize(self.read_key(x),dim=-1)
        w = route(6*(k@proto.T),self.topk)*self.write_gate(x).sigmoid()
        v = self.payload(x).tanh()
        read = 6*(q@proto.T)
        pq = self.phase_query(x).tanh()
        theta = torch.zeros_like(pq[...,:self.phases]) if self.rotation=='none' else self.freq.to(p.dtype).expand(x.size(0),x.size(1),-1)
        if self.rotation=='learned':
            theta = theta + self.angle(x).tanh().to(p.dtype)*self.freq
        rot = torch.polar(torch.ones_like(theta,dtype=p.dtype),theta.to(p.dtype))
        compressed = self.compress(v) if self.rank else None
        outs=[]
        for start in range(0,x.size(1),self.chunk):
            sl=slice(start,start+self.chunk)
            g=w[:,sl,:,None].to(p.dtype); a=1-g
            ps=evolve(a,g*v[:,sl,None].to(p.dtype),p)
            cs=evolve(a,g,c)
            az=a*rot[:,sl,None]
            zs=evolve(az,g.expand_as(az).to(az.dtype),z)
            pp=torch.cat((p[:,None],ps[:,:-1]),1)
            cc=torch.cat((c[:,None],cs[:,:-1]),1)
            zz=torch.view_as_real(torch.cat((z[:,None],zs[:,:-1]),1)).flatten(-2)
            score=read[:,sl].to(p.dtype)+cc.squeeze(-1).clamp_min(1e-8).log()
            if self.phase_read:
                score=score+(zz*pq[:,sl,None].to(p.dtype)).sum(-1)/math.sqrt(2*self.phases)
            prob=torch.cat((score,torch.zeros_like(score[...,:1])),-1).softmax(-1)[...,:-1]
            denom=cc.clamp_min(1e-6) if self.normalize else torch.ones_like(cc)
            content=(prob[...,None]*pp/denom).sum(-2)
            phase=(prob[...,None]*zz).sum(-2) if self.phase_read else torch.zeros_like(content[...,:1]).expand(*content.shape[:-1],2*self.phases)
            y=self.out(torch.cat((content,phase),-1).to(x.dtype))
            if self.rank:
                js=joint_scan(a,g,rot[:,sl],compressed[:,sl].to(p.dtype),j)
                jj=torch.cat((j[:,None],js[:,:-1]),1)
                # Query-weighted cosine and sine content moments, NOT an exact age lookup.
                coeff=pq[:,sl].to(p.dtype).reshape(x.size(0),-1,self.phases,2)
                joint=(jj.real*coeff[:, :, None,:,0,None]+jj.imag*coeff[:,:,None,:,1,None]).sum(-2)/math.sqrt(2*self.phases)
                y=y+self.joint_out((prob[...,None]*joint/denom).sum(-2).to(x.dtype))
                j=js[:,-1].clone()
            outs.append(y)
            p,c,z=ps[:,-1].clone(),cs[:,-1].clone(),zs[:,-1].clone()
        return torch.cat(outs,1),(p,c,z,j) if self.rank else (p,c,z)


class BoundLM(GeoLM):
    def __init__(self,vocab=256,d=128,layers=2,ff=384,**memory):
        base={k:v for k,v in memory.items() if k not in ('rank','topk','normalize')}
        super().__init__(vocab,d,layers,ff,**base)
        for layer in self.layers:
            original=layer.mem
            layer.mem=BoundMemory(d=d,**memory)
            layer.mem.load_state_dict(original.state_dict(),strict=False)
