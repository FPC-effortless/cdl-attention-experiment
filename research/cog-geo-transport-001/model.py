"""COG-GEO-TRANSPORT-001: causal, bounded geometric memory reference.
No history attention, no supplied keys/roles. Dense routing and eager scan are
reference implementations, not optimized kernels. PyTorch >= 2.2.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def affine_prefix(a, b):
    """Inclusive work-efficient tree scan of maps x -> a*x+b, along dim 1.
    Supports broadcastable a,b and real or complex coefficients.
    """
    if a.size(1) == 1:
        return a, b
    n = a.size(1) // 2 * 2
    ae, ao = a[:, :n:2], a[:, 1:n:2]
    be, bo = b[:, :n:2], b[:, 1:n:2]
    pa, pb = affine_prefix(ao * ae, bo + ao * be)
    ea = torch.cat((ae[:, :1], ae[:, 1:] * pa[:, :-1]), 1)
    eb = torch.cat((be[:, :1], be[:, 1:] + ae[:, 1:] * pb[:, :-1]), 1)
    aa = torch.stack((ea, pa), 2).flatten(1, 2)
    bb = torch.stack((eb, pb), 2).flatten(1, 2)
    if n != a.size(1):
        aa = torch.cat((aa, a[:, -1:] * pa[:, -1:]), 1)
        bb = torch.cat((bb, b[:, -1:] + a[:, -1:] * pb[:, -1:]), 1)
    return aa, bb


def evolve(a, b, initial):
    a, b = affine_prefix(a, b)
    return a * initial[:, None] + b


class GeoMemory(nn.Module):
    def __init__(self, d=128, slots=32, key=16, value=32, phases=4,
                 rotation='fixed', phase_read=True, chunk=128):
        super().__init__()
        assert rotation in ('none', 'fixed', 'learned') and chunk > 0
        self.slots, self.value, self.phases = slots, value, phases
        self.rotation, self.phase_read, self.chunk = rotation, phase_read, chunk
        self.write_key = nn.Linear(d, key, bias=False)
        self.read_key = nn.Linear(d, key, bias=False)
        self.prototypes = nn.Parameter(torch.randn(slots, key) / math.sqrt(key))
        self.write_gate = nn.Linear(d, 1)
        self.payload = nn.Linear(d, value)
        self.phase_query = nn.Linear(d, 2 * phases, bias=False)
        self.out = nn.Linear(value + 2 * phases, d, bias=False)
        self.register_buffer('freq', torch.logspace(-3, 0, phases))
        if rotation == 'learned':
            self.angle = nn.Linear(d, phases)
            nn.init.zeros_(self.angle.weight); nn.init.zeros_(self.angle.bias)

    def initial(self, x):
        # Reference keeps recurrent arithmetic in FP32 (FP64 for gradcheck).
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        p = torch.zeros(x.size(0), self.slots, self.value, device=x.device, dtype=dtype)
        c = torch.zeros_like(p[..., :1])
        z = torch.complex(torch.zeros_like(p[..., :1]).expand(-1,-1,self.phases).clone(),
                          torch.zeros_like(p[..., :1]).expand(-1,-1,self.phases).clone())
        return p, c, z

    def forward(self, x, state=None):
        if x.ndim != 3 or x.size(1) == 0:
            raise ValueError('expected nonempty [batch,time,channels]')
        p, c, z = self.initial(x) if state is None else state
        proto = F.normalize(self.prototypes, dim=-1)
        k = F.normalize(self.write_key(x), dim=-1)
        q = F.normalize(self.read_key(x), dim=-1)
        w = (6 * (k @ proto.T)).softmax(-1) * self.write_gate(x).sigmoid()
        v = self.payload(x).tanh()
        read = 6 * (q @ proto.T)
        pq = self.phase_query(x).tanh()
        if self.rotation == 'none':
            theta = torch.zeros_like(pq[..., :self.phases])
        else:
            theta = self.freq.to(p.dtype).expand(x.size(0), x.size(1), -1)
            if self.rotation == 'learned':
                theta = theta + self.angle(x).tanh().to(p.dtype) * self.freq
        rot = torch.polar(torch.ones_like(theta, dtype=p.dtype), theta.to(p.dtype))
        outs = []
        for start in range(0, x.size(1), self.chunk):
            sl = slice(start, start + self.chunk)
            g = w[:, sl, :, None].to(p.dtype)
            a = 1 - g
            ps = evolve(a, g * v[:, sl, None].to(p.dtype), p)
            cs = evolve(a, g, c)
            az = a * rot[:, sl, None]
            zs = evolve(az, g.expand_as(az).to(az.dtype), z)
            # Read previous memory, never this token's write. Current input is
            # still available through the residual and the local path.
            pp = torch.cat((p[:, None], ps[:, :-1]), 1)
            cc = torch.cat((c[:, None], cs[:, :-1]), 1)
            zz = torch.cat((z[:, None], zs[:, :-1]), 1)
            zz = torch.view_as_real(zz).flatten(-2)
            score = read[:, sl].to(p.dtype) + cc.squeeze(-1).clamp_min(1e-8).log()
            if self.phase_read:
                score = score + (zz * pq[:, sl, None].to(p.dtype)).sum(-1) / math.sqrt(2*self.phases)
            prob = torch.cat((score, torch.zeros_like(score[..., :1])), -1).softmax(-1)[..., :-1]
            content = (prob[..., None] * pp).sum(-2)
            phase = (prob[..., None] * zz).sum(-2) if self.phase_read else torch.zeros_like(content[..., :1]).expand(*content.shape[:-1], 2*self.phases)
            outs.append(self.out(torch.cat((content, phase), -1).to(x.dtype)))
            p, c, z = ps[:, -1].clone(), cs[:, -1].clone(), zs[:, -1].clone()
        return torch.cat(outs, 1), (p, c, z)


class GeoLayer(nn.Module):
    def __init__(self, d, ff, **memory):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.local = nn.Linear(3*d, d, bias=False)
        self.mem = GeoMemory(d=d, **memory)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x, state=None):
        u = self.norm(x)
        tail = u.new_zeros(u.size(0), 2, u.size(-1)) if state is None else state[0]
        seq = torch.cat((tail, u), 1)
        h = u + self.local(torch.cat((seq[:, :-2], seq[:, 1:-1], seq[:, 2:]), -1))
        y, mem = self.mem(h, None if state is None else state[1])
        x = x + h - u + y
        return x + self.ff(self.norm2(x)), (seq[:, -2:].clone(), mem)


class GeoLM(nn.Module):
    def __init__(self, vocab=256, d=128, layers=2, ff=384, **memory):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(GeoLayer(d, ff, **memory) for _ in range(layers))
        self.norm = nn.LayerNorm(d)

    def forward(self, tokens, state=None):
        x = self.emb(tokens)
        states = []
        for i, layer in enumerate(self.layers):
            x, s = layer(x, None if state is None else state[i]); states.append(s)
        return F.linear(self.norm(x), self.emb.weight), tuple(states)
