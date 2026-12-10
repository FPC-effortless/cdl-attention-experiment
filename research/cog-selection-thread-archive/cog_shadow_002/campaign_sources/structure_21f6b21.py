"""Isolated paired-recurrence adapter; archived parent is never modified."""
import hashlib
import importlib.util
import math
from pathlib import Path
import types
import torch
from torch import nn

PARENT = Path(__file__).resolve().parents[1] / 'cog-lm-context-002-paired' / 'tri_parent.py'
raw = PARENT.read_bytes()
if hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest() != '5a0602df385663a169e853847c09a1fbe16cb914':
    raise RuntimeError('Pinned parent changed')
spec = importlib.util.spec_from_file_location('structure_parent', PARENT)
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)


def product(a, b, diagonal=False):
    if diagonal:
        return a * b
    ar, ai = a.unbind(-1)
    br, bi = b.unbind(-1)
    return torch.stack((ar*br-ai*bi, ar*bi+ai*br), -1)


def paired_scan(z, rho, theta, state=None, diagonal=False, chunk=64):
    """Affine prefix scan with native innovation (1-rho)*tanh(z).

    Inputs z/rho have [B,T,D], theta [B,T,D/2]; rho is tied in pairs.
    No cumulative-product division, complex dtype, or additional carried state.
    """
    if chunk < 1 or z.shape[1] < 1 or z.shape[-1] % 2:
        raise ValueError('Positive chunk/time and even state width required')
    r = rho.unflatten(-1, (-1, 2))[..., 0]
    if diagonal:
        # Positive contraction in both axes; zero theta gives native rho.
        powers = torch.stack(((theta/math.pi).exp(), (-theta/math.pi).exp()), -1)
        a = r.unsqueeze(-1).pow(powers)
    else:
        a = r.unsqueeze(-1)*torch.stack((theta.cos(), theta.sin()), -1)
    c = ((1-rho)*z).unflatten(-1, (-1, 2))
    s = torch.zeros_like(c[:, 0]) if state is None else state.unflatten(-1, (-1, 2))
    out = []
    for aa, cc in zip(a.split(chunk, 1), c.split(chunk, 1)):
        j = 1
        while j < aa.shape[1]:
            aa, cc = (torch.cat((aa[:, :j], product(aa[:, j:], aa[:, :-j], diagonal)), 1),
                      torch.cat((cc[:, :j], cc[:, j:] + product(aa[:, j:], cc[:, :-j], diagonal)), 1))
            j *= 2
        y = product(aa, s[:, None], diagonal) + cc
        s = y[:, -1]
        out.append(y.flatten(-2))
    return torch.cat(out, 1), s.flatten(-2).clone()


def temporal(self, z, g, raw_gate, state):
    features = raw_gate.unflatten(-1, (-1, 2))
    contrast = features[..., 0] - features[..., 1]
    theta = math.pi * torch.tanh(contrast * self.angle_gain)
    return paired_scan(z, g, theta, state, diagonal=self.structure_mode == 'anisotropic')


def install(model, mode='rotation'):
    if mode not in ('rotation', 'zero', 'anisotropic'):
        raise ValueError(mode)
    if any(hasattr(b, 'angle_gain') for b in model.blocks):
        raise ValueError('Already installed')
    for block in model.blocks:
        if not isinstance(block, parent.Native):
            raise ValueError('This adapter supports all-native H layers only')
        block.register_parameter('angle_gain', nn.Parameter(block.inp.weight.new_zeros(block.d//2), requires_grad=mode != 'zero'))
        block.structure_mode = mode
        block.forward = types.MethodType(structure_forward, block)
    return model


def build(mode='native', scale='17m', seed=9301):
    _, _, n, _ = parent.SCALES[scale]
    model = parent.build(scale, 'H'*n, seed)
    return model if mode == 'native' else install(model, mode)

# Exact parent forward body except gate capture and temporal scan call.
from torch.nn import functional as F
hard, scan, delta = parent.hard, parent.scan, parent.delta
SLOTS, SYMBOL, ADDR, PAYLOAD = parent.SLOTS, parent.SYMBOL, parent.ADDR, parent.PAYLOAD

def structure_forward(self,h,ax,state=None):
    typ,key,val=ax;role=hard(typ.softmax(-1));addr=hard(key.softmax(-1));w=role[...,1:2]+role[...,3:4];rd=role[...,2:3]
    gate=w*addr;u=self.norm(h);z,g=self.inp(u).chunk(2,-1);raw_gate=g;g=.5+.49*g.sigmoid()
    g=g.unflatten(-1,(self.d//2,2)).mean(-1,keepdim=True).expand(*g.shape[:-1],self.d//2,2).flatten(-2)
    r,rs=temporal(self,z.tanh(),g,raw_gate,None if state is None else state[0])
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
