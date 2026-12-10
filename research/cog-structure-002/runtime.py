"""Hierarchical real-pair affine scan with an explicit reverse-scan backward."""
import math
from pathlib import Path
import sys
import types
import torch
from torch.autograd.function import once_differentiable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cog-structure-001'))
import structure as ref


def mul(a, b, diagonal):
    return ref.product(a, b, diagonal)


def conj(a, diagonal):
    if diagonal:
        return a
    return torch.stack((a[..., 0], -a[..., 1]), -1)


def prefixes(a, c, diagonal):
    # Time is always the third-last axis, including batched independent chunks.
    n = a.shape[-3]
    j = 1
    while j < n:
        al, cl = a.narrow(-3, j, n-j), c.narrow(-3, j, n-j)
        a, c = (torch.cat((a.narrow(-3, 0, j), mul(al, a.narrow(-3, 0, n-j), diagonal)), -3),
                torch.cat((c.narrow(-3, 0, j), cl+mul(al, c.narrow(-3, 0, n-j), diagonal)), -3))
        j *= 2
    return a, c


def affine(a, c, s, diagonal=False, chunk=64):
    """Inclusive affine scan; [B,T,P,2], initial [B,P,2]."""
    b, t, p, _ = a.shape
    if t == 1:
        return mul(a, s[:, None], diagonal) + c
    n = (t+chunk-1)//chunk
    padding = n*chunk-t
    if padding:
        identity = torch.ones_like(a[:, :1])
        if not diagonal:
            identity = torch.stack((identity[..., 0], torch.zeros_like(identity[..., 1])), -1)
        a = torch.cat((a, identity.expand(b, padding, p, 2)), 1)
        c = torch.cat((c, c.new_zeros(b, padding, p, 2)), 1)
    aa, cc = prefixes(a.reshape(b,n,chunk,p,2), c.reshape(b,n,chunk,p,2), diagonal)
    if n == 1:
        return (mul(aa, s[:,None,None], diagonal)+cc).reshape(b,n*chunk,p,2)[:, :t]
    ta, tc = prefixes(aa[:,:, -1], cc[:,:, -1], diagonal)
    ends = mul(ta, s[:,None], diagonal)+tc
    incoming = torch.cat((s[:,None], ends[:,:-1]), 1)
    return (mul(aa, incoming[:,:,None], diagonal)+cc).reshape(b,n*chunk,p,2)[:, :t]


class ReverseScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, c, s, diagonal, chunk):
        y = affine(a,c,s,diagonal,chunk)
        ctx.save_for_backward(a,y,s)
        ctx.diagonal, ctx.chunk = diagonal, chunk
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y):
        a, y, s = ctx.saved_tensors
        diagonal = ctx.diagonal
        # lambda[t] = grad_y[t] + transpose(A[t+1])*lambda[t+1].
        shifted = torch.cat((conj(a[:,1:],diagonal), torch.zeros_like(a[:,:1])),1)
        lam = affine(shifted.flip(1),grad_y.flip(1),torch.zeros_like(s),diagonal,ctx.chunk).flip(1)
        previous = torch.cat((s[:,None],y[:,:-1]),1)
        da = mul(lam,conj(previous,diagonal),diagonal)
        ds = mul(conj(a[:,0],diagonal),lam[:,0],diagonal)
        return da, lam, ds, None, None


def scan_affine(a,c,s,diagonal=False,chunk=64,reverse=True):
    if chunk < 1 or a.shape[1] < 1:
        raise ValueError('Positive chunk and nonempty sequence required')
    # Accumulation is FP32 for BF16/FP16, float64 remains float64 for gradcheck.
    dtype = torch.float32 if a.dtype in (torch.float16,torch.bfloat16) else a.dtype
    a,c,s = a.to(dtype),c.to(dtype),s.to(dtype)
    return ReverseScan.apply(a,c,s,diagonal,chunk) if reverse else affine(a,c,s,diagonal,chunk)


def scalar_scan(z,a,s=None,reverse=True):
    dtype=z.dtype
    if dtype in (torch.float16,torch.bfloat16): z,a=z.float(),a.float()
    c=((1-a)*z).unflatten(-1,(-1,2))
    s=torch.zeros_like(c[:,0]) if s is None else s.unflatten(-1,(-1,2))
    y=scan_affine(a.unflatten(-1,(-1,2)),c,s,True,reverse=reverse).flatten(-2)
    return y.to(dtype),y[:,-1].clone()


def paired_scan(z,rho,theta,s=None,diagonal=False,reverse=True):
    dtype=z.dtype
    if dtype in (torch.float16,torch.bfloat16): z,rho,theta=z.float(),rho.float(),theta.float()
    r=rho.unflatten(-1,(-1,2))[...,0]
    if diagonal:
        powers=torch.stack(((theta/math.pi).exp(),(-theta/math.pi).exp()),-1)
        a=r[...,None].pow(powers)
    else:
        a=r[...,None]*torch.stack((theta.cos(),theta.sin()),-1)
    c=((1-rho)*z).unflatten(-1,(-1,2))
    s=torch.zeros_like(c[:,0]) if s is None else s.unflatten(-1,(-1,2))
    y=scan_affine(a,c,s,diagonal,reverse=reverse).flatten(-2)
    return y.to(dtype),y[:,-1].clone()


def temporal(self,z,g,raw_gate,state):
    if self.structure_mode=='native':
        return scalar_scan(z,g,state,self.reverse_scan)
    features=raw_gate.unflatten(-1,(-1,2))
    theta=math.pi*torch.tanh((features[...,0]-features[...,1])*self.angle_gain)
    return paired_scan(z,g,theta,state,self.structure_mode=='anisotropic',self.reverse_scan)


def optimize(model,mode,reverse=True):
    """Only temporal and training slot scans change; no global monkey patching."""
    namespace=dict(ref.structure_forward.__globals__)
    namespace.update(temporal=temporal,scan=lambda z,a,s:scalar_scan(z,a,s,reverse))
    forward=types.FunctionType(ref.structure_forward.__code__,namespace)
    for block in model.blocks:
        block.structure_mode=mode
        block.reverse_scan=reverse
        block.forward=types.MethodType(forward,block)
    return model


def build(mode='native',optimized=True,reverse=True,scale='17m',seed=9301):
    model=ref.build(mode,scale,seed)
    return optimize(model,mode,reverse) if optimized else model
