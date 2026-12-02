"""Exact alternatives to native COG delta prefill, with no token-pair scores.

These are transparent PyTorch references, not optimized production kernels.
No parameters, learned routes, state dimensions or update semantics are changed.
"""
from __future__ import annotations

import torch
from torch import Tensor


def _validate(k: Tensor, v: Tensor, q: Tensor, beta: Tensor, state: Tensor):
    if k.ndim != 3 or v.ndim != 3 or q.shape != k.shape:
        raise ValueError('Expected k,q[B,T,K] and v[B,T,V]')
    batch, length, keys = k.shape
    if v.shape[:2] != (batch,length) or beta.shape != (batch,length):
        raise ValueError('Batch/time or beta dimensions differ')
    if state.shape != (batch,keys,v.shape[-1]):
        raise ValueError('Expected state[B,K,V]')
    if not k.is_floating_point() or any(x.dtype != k.dtype for x in (v,q,beta,state)):
        raise ValueError('Floating inputs must share dtype')
    if any(x.device != k.device for x in (v,q,beta,state)):
        raise ValueError('Inputs must share device')
    return batch,length,keys,v.shape[-1]


def serial_delta(k: Tensor, v: Tensor, q: Tensor, beta: Tensor,
                 state: Tensor) -> tuple[Tensor, Tensor]:
    """Direct state recurrence, reading after the current event's write.

    s_t = s_(t-1) + beta_t k_t [v_t - k_t^T s_(t-1)]^T
    y_t = q_t^T s_t

    Forward arithmetic is O(B*T*K*V); carried state is O(B*K*V).
    Returning all outputs costs O(B*T*V). Autograd still retains a history.
    This serial Python implementation has O(T) dependent update steps.
    """
    batch,length,_,values = _validate(k,v,q,beta,state)
    if length == 0:
        return v.new_empty((batch,0,values)),state
    outputs=[]
    for t in range(length):
        key=k[:,t]
        old=(key.unsqueeze(-2) @ state).squeeze(-2)
        residual=beta[:,t,None]*(v[:,t]-old)
        state=state+key.unsqueeze(-1)*residual.unsqueeze(-2)
        outputs.append((q[:,t].unsqueeze(-2) @ state).squeeze(-2))
    return torch.stack(outputs,dim=1),state


def affine_prefix_delta(k: Tensor, v: Tensor, q: Tensor, beta: Tensor,
                        state: Tensor, chunk: int=32) -> tuple[Tensor,Tensor]:
    """Hillis-Steele scan over *feature-space* affine maps, chunked causally.

    A_t = I - beta_t k_t k_t^T, B_t = beta_t k_t v_t^T.
    Compose later map (A2,B2) after earlier (A1,B1) as
        (A2@A1, B2 + A2@B1).
    No [time,time] score/Gram matrix is formed. The map matrices are [K,K].
    Scan products densify: work is O(B*T*log(C)*(K^3+K^2*V)), not the cheap
    rank-one serial cost. No-gradient workspace is O(B*C*(K^2+K*V)), excluding
    returned outputs; autograd can retain O(B*T*log(C)*(K^2+K*V)).
    Consequently pair-free does NOT imply faster or more memory efficient.
    """
    batch,length,keys,values = _validate(k,v,q,beta,state)
    if not isinstance(chunk,int) or chunk < 1:
        raise ValueError('chunk must be a positive integer')
    if length == 0:
        return v.new_empty((batch,0,values)),state
    eye=torch.eye(keys,dtype=k.dtype,device=k.device)
    outputs=[]
    for begin in range(0,length,chunk):
        kk,vv,qq,bb=(x[:,begin:begin+chunk] for x in (k,v,q,beta))
        a=eye-bb[...,None,None]*kk.unsqueeze(-1)*kk.unsqueeze(-2)
        b=bb[...,None,None]*kk.unsqueeze(-1)*vv.unsqueeze(-2)
        offset=1
        while offset < kk.shape[1]:
            # All right-hand expressions use the previous scan level.
            next_a=a[:,offset:] @ a[:,:-offset]
            next_b=b[:,offset:]+a[:,offset:] @ b[:,:-offset]
            a=torch.cat((a[:,:offset],next_a),dim=1)
            b=torch.cat((b[:,:offset],next_b),dim=1)
            offset *= 2
        states=a @ state[:,None]+b
        outputs.append((qq.unsqueeze(-2) @ states).squeeze(-2))
        state=states[:,-1]
    return torch.cat(outputs,dim=1),state


def indexed_decode_(write: Tensor, read: Tensor, beta: Tensor,
                    value: Tensor, state: Tensor) -> tuple[Tensor,Tensor]:
    """Inference-only one-hot special case: one write and one read per stream.

    Does not clone/scan the full table. Supplied integer routes have no gradient.
    Selection/normalization/routing computation is outside this primitive.
    beta=0 implements skip. Caller validates route ranges and gate bounds.
    """
    if torch.is_grad_enabled():
        raise RuntimeError('Indexed in-place decode requires no_grad/inference_mode')
    if (write.ndim != 1 or read.shape != write.shape or beta.shape != write.shape
            or value.ndim != 2 or state.ndim != 3 or value.shape != (len(write),state.shape[-1])):
        raise ValueError('Expected write/read/beta[B], value[B,V], state[B,K,V]')
    if write.dtype != torch.int64 or read.dtype != torch.int64:
        raise ValueError('Routes must be int64')
    rows=torch.arange(len(write),device=state.device)
    old=state[rows,write]
    state[rows,write]=(1-beta[:,None])*old+beta[:,None]*value
    return state[rows,read],state
