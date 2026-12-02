"""Several inclusive-causal reads of COG's original delta-rule memory.

The write recurrence is unchanged and shared by every query. This implementation
does not materialize a [batch,time,address,value] sequence of memory matrices.
Its within-chunk query/write coefficients have shape [batch,queries,chunk,chunk].
Queries and keys are supplied by the caller; no normalization or gating is hidden.
"""
from __future__ import annotations

import torch
from torch import Tensor


def delta_multi(
    k: Tensor,
    v: Tensor,
    q: Tensor,
    beta: Tensor,
    state: Tensor,
    chunk: int = 32,
) -> tuple[Tensor, Tensor]:
    """Return every query's read after its current-token write and final state.

    Shapes: k [B,T,N], v [B,T,V], q [B,T,J,N], beta [B,T],
    state [B,N,V]; returned reads [B,T,J,V], state [B,N,V].

    For token t the definition is:
        e_t = beta_t * (v_t - k_t @ M_{t-1})
        M_t = M_{t-1} + k_t[:,None] * e_t[None,:]
        read_{t,j} = q_{t,j} @ M_t

    Chunked evaluation solves e_t = beta_t*(v_t-k_t@M_in
    - sum_{s<t}(k_t dot k_s)*e_s) once for all queries. Consequently
    read_{t,j} = q_{t,j}@M_in + sum_{s<=t}(q_{t,j} dot k_s)*e_s.
    Adding queries cannot affect writes or final-state values.

    No in-place updates, detach, query pooling, or learned parameters occur here.
    An empty time dimension returns an empty read tensor and the input state.
    """
    if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1:
        raise ValueError('chunk must be a positive integer')
    if k.ndim != 3 or v.ndim != 3 or q.ndim != 4 or beta.ndim != 2 or state.ndim != 3:
        raise ValueError('Expected k/v/state rank3, q rank4 and beta rank2')
    batch, time, address = k.shape
    value = v.shape[-1]
    if (v.shape[:2] != (batch,time) or q.shape[:2] != (batch,time)
            or q.shape[-1] != address or q.shape[-2] < 1
            or beta.shape != (batch,time) or state.shape != (batch,address,value)):
        raise ValueError('Incompatible delta-memory shapes')
    if any(t.device != k.device or t.dtype != k.dtype for t in (v,q,beta,state)):
        raise ValueError('All delta-memory inputs must share dtype and device')
    if time == 0:
        return v.new_empty((batch,0,q.shape[-2],value)), state

    outputs = []
    current = state
    for kk,vv,qq,bb in zip(k.split(chunk,1),v.split(chunk,1),q.split(chunk,1),beta.split(chunk,1)):
        bb=bb[...,None]
        # Exactly the source single-query write solve, independent of queries.
        system=(bb*(kk@kk.transpose(-1,-2))).tril(-1)
        rhs=bb*(vv-kk@current)
        correction=torch.linalg.solve_triangular(system,rhs,upper=False,unitriangular=True)
        # Put queries before time so tril masks time x time, not query x time.
        queries=qq.transpose(1,2)
        coefficients=(queries@kk.transpose(-1,-2).unsqueeze(1)).tril()
        read=queries@current.unsqueeze(1)+coefficients@correction.unsqueeze(1)
        outputs.append(read.transpose(1,2))
        current=current+kk.transpose(-1,-2)@correction
    return torch.cat(outputs,1),current


def soft_slot_reads(slot_history: Tensor, addresses: Tensor) -> Tensor:
    """Read inclusive-causal direct-slot states with caller-supplied weights.

    slot_history [B,T,S,V] must contain the correct S_t at each position;
    addresses [B,T,J,S] typically comes from a per-token softmax. Returned
    payloads have shape [B,T,J,V]. This operation changes no persistent state.
    A learned projection from V=8 to the comparison width belongs to the caller.
    """
    if slot_history.ndim != 4 or addresses.ndim != 4:
        raise ValueError('Expected rank4 slot histories and addresses')
    if (slot_history.shape[:2] != addresses.shape[:2]
            or slot_history.shape[-2] != addresses.shape[-1]):
        raise ValueError('Incompatible slot-read shapes')
    if slot_history.device != addresses.device or slot_history.dtype != addresses.dtype:
        raise ValueError('Slot history and addresses must share dtype and device')
    return addresses@slot_history
