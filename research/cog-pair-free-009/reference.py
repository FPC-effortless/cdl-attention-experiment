"""Differentiable forward and analytical VJP for the unchanged COG recurrence.

The VJP is a correctness reference, not a memory-efficient training kernel.
It recomputes and retains every pre/post state, using O(B*T*K*V) storage.
"""
from __future__ import annotations

import torch
from torch import Tensor


def validate(k: Tensor, v: Tensor, q: Tensor, beta: Tensor, initial: Tensor):
    if k.ndim != 3 or v.ndim != 3 or q.shape != k.shape:
        raise ValueError('Expected k,q[B,T,K] and v[B,T,V]')
    batch, length, keys = k.shape
    values = v.shape[-1]
    if batch < 1 or keys < 1 or values < 1:
        raise ValueError('Batch/key/value dimensions must be positive')
    if v.shape[:2] != (batch, length) or beta.shape != (batch, length):
        raise ValueError('Mismatched batch/time or gate dimensions')
    if initial.shape != (batch, keys, values):
        raise ValueError('Expected initial[B,K,V]')
    if not k.is_floating_point() or any(x.dtype != k.dtype for x in (v, q, beta, initial)):
        raise ValueError('Floating inputs must share dtype')
    if any(x.device != k.device for x in (v, q, beta, initial)):
        raise ValueError('Inputs must share device')
    return batch, length, keys, values


def serial_forward(k: Tensor, v: Tensor, q: Tensor, beta: Tensor,
                   initial: Tensor) -> tuple[Tensor, Tensor]:
    batch, length, _, values = validate(k, v, q, beta, initial)
    state = initial
    outputs = []
    for t in range(length):
        error = v[:, t] - torch.einsum('bkv,bk->bv', state, k[:, t])
        state = state + k[:, t, :, None] * (beta[:, t, None] * error)[:, None, :]
        outputs.append(torch.einsum('bkv,bk->bv', state, q[:, t]))
    if length == 0:
        return v.new_empty((batch, 0, values)), state
    return torch.stack(outputs, 1), state


@torch.no_grad()
def analytical_vjp(k: Tensor, v: Tensor, q: Tensor, beta: Tensor,
                   initial: Tensor, grad_y: Tensor | None = None,
                   grad_final: Tensor | None = None) -> tuple[Tensor, ...]:
    """Return gradients in (k,v,q,beta,initial) order for arbitrary cotangents.

    No state-transition inverse or division is used. In particular beta=0 and
    beta=1 are supported. This function intentionally supplies no autograd
    Function binding to the experimental CUDA forward.
    """
    batch, length, _, values = validate(k, v, q, beta, initial)
    if grad_y is None:
        grad_y = v.new_zeros((batch, length, values))
    if grad_final is None:
        grad_final = torch.zeros_like(initial)
    if grad_y.shape != (batch, length, values) or grad_final.shape != initial.shape:
        raise ValueError('Incorrect cotangent shape')
    if any(x.dtype != k.dtype or x.device != k.device for x in (grad_y, grad_final)):
        raise ValueError('Cotangents must match input dtype/device')
    states = [initial]
    for t in range(length):
        error = v[:, t] - torch.einsum('bkv,bk->bv', states[-1], k[:, t])
        states.append(states[-1] + k[:, t, :, None] * (beta[:, t, None] * error)[:, None, :])
    grad_k, grad_v, grad_q, grad_beta = [torch.zeros_like(x) for x in (k, v, q, beta)]
    carried = grad_final.clone()
    for t in range(length - 1, -1, -1):
        pre, post = states[t], states[t + 1]
        kt, qt, bt, ht = k[:, t], q[:, t], beta[:, t], grad_y[:, t]
        grad_q[:, t] = torch.einsum('bkv,bv->bk', post, ht)
        total = carried + qt[:, :, None] * ht[:, None, :]
        error = v[:, t] - torch.einsum('bkv,bk->bv', pre, kt)
        projected = torch.einsum('bkv,bk->bv', total, kt)
        action = bt[:, None] * projected
        grad_v[:, t] = action
        grad_beta[:, t] = (projected * error).sum(-1)
        grad_k[:, t] = (bt[:, None] * torch.einsum('bkv,bv->bk', total, error)
                        - torch.einsum('bkv,bv->bk', pre, action))
        carried = total - kt[:, :, None] * action[:, None, :]
    return grad_k, grad_v, grad_q, grad_beta, carried


@torch.no_grad()
def checkpointed_vjp(k: Tensor, v: Tensor, q: Tensor, beta: Tensor,
                     initial: Tensor, grad_y: Tensor | None = None,
                     grad_final: Tensor | None = None, *, chunk: int = 32):
    """Analytical VJP with checkpoint/recomputation, not a CUDA training kernel.

    Retained forward-state storage is O(B*K*V*(ceil(T/chunk)+chunk)). Inputs,
    output cotangents, returned input gradients, the state adjoint and transient
    arithmetic tensors are separate. Diagnostics count actual backing storage
    of checkpoint/recomputed-state tensors, not process or allocator peak RAM.
    Return (gradients_in_k_v_q_beta_initial_order, storage_diagnostics).
    """
    batch, length, _, values = validate(k, v, q, beta, initial)
    if not isinstance(chunk, int) or isinstance(chunk, bool) or chunk < 1:
        raise ValueError('chunk must be a positive integer')
    if grad_y is None:
        grad_y = v.new_zeros((batch, length, values))
    if grad_final is None:
        grad_final = torch.zeros_like(initial)
    if grad_y.shape != (batch, length, values) or grad_final.shape != initial.shape:
        raise ValueError('Incorrect cotangent shape')
    if any(x.dtype != k.dtype or x.device != k.device for x in (grad_y, grad_final)):
        raise ValueError('Cotangents must match input dtype/device')

    def advance(state, event):
        error = v[:, event] - torch.einsum('bkv,bk->bv', state, k[:, event])
        return state + k[:, event, :, None] * (beta[:, event, None] * error)[:, None, :]

    def reverse(pre, post, event, carried):
        kt, qt, bt, ht = k[:, event], q[:, event], beta[:, event], grad_y[:, event]
        dq = torch.einsum('bkv,bv->bk', post, ht)
        total = carried + qt[:, :, None] * ht[:, None, :]
        error = v[:, event] - torch.einsum('bkv,bk->bv', pre, kt)
        projected = torch.einsum('bkv,bk->bv', total, kt)
        dv = bt[:, None] * projected
        db = (projected * error).sum(-1)
        dk = bt[:, None] * torch.einsum('bkv,bv->bk', total, error) - torch.einsum('bkv,bv->bk', pre, dv)
        return dk, dv, dq, db, total - kt[:, :, None] * dv[:, None, :]

    checkpoints = [initial]
    state = initial
    for event in range(length):
        state = advance(state, event)
        if (event + 1) % chunk == 0 and event + 1 < length:
            checkpoints.append(state)
    del state
    checkpoint_count = len(checkpoints)
    grad_k, grad_v, grad_q, grad_beta = [torch.zeros_like(x) for x in (k, v, q, beta)]
    carried = grad_final.clone()
    peak_count, peak_bytes, maximum_recomputed = checkpoint_count, 0, 0

    def backing(tensors):
        unique = {x.untyped_storage().data_ptr(): x.untyped_storage().nbytes() for x in tensors}
        return len(unique), sum(unique.values())

    peak_count, peak_bytes = backing(checkpoints)
    for begin in reversed(range(0, length, chunk)):
        end = min(begin + chunk, length)
        local = [checkpoints[-1]]
        for event in range(begin, end):
            local.append(advance(local[-1], event))
        count, nbytes = backing(checkpoints + local)
        peak_count = max(peak_count, count)
        peak_bytes = max(peak_bytes, nbytes)
        maximum_recomputed = max(maximum_recomputed, len(local)-1)
        for event in range(end-1, begin-1, -1):
            dk, dv, dq, db, carried = reverse(local[event-begin], local[event-begin+1], event, carried)
            grad_k[:, event], grad_v[:, event] = dk, dv
            grad_q[:, event], grad_beta[:, event] = dq, db
        del local
        checkpoints.pop()
    diagnostics = dict(length=length, chunk=chunk, checkpoint_count=checkpoint_count,
                       max_recomputed_new_states=maximum_recomputed,
                       peak_checkpoint_and_recomputed_backing_count=peak_count,
                       peak_checkpoint_and_recomputed_backing_bytes=peak_bytes,
                       full_history_state_tensor_count=length+1,
                       full_history_state_tensor_logical_bytes=(length+1)*initial.numel()*initial.element_size(),
                       input_gradient_logical_bytes=sum(x.numel()*x.element_size()
                                                        for x in (grad_k, grad_v, grad_q, grad_beta)),
                       state_adjoint_logical_bytes=carried.numel()*carried.element_size(),
                       forward_transition_evaluations=2*length,
                       scope='checkpoint/recomputed forward-state backing only; not peak process/allocator memory')
    return (grad_k, grad_v, grad_q, grad_beta, carried), diagnostics
