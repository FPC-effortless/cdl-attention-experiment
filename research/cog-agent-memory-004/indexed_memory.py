"""Fixed-route indexed COG memory reference; this is not a trained model.

Only an addressed row is updated. Reads gather addressed rows directly, without
query/key similarity, a token-pair matrix, or a softmax over memory locations.
Routing and event extraction are supplied integer inputs and have no gradients.
"""
from __future__ import annotations

import torch
from torch import Tensor


def _validate(write: Tensor, read: Tensor, beta: Tensor,
              value: Tensor, initial: Tensor) -> tuple[int, int, int, int, int]:
    if initial.ndim != 3 or write.ndim != 2 or read.ndim != 3:
        raise ValueError('Expected initial[B,S,D], write[B,T], read[B,T,R]')
    batch, slots, width = initial.shape
    if batch < 1 or slots < 1 or width < 1:
        raise ValueError('Batch, slots and payload width must be positive')
    if write.shape[0] != batch or read.shape[:2] != write.shape:
        raise ValueError('Address batch/time dimensions differ')
    time, queries = write.shape[1], read.shape[2]
    if queries < 1 or beta.shape != write.shape or value.shape != (batch, time, width):
        raise ValueError('Expected beta[B,T], value[B,T,D], and R >= 1')
    if write.dtype != torch.int64 or read.dtype != torch.int64:
        raise ValueError('Addresses must use int64')
    if not initial.is_floating_point() or any(x.dtype != initial.dtype for x in (beta, value)):
        raise ValueError('Memory, beta and values must share a floating dtype')
    if any(x.device != initial.device for x in (write, read, beta, value)):
        raise ValueError('All inputs must share a device')
    if bool(((write < -1) | (write >= slots)).any()):
        raise ValueError('Write address must be -1 (skip) or a valid slot')
    if bool(((read < 0) | (read >= slots)).any()):
        raise ValueError('Read address must name a valid slot')
    if bool((~torch.isfinite(beta) | (beta < 0) | (beta > 1)).any()):
        raise ValueError('Beta must be finite and in [0,1]')
    if batch * slots * (time + 1) >= torch.iinfo(torch.int64).max:
        raise ValueError('Composite address/time index would overflow int64')
    return batch, time, queries, slots, width


def serial_indexed_memory(write: Tensor, read: Tensor, beta: Tensor,
                          value: Tensor, initial: Tensor) -> tuple[Tensor, Tensor]:
    """Serial mathematical oracle. Reads include the current token's write.

    M[a_t] <- (1-beta_t) M[a_t] + beta_t value_t; other rows are unchanged.
    Python row lists avoid cloning the entire memory at each update. This is a
    correctness oracle, not a production decoder or a performance benchmark.
    """
    batch, time, queries, slots, width = _validate(write, read, beta, value, initial)
    if time == 0:
        return value.new_empty((batch, 0, queries, width)), initial
    rows = [[initial[b, s] for s in range(slots)] for b in range(batch)]
    outputs = []
    for t in range(time):
        token_reads = []
        for b in range(batch):
            address = int(write[b, t])
            if address >= 0:
                rows[b][address] = ((1 - beta[b, t]) * rows[b][address]
                                    + beta[b, t] * value[b, t])
            token_reads.append(torch.stack([rows[b][int(read[b, t, r])]
                                            for r in range(queries)]))
        outputs.append(torch.stack(token_reads))
    final = torch.stack([torch.stack(row) for row in rows])
    return torch.stack(outputs, dim=1), final


def decode_indexed_memory_(write: Tensor, read: Tensor, beta: Tensor,
                           value: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
    """Inference-only one-token gather/scatter, mutating the supplied state.

    Inputs omit the time dimension: write[B], read[B,R], beta[B], value[B,D].
    Call under torch.no_grad() or inference_mode(). Ownership is the caller's
    responsibility: fork/copy the state explicitly before branching a session.
    No full table clone is performed here; only selected write rows are changed.
    """
    if torch.is_grad_enabled():
        raise RuntimeError('In-place decode requires torch.no_grad() or inference_mode()')
    if write.ndim != 1 or read.ndim != 2 or beta.ndim != 1 or value.ndim != 2:
        raise ValueError('Expected write[B], read[B,R], beta[B], value[B,D]')
    batch, _, _, _, _ = _validate(write[:, None], read[:, None], beta[:, None],
                                  value[:, None], state)
    active = (write >= 0).nonzero(as_tuple=True)[0]
    if active.numel():
        address = write[active]
        updated = ((1 - beta[active, None]) * state[active, address]
                   + beta[active, None] * value[active])
        state[active, address] = updated
    result = state[torch.arange(batch, device=state.device)[:, None], read]
    return result, state


def scan_indexed_memory(write: Tensor, read: Tensor, beta: Tensor,
                        value: Tensor, initial: Tensor) -> tuple[Tensor, Tensor]:
    """Prefill via address-grouped affine scan and indexed lookup.

    All routes are supplied before this call. W is the number of actual write
    events over B sequences. The prototype uses comparison sorting and a
    Hillis-Steele segmented scan: O(W log(W) D + B T R log(W)) work, plus sorting,
    O(B T R D) output formation and O(B S D) final-state allocation. Autograd can
    retain O(W log(W) D) scan intermediates.
    It never builds a token-pair matrix or a [B,T,S,D] memory-state history.

    Routing conditioned on this same memory's newly read contents cannot simply
    be precomputed for an entire sequence; such a controller needs causal
    scheduling. This operator does not solve learned routing or that dependency.
    """
    batch, time, queries, slots, width = _validate(write, read, beta, value, initial)
    if time == 0:
        return value.new_empty((batch, 0, queries, width)), initial
    memory = initial.reshape(batch * slots, width)
    read_group = (torch.arange(batch, device=initial.device)[:, None, None] * slots
                  + read).reshape(-1)
    initial_reads = memory[read_group]
    event_positions = (write.reshape(-1) >= 0).nonzero(as_tuple=True)[0]
    if event_positions.numel() == 0:
        return initial_reads.reshape(batch, time, queries, width), initial

    event_group = (event_positions.div(time, rounding_mode='floor') * slots
                   + write.reshape(-1)[event_positions])
    event_time = event_positions.remainder(time) + 1
    event_code = event_group * (time + 1) + event_time
    order = event_code.argsort()
    event_code, event_group = event_code[order], event_group[order]
    positions = event_positions[order]
    strength = beta.reshape(-1)[positions]
    affine_a = 1 - strength
    affine_b = strength[:, None] * value.reshape(batch * time, width)[positions]

    # For chronological affine maps within a slot, composition is
    # (a2,b2) o (a1,b1) = (a2*a1, b2+a2*b1).
    offset = 1
    while offset < positions.numel():
        same_slot = event_group[offset:] == event_group[:-offset]
        next_a = torch.where(same_slot,
                             affine_a[offset:] * affine_a[:-offset],
                             affine_a[offset:])
        next_b = torch.where(same_slot[:, None],
                             affine_b[offset:] + affine_a[offset:, None] * affine_b[:-offset],
                             affine_b[offset:])
        affine_a = torch.cat((affine_a[:offset], next_a))
        affine_b = torch.cat((affine_b[:offset], next_b))
        offset *= 2
    after_write = affine_a[:, None] * memory[event_group] + affine_b

    query_time = torch.arange(1, time + 1, device=initial.device)[None, :, None]
    query_time = query_time.expand(batch, time, queries).reshape(-1)
    query_code = read_group * (time + 1) + query_time
    predecessor = torch.searchsorted(event_code, query_code, right=True) - 1
    safe_predecessor = predecessor.clamp_min(0)
    has_write = (predecessor >= 0) & (event_group[safe_predecessor] == read_group)
    result = torch.where(has_write[:, None], after_write[safe_predecessor], initial_reads)

    last_for_slot = torch.cat((event_group[:-1] != event_group[1:],
                               torch.ones(1, dtype=torch.bool, device=initial.device)))
    final = memory.index_copy(0, event_group[last_for_slot], after_write[last_for_slot])
    return result.reshape(batch, time, queries, width), final.reshape(batch, slots, width)
