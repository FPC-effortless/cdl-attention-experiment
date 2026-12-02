"""Release unused backing storage retained by native COG terminal state views.

This changes tensor ownership/layout, not state values or the recurrent update.
Use at the serving state handoff and discard the superseded state reference.
It does not remove slot padding, detach autograd, truncate history, quantize,
or promise whole-process peak-memory reduction. Cloning temporarily needs both
old and new allocations; other live references can keep old storage alive.
"""
from __future__ import annotations

import torch


def compact_state(state):
    """Recursively compact oversized strided tensor storages in COG state.

    Standard lists and tuples retain their structure. Already tight tensors
    are returned unchanged. Repeated references to the same Tensor object are
    memoized, but distinct overlapping views need not retain alias relations.
    Native COG's carried tensors do not require those alias relations.

    Clones are contiguous and preserve tensor values, dtype, device and the
    autograd connection. With gradients enabled, upstream autograd may itself
    retain storage; this routine is not a BPTT activation-memory optimization.
    """
    memo = {}

    def compact(value):
        if isinstance(value, torch.Tensor):
            if value.layout != torch.strided:
                raise TypeError('compact_state supports strided COG state tensors only')
            identity = id(value)
            if identity not in memo:
                logical_bytes = value.numel() * value.element_size()
                if value.untyped_storage().nbytes() > logical_bytes:
                    memo[identity] = value.clone(memory_format=torch.contiguous_format)
                else:
                    memo[identity] = value
            return memo[identity]
        if isinstance(value, list):
            return [compact(part) for part in value]
        if isinstance(value, tuple):
            return tuple(compact(part) for part in value)
        return value

    return compact(state)
