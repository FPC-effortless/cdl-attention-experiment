"""Experimental inference-only Triton implementation of the exact COG update.

Not GPU-validated in this preparation environment. No CUDA backward is exposed.
The kernel uses independent value tiles and serial event updates within each
program. It forms no [time,time] matrix and never materializes a state history.
"""
from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

try:
    from .reference import validate
except ImportError:
    from reference import validate


if triton is not None:
    @triton.jit
    def _delta_forward(K, V, Q, Beta, Initial, Y, Final,
                       LENGTH: tl.constexpr, KEYS: tl.constexpr,
                       VALUES: tl.constexpr, BLOCK_K: tl.constexpr,
                       BLOCK_V: tl.constexpr):
        batch = tl.program_id(0)
        value_block = tl.program_id(1)
        keys = tl.arange(0, BLOCK_K)
        values = value_block * BLOCK_V + tl.arange(0, BLOCK_V)
        valid_k = keys < KEYS
        valid_v = values < VALUES
        state_offsets = batch * KEYS * VALUES + keys[:, None] * VALUES + values[None, :]
        state = tl.load(Initial + state_offsets,
                        mask=valid_k[:, None] & valid_v[None, :], other=0).to(tl.float32)
        # Loop-carried state is the only inter-event dependency. This loop is
        # deliberately not static_range: fully unrolling long T is not needed.
        for event in tl.range(0, LENGTH, num_stages=1):
            key_offsets = (batch * LENGTH + event) * KEYS + keys
            value_offsets = (batch * LENGTH + event) * VALUES + values
            key = tl.load(K + key_offsets, mask=valid_k, other=0).to(tl.float32)
            query = tl.load(Q + key_offsets, mask=valid_k, other=0).to(tl.float32)
            value = tl.load(V + value_offsets, mask=valid_v, other=0).to(tl.float32)
            gate = tl.load(Beta + batch * LENGTH + event).to(tl.float32)
            prediction = tl.sum(key[:, None] * state, axis=0)
            residual = gate * (value - prediction)
            state = state + key[:, None] * residual[None, :]
            output = tl.sum(query[:, None] * state, axis=0)
            tl.store(Y + value_offsets, output, mask=valid_v)
        tl.store(Final + state_offsets, state,
                 mask=valid_k[:, None] & valid_v[None, :])
else:
    _delta_forward = None


def fused_forward(k: Tensor, v: Tensor, q: Tensor, beta: Tensor,
                  initial: Tensor, *, value_tile: int = 16,
                  num_warps: int = 4) -> tuple[Tensor, Tensor]:
    """CUDA float32 inference, with contiguous inputs and a separate final state.

    Run under torch.no_grad() or torch.inference_mode(). All inputs are read-only.
    No normalization, clipping, learned routing or hidden projection is added.
    Compilation is lazy and must be excluded from any steady-state timing.
    """
    batch, length, keys, values = validate(k, v, q, beta, initial)
    if torch.is_grad_enabled():
        raise RuntimeError('Inference-only candidate requires no_grad or inference_mode; CUDA backward is unavailable')
    if k.device.type != 'cuda':
        raise RuntimeError('CUDA is required; no CPU fallback')
    if k.dtype != torch.float32:
        raise ValueError('Candidate supports float32 only')
    if not all(x.is_contiguous() for x in (k, v, q, beta, initial)):
        raise ValueError('Contiguous inputs required; layout copies are not hidden in this operator')
    if triton is None:
        raise RuntimeError('Triton is not installed')
    if value_tile not in (8, 16, 32, 64) or num_warps not in (4, 8):
        raise ValueError('Unsupported launch geometry')
    block_k = triton.next_power_of_2(keys)
    if block_k * value_tile > 4096:
        raise ValueError('Candidate register-tile budget exceeded; use a smaller value tile')
    output = torch.empty_like(v)
    final = torch.empty_like(initial)
    if length == 0:
        final.copy_(initial)
        return output, final
    with torch.cuda.device(k.device):
        _delta_forward[(batch, triton.cdiv(values, value_tile))](
            k, v, q, beta, initial, output, final,
            LENGTH=length, KEYS=keys, VALUES=values,
            BLOCK_K=block_k, BLOCK_V=value_tile,
            num_warps=num_warps, enable_fp_fusion=False)
    return output, final
