"""Offline, source-faithful payload transport diagnostics for frozen COG-021.

No model parameters, checkpoint bytes, or deployed state are changed here.
Trace tensors are diagnostic history, not a proposed inference cache.  The
coefficient decomposition is exact in real arithmetic conditional on observed
keys, gates, payloads, and native reads.  In particular, coefficients are signed
transport weights, not support probabilities or total causal derivatives.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import torch
from torch import Tensor
from torch.nn import functional as F


def _canonical_betas(betas: Tensor, keys: Tensor) -> Tensor:
    if betas.ndim == 3 and betas.shape[-1] == 1:
        betas = betas.squeeze(-1)
    if betas.shape != keys.shape[:2]:
        raise ValueError("betas must have shape [B,T] or [B,T,1]")
    return betas


def _validate_transfer_inputs(keys, payloads, betas, reads, initial_memory):
    if keys.ndim != 3 or payloads.ndim != 3 or reads.ndim != 3:
        raise ValueError("keys, payloads, and reads must be three-dimensional")
    if keys.shape[:2] != payloads.shape[:2]:
        raise ValueError("keys and payloads need matching [B,T] dimensions")
    if reads.shape[0] != keys.shape[0] or reads.shape[-1] != keys.shape[-1]:
        raise ValueError("reads must have shape [B,R,K]")
    expected = (keys.shape[0], keys.shape[-1], payloads.shape[-1])
    if initial_memory is not None and initial_memory.shape != expected:
        raise ValueError("initial_memory must have shape [B,K,V]")
    tensors = [keys, payloads, betas, reads]
    if initial_memory is not None:
        tensors.append(initial_memory)
    if any(not x.is_floating_point() for x in tensors):
        raise ValueError("all transfer inputs must be floating-point tensors")
    if any(x.device != keys.device for x in tensors):
        raise ValueError("all transfer inputs must be on the same device")
    if any(not torch.isfinite(x).all() for x in tensors):
        raise ValueError("all transfer inputs must be finite")


@torch.no_grad()
def exact_transfer(
    keys: Tensor,
    payloads: Tensor,
    betas: Tensor,
    reads: Tensor,
    initial_memory: Optional[Tensor] = None,
    *,
    dtype: torch.dtype = torch.float64,
) -> Dict[str, Tensor]:
    """Reconstruct native messages with backward payload coefficients.

    For ``M_i=(I-beta_i k_i k_i^T) M_(i-1)+beta_i k_i v_i^T``,
    return each ``c_i=beta_i r^T A_T ... A_(i+1) k_i``.  The coefficient
    is recorded *before* applying ``A_i`` to the backward read.  A nonzero
    initial memory is propagated through all writes, including the query.
    FP64 accumulation evaluates the algebra on captured forward values; it
    does not imply that the original FP32 computation had zero rounding error.
    """
    _validate_transfer_inputs(keys, payloads, betas, reads, initial_memory)
    beta = _canonical_betas(betas, keys).to(dtype=dtype)
    key = keys.to(dtype=dtype)
    value = payloads.to(dtype=dtype)
    adjoint = reads.to(dtype=dtype).clone()
    coeff = key.new_empty(key.shape[0], reads.shape[1], key.shape[1])
    for i in range(key.shape[1] - 1, -1, -1):
        c = beta[:, i, None] * (adjoint * key[:, i, None, :]).sum(-1)
        coeff[:, :, i] = c
        adjoint = adjoint - c[..., None] * key[:, i, None, :]
    if initial_memory is None:
        initial = value.new_zeros(key.shape[0], reads.shape[1], value.shape[-1])
    else:
        initial = torch.einsum("brk,bkv->brv", adjoint, initial_memory.to(dtype=dtype))
    reconstruction = initial + torch.einsum("brt,btv->brv", coeff, value)
    return {
        "coeff": coeff,
        "initial_contribution": initial,
        "reconstruction": reconstruction,
        "propagated_initial_reads": adjoint,
    }


@torch.no_grad()
def residual_reconstruction(
    keys: Tensor,
    betas: Tensor,
    residuals: Tensor,
    reads: Tensor,
    initial_memory: Optional[Tensor] = None,
    *,
    dtype: torch.dtype = torch.float64,
) -> Dict[str, Tensor]:
    """Independent telescoping sum of actual write residuals.

    Given observed ``e_i=v_i-M_(i-1)^T k_i``, use
    ``r^T M_T=r^T M_0 + sum_i beta_i (r^T k_i) e_i^T``.
    These residual coefficients do not propagate later erasures: the observed
    residuals already depend on preceding writes.  They are consequently a
    reconstruction check, not a substitute for original-payload attribution.
    """
    _validate_transfer_inputs(keys, residuals, betas, reads, initial_memory)
    beta = _canonical_betas(betas, keys).to(dtype=dtype)
    read, key, error = (x.to(dtype=dtype) for x in (reads, keys, residuals))
    coeff = torch.einsum("brk,btk->brt", read, key) * beta[:, None, :]
    if initial_memory is None:
        initial = error.new_zeros(key.shape[0], read.shape[1], error.shape[-1])
    else:
        initial = torch.einsum("brk,bkv->brv", read, initial_memory.to(dtype=dtype))
    return {
        "coeff": coeff,
        "initial_contribution": initial,
        "reconstruction": initial + torch.einsum("brt,btv->brv", coeff, error),
    }


@torch.no_grad()
def decode_messages(model, trace: Mapping[str, Tensor], messages: Tensor) -> Dict[str, Tensor]:
    """Pass substituted messages through the unchanged native COG decoder.

    Query, query-updated recurrent state, combine gate, residual/FF path,
    normalization, and output heads remain fixed.  Oracle substitutions must
    be labeled by the caller; this function itself receives no gold labels.
    """
    if messages.shape != trace["native_message"].shape:
        raise ValueError("messages must match the native [B,2,V] shape")
    if messages.dtype != trace["query"].dtype or messages.device != trace["query"].device:
        raise ValueError("messages must have the native forward dtype/device")
    block = model.block
    recurrent = trace["updated_recurrent"]
    c = trace["u"] + recurrent
    x = trace["query"] + block.out(
        recurrent + block.combine(c).sigmoid() * block.direct(messages.flatten(-2))
    )
    hidden = x + block.ff(block.norm2(x))
    features = model.norm(hidden)
    return {
        "value_logits": model.read(features).reshape(-1, 2, block.vd),
        "aggregate_logits": model.agg(features),
        "features": features,
        "hidden": hidden,
    }


def _observed_step(block, h: Tensor, state: Mapping[str, Tensor]):
    """Call the original step; observe its actual payload and gate projections."""
    captured = {}

    def capture(name):
        def hook(_module, _inputs, output):
            captured[name] = output
        return hook

    handles = [
        block.payload.register_forward_hook(capture("payload")),
        block.write.register_forward_hook(capture("write")),
    ]
    try:
        updated, u, key = block.step(h, state)
    finally:
        for handle in handles:
            handle.remove()
    if set(captured) != {"payload", "write"}:
        raise RuntimeError("the traced block did not invoke the original write projections")
    value, beta = captured["payload"].tanh(), captured["write"].sigmoid()
    error = value - torch.einsum("bk,bkv->bv", key, state["matrix"])
    delta = updated["matrix"] - state["matrix"]
    return updated, u, key, value, beta, error, delta


@torch.no_grad()
def trace_model(
    model,
    k: Tensor,
    v: Tensor,
    q: Tensor,
    state: Optional[Mapping[str, Tensor]] = None,
) -> Dict[str, Tensor]:
    """Capture all observed prefix writes and the final query write.

    Optional ``state`` is a prefix state from earlier records, enabling
    continuation parity and nonzero-initial-memory checks.  Support scores
    then cover only the records supplied in this call.  The input state is
    never mutated.  All history retained here is for offline diagnostics.
    """
    if getattr(model, "family", None) != "cog":
        raise ValueError("trace_model is restricted to the frozen COG family")
    block = model.block
    h = model._records(k, v)
    current = block.initial(h) if state is None else dict(state)
    if set(current) != {"matrix", "recurrent"}:
        raise ValueError("expected the original COG matrix/recurrent state")
    initial_memory = current["matrix"].clone()
    initial_recurrent = current["recurrent"].clone()
    observed = []
    for i in range(h.shape[1]):
        result = _observed_step(block, h[:, i], current)
        current = result[0]
        observed.append(result[2:])
    prefix_memory, prefix_recurrent = current["matrix"], current["recurrent"]
    query = model.encode_query(q)
    result = _observed_step(block, query, current)
    updated, u = result[:2]
    observed.append(result[2:])
    keys, payloads, betas, residuals, write_deltas = (
        torch.stack([row[i] for row in observed], dim=1) for i in range(5)
    )
    reads = F.normalize(block.readaddr(u).reshape(-1, 2, block.kd), dim=-1)
    native = torch.einsum("brk,bkv->brv", reads, updated["matrix"])
    before = torch.einsum("brk,bkv->brv", reads, prefix_memory)
    gamma = betas[:, -1, :] * torch.einsum("brk,bk->br", reads, keys[:, -1])
    prefix_at_query = torch.einsum("bk,bkv->bv", keys[:, -1], prefix_memory)
    insertion = gamma[..., None] * payloads[:, -1, None, :]
    erasure = -gamma[..., None] * prefix_at_query[:, None, :]
    trace = {
        "keys": keys,
        "payloads": payloads,
        "betas": betas,
        "residuals": residuals,
        "write_deltas": write_deltas,
        "reads": reads,
        "initial_memory": initial_memory,
        "initial_recurrent": initial_recurrent,
        "prefix_memory": prefix_memory,
        "prefix_recurrent": prefix_recurrent,
        "final_memory": updated["matrix"],
        "updated_recurrent": updated["recurrent"],
        "query": query,
        "u": u,
        "native_message": native,
        "before_query_message": before,
        "query_insertion": insertion,
        "query_erasure": erasure,
        "query_effect": insertion + erasure,
        "measured_query_effect": native - before,
        "query_effect_from_residual": gamma[..., None] * residuals[:, -1, None, :],
        "support_scores": 10 * torch.einsum("brd,bnd->brn", reads, keys[:, :-1]),
    }
    trace.update(decode_messages(model, trace, native))
    return trace
