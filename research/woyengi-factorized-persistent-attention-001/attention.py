"""Woyengi Factorized Address-Content Persistent Attention (FACPA).

Reference implementation for mathematical/causal validation, not an optimized kernel.
The caller supplies the layer input; position encoding and residual/FFN policy remain
the enclosing model's responsibility.
"""
from __future__ import annotations
import math
from typing import Optional
import torch
from torch import Tensor, nn


class FactorizedPersistentAttention(nn.Module):
    """Local causal attention plus a bounded, factorized persistent slot memory."""

    def __init__(self, d_model: int, heads: int, n_entity: int = 16,
                 n_relation: int = 16, d_address: Optional[int] = None,
                 d_value: Optional[int] = None, window: int = 128) -> None:
        super().__init__()
        if d_model < 1 or heads < 1 or d_model % heads:
            raise ValueError("d_model must be positive and divisible by heads")
        if n_entity < 1 or n_relation < 1 or window < 1:
            raise ValueError("address cardinalities and window must be positive")
        self.d_model, self.heads = d_model, heads
        self.d_head = d_model // heads
        self.n_entity, self.n_relation = n_entity, n_relation
        self.n_slots = n_entity * n_relation
        self.d_address = d_address or self.d_head
        self.d_value = d_value or d_model
        self.window = window

        self.q_local = nn.Linear(d_model, d_model, bias=False)
        self.k_local = nn.Linear(d_model, d_model, bias=False)
        self.v_local = nn.Linear(d_model, d_model, bias=False)
        self.local_out = nn.Linear(d_model, d_model, bias=False)
        # Learned relative-distance bias makes the local causal path order-sensitive.
        self.relative_bias = nn.Parameter(torch.zeros(heads, window))

        self.q_entity = nn.Linear(d_model, self.d_address, bias=False)
        self.q_relation = nn.Linear(d_model, self.d_address, bias=False)
        self.q_content = nn.Linear(d_model, self.d_address, bias=False)
        self.entity_keys = nn.Parameter(torch.empty(n_entity, self.d_address))
        self.relation_keys = nn.Parameter(torch.empty(n_relation, self.d_address))
        self.content_keys = nn.Parameter(torch.empty(self.n_slots, self.d_address))
        self.initial_values = nn.Parameter(torch.zeros(self.n_slots, self.d_value))
        self.write_value = nn.Linear(d_model, self.d_value, bias=False)
        self.write_gate = nn.Linear(d_model, 1)
        self.route_gate = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))
        self.memory_out = nn.Linear(self.d_value, d_model, bias=False)
        self.combine_gate = nn.Linear(2 * d_model, d_model)

        nn.init.normal_(self.entity_keys, std=self.d_address ** -0.5)
        nn.init.normal_(self.relation_keys, std=self.d_address ** -0.5)
        nn.init.normal_(self.content_keys, std=self.d_address ** -0.5)

    @staticmethod
    def _normalized_entropy(p: Tensor) -> Tensor:
        eps = torch.finfo(p.dtype).tiny
        h = -(p * p.clamp_min(eps).log()).sum(dim=-1)
        return h / math.log(max(p.shape[-1], 2))

    def _routes(self, x_t: Tensor):
        scale = self.d_address ** -0.5
        pe = torch.softmax(self.q_entity(x_t) @ self.entity_keys.T * scale, dim=-1)
        pr = torch.softmax(self.q_relation(x_t) @ self.relation_keys.T * scale, dim=-1)
        p_addr = (pe.unsqueeze(-1) * pr.unsqueeze(-2)).flatten(1)
        qc = self.q_content(x_t)
        p_cont = torch.softmax(qc @ self.content_keys.T * scale, dim=-1)
        features = torch.stack((p_addr.amax(-1), self._normalized_entropy(p_addr),
                               p_cont.amax(-1), self._normalized_entropy(p_cont)), dim=-1)
        confidence = torch.sigmoid(self.route_gate(features))
        p_mix = confidence * p_addr + (1.0 - confidence) * p_cont
        return p_addr, p_cont, confidence, p_mix

    @staticmethod
    def _commit(memory: Tensor, p_addr: Tensor, eta: Tensor, target: Tensor) -> Tensor:
        """Apply the address-only convex write; eta has shape [batch, 1]."""
        alpha = eta.unsqueeze(-1) * p_addr.unsqueeze(-1)
        return memory + alpha * (target.unsqueeze(1) - memory)

    def forward(self, x: Tensor, state: Optional[dict[str, Tensor]] = None):
        if x.ndim != 3 or x.shape[1] < 1 or x.shape[2] != self.d_model:
            raise ValueError("x must have shape [batch, nonempty_time, d_model]")
        batch, steps, _ = x.shape
        device, dtype = x.device, x.dtype
        if state is None:
            memory = self.initial_values.unsqueeze(0).expand(batch, -1, -1)
            local_k = torch.empty(batch, self.heads, 0, self.d_head, device=device, dtype=dtype)
            local_v = torch.empty_like(local_k)
        else:
            memory, local_k, local_v = state["memory"], state["local_k"], state["local_v"]
            if memory.shape != (batch, self.n_slots, self.d_value):
                raise ValueError("persistent memory shape does not match this layer")
            if local_k.shape[:2] != (batch, self.heads) or local_v.shape != local_k.shape:
                raise ValueError("local KV state shape does not match this layer")
            if local_k.shape[2] > self.window - 1:
                raise ValueError("local cache exceeds the configured past-token window")

        outputs = []
        for t in range(steps):
            x_t = x[:, t, :]
            q = self.q_local(x_t).view(batch, self.heads, self.d_head)
            k = self.k_local(x_t).view(batch, self.heads, self.d_head)
            v = self.v_local(x_t).view(batch, self.heads, self.d_head)

            # Include current token, but no future token, in local attention.
            keys = torch.cat((local_k, k.unsqueeze(2)), dim=2)
            values = torch.cat((local_v, v.unsqueeze(2)), dim=2)
            score_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            scores = torch.einsum("bhd,bhld->bhl", q.to(score_dtype), keys.to(score_dtype))
            scores = scores * (self.d_head ** -0.5)
            distances = torch.arange(keys.shape[2] - 1, -1, -1, device=device)
            bias = self.relative_bias[:, distances].unsqueeze(0).to(score_dtype)
            scores = scores + bias
            weights = torch.softmax(scores, dim=-1).to(values.dtype)
            local = torch.einsum("bhl,bhld->bhd", weights, values)
            local = self.local_out(local.reshape(batch, self.d_model))

            # Read M_(t-1); commit the current token only after its read.
            p_addr, _p_cont, _confidence, p_mix = self._routes(x_t)
            recalled = torch.bmm(p_mix.unsqueeze(1), memory).squeeze(1)
            recalled = self.memory_out(recalled)
            gate = torch.sigmoid(self.combine_gate(torch.cat((local, recalled), dim=-1)))
            outputs.append(gate * local + (1.0 - gate) * recalled)

            # Addressing controls writes; content fallback cannot redirect writes.
            eta = torch.sigmoid(self.write_gate(x_t))
            target = self.write_value(x_t)
            memory = self._commit(memory, p_addr, eta, target)

            # Keep at most W-1 past tokens; the current token made the attended
            # window length W. Special-case W=1 because -0 would retain all keys.
            if self.window == 1:
                local_k, local_v = keys[:, :, :0, :], values[:, :, :0, :]
            else:
                local_k = keys[:, :, -(self.window - 1) :, :]
                local_v = values[:, :, -(self.window - 1) :, :]

        return torch.stack(outputs, dim=1), {
            "memory": memory, "local_k": local_k, "local_v": local_v
        }
