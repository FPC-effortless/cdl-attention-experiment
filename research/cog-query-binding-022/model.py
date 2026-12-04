"""COG-BIND-022: learned role-local query binding and value-invariant delta memory.

No parsed key IDs, contributor positions, or answer values enter the model's
query interface. This is an untrained candidate for the COG-021 packed-record
benchmark, not a qualified language model or an inference speed result.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

WIDTH, KD, VD, VALUES = 32, 16, 8, 8


class LocalRoleComposer(nn.Module):
    """O(L) local, learned token-to-role composition; no history attention."""

    def __init__(self, vocab: int, pad_id: int = 0):
        super().__init__()
        self.pad_id = pad_id
        self.emb = nn.Embedding(vocab, 16, padding_idx=pad_id)
        self.local = nn.Conv1d(16, WIDTH, 3, padding=1)
        self.role_gate = nn.Linear(WIDTH, 2)
        self.role_value = nn.Linear(WIDTH, WIDTH)
        self.global_proj = nn.Linear(WIDTH, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, tokens: torch.Tensor):
        if tokens.ndim != 2 or tokens.shape[1] < 1:
            raise ValueError("expected query tokens [batch,length]")
        mask = tokens.ne(self.pad_id)
        x = self.emb(tokens) * mask.unsqueeze(-1)
        local = F.gelu(self.local(x.transpose(1, 2)).transpose(1, 2))
        gated = self.role_gate(local).sigmoid() * mask.unsqueeze(-1)
        pooled_roles = torch.einsum("blr,bld->brd", gated, self.role_value(local))
        roles = self.norm(pooled_roles / gated.sum(dim=1).clamp_min(1e-6).unsqueeze(-1))
        global_query = self.norm(self.global_proj(
            (local * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)))
        return global_query, roles


class RoleBoundCOG(nn.Module):
    """Recurrent global state plus bounded 16x8 delta memory and two reads.

    Address is derived exclusively from source key. Value is derived exclusively
    from source value. The state is not changed by answering a query.
    """

    def __init__(self, vocab: int, ff: int = 96, pad_id: int = 0):
        super().__init__()
        self.query_encoder = LocalRoleComposer(vocab, pad_id)
        self.key = nn.Embedding(16, WIDTH)
        self.val = nn.Embedding(VALUES, WIDTH)
        self.source_norm = nn.LayerNorm(WIDTH)
        self.key_norm = nn.LayerNorm(WIDTH)
        self.val_norm = nn.LayerNorm(WIDTH)
        self.recurrence = nn.Linear(WIDTH, 2 * WIDTH)
        self.address = nn.Linear(WIDTH, KD)
        self.payload = nn.Linear(WIDTH, VD)
        self.write = nn.Linear(WIDTH, 1)
        self.role_address = nn.Linear(WIDTH, KD)
        self.message = nn.Linear(2 * VD, WIDTH)
        self.post_norm = nn.LayerNorm(WIDTH)
        self.post = nn.Sequential(nn.Linear(WIDTH, ff), nn.GELU(), nn.Linear(ff, WIDTH))
        self.value_head = nn.Linear(VD, VALUES)
        self.aggregate_head = nn.Linear(WIDTH, VALUES)

    def initial(self, keys: torch.Tensor):
        return {"recurrent": self.key.weight.new_zeros(keys.shape[0], WIDTH),
                "matrix": self.key.weight.new_zeros(keys.shape[0], KD, VD)}

    def _record_parts(self, keys, values):
        key_vec = self.key_norm(self.key(keys))
        val_vec = self.val_norm(self.val(values))
        # Record content influences recurrent global state, but never key address.
        content = self.source_norm(self.key(keys) + self.val(values))
        addr = F.normalize(self.address(key_vec), dim=-1)
        payload = self.payload(val_vec).tanh()
        beta = self.write(key_vec).sigmoid()
        return content, addr, payload, beta

    def encode_prefix(self, keys: torch.Tensor, values: torch.Tensor, state=None, collect=False):
        if keys.ndim != 2 or keys.shape != values.shape or keys.shape[1] < 1:
            raise ValueError("expected nonempty packed key/value tensors [batch,records]")
        state = self.initial(keys) if state is None else state
        content, addresses, payloads, betas = self._record_parts(keys, values)
        s, m = state["recurrent"], state["matrix"]
        for i in range(keys.shape[1]):
            z, a = self.recurrence(content[:, i]).chunk(2, -1)
            a = 0.5 + 0.49 * a.sigmoid()
            s = a * s + (1.0 - a) * z.tanh()
            k, v, beta = addresses[:, i], payloads[:, i], betas[:, i]
            residual = v - torch.einsum("bk,bkv->bv", k, m)
            m = m + (beta * k).unsqueeze(-1) * residual.unsqueeze(-2)
        return {"recurrent": s, "matrix": m}, (addresses if collect else None)

    def _read(self, state, tokens):
        global_query, roles = self.query_encoder(tokens)
        reads = F.normalize(self.role_address(roles), dim=-1)
        values = torch.einsum("brk,bkv->brv", reads, state["matrix"])
        mixed = self.post_norm(global_query + state["recurrent"] +
                               self.message(values.reshape(-1, 2 * VD)))
        mixed = mixed + self.post(mixed)
        return {"values": self.value_head(values),
                "aggregate": self.aggregate_head(mixed)}, reads

    def answer(self, state, tokens):
        result, _ = self._read(state, tokens)
        return result

    def forward(self, keys, values, tokens):
        state, source_keys = self.encode_prefix(keys, values, collect=True)
        result, reads = self._read(state, tokens)
        result["support"] = 10.0 * torch.einsum("brk,bnk->brn", reads, source_keys)
        return result

    @staticmethod
    def state_bytes(state):
        return sum(x.numel() * x.element_size() for x in state.values())


def make_model(vocab: int, seed: int, target_params: int = 24000):
    """Match total trainable parameter count by modifying FF width only."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        n1 = sum(p.numel() for p in RoleBoundCOG(vocab, 1).parameters())
        n2 = sum(p.numel() for p in RoleBoundCOG(vocab, 2).parameters())
        ff = max(4, round(1 + (target_params - n1) / (n2 - n1)))
        model = RoleBoundCOG(vocab, ff)
        total = sum(p.numel() for p in model.parameters())
        if abs(total-target_params) > 0.01 * target_params:
            raise ValueError(f"cannot match parameter budget: {total} vs {target_params}")
    return model
