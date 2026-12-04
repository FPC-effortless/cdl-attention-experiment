"""Source-derived models for COG query-supervision 021.

The COG block is the direct-address UNIFIED-020 delta matrix, including its
paired recurrent gates, residual path, and automatic query write.  This is a
new query-interface study, not COG-040.  The unchanged historical source is in
``vendor/``.  Prefixes remain typed key/value records; only the query is text.

Support scores use transient prefix activations during ``forward``.  They are
never retained in bounded COG, delta, or GRU inference state.  GRU support uses
an explicitly auxiliary head; COG/delta/attention use their native addresses.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


WIDTH = 32
KEY_COUNT = 16
VALUE_COUNT = 8
State = Dict[str, Tensor]


def parameter_count(model: nn.Module) -> int:
    """Count all trainable parameters, including auxiliary support heads."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class TokenQueryEncoder(nn.Module):
    """Shared positional convolutional query encoder, without attention/RNNs."""

    def __init__(self, vocab_size: int, pad_id: int, max_length: int):
        super().__init__()
        self.pad_id = pad_id
        self.max_length = max_length
        self.embedding = nn.Embedding(vocab_size, 16, padding_idx=pad_id)
        self.position = nn.Embedding(max_length, 16)
        self.conv = nn.Conv1d(16, 16, kernel_size=3, padding=1)
        self.projection = nn.Linear(32, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 2 or not 0 < tokens.shape[1] <= self.max_length:
            raise ValueError("query tokens must have shape [B,L], 1 <= L <= max_query_length")
        valid = tokens.ne(self.pad_id)
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.embedding(tokens) + self.position(positions)[None]
        x = x * valid[..., None]
        x = F.gelu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        mask = valid[..., None]
        mean = (x * mask).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        maximum = x.masked_fill(~mask, -torch.inf).amax(1)
        maximum = torch.where(valid.any(1, keepdim=True), maximum, torch.zeros_like(maximum))
        return self.norm(self.projection(torch.cat((mean, maximum), -1)))


class CogDirectBlock(nn.Module):
    """Explicit port of vendor repair020.DirectMatrix, with resumable state."""

    def __init__(self, ff: int):
        super().__init__()
        self.kd, self.vd = 16, 8
        self.norm = nn.LayerNorm(WIDTH)
        self.inp = nn.Linear(WIDTH, 2 * WIDTH)
        self.address = nn.Linear(WIDTH, self.kd)
        self.payload = nn.Linear(WIDTH, self.vd)
        self.write = nn.Linear(WIDTH, 1)
        self.readaddr = nn.Linear(WIDTH, 2 * self.kd)
        self.direct = nn.Linear(2 * self.vd, WIDTH)
        self.combine = nn.Linear(WIDTH, WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH, ff), nn.GELU(), nn.Linear(ff, WIDTH))

    def initial(self, h: Tensor) -> State:
        return {
            "recurrent": h.new_zeros(h.shape[0], WIDTH),
            "matrix": h.new_zeros(h.shape[0], self.kd, self.vd),
        }

    def step(self, h: Tensor, state: State) -> Tuple[State, Tensor, Tensor]:
        u = self.norm(h)
        z, a = self.inp(u).chunk(2, -1)
        a = 0.5 + 0.49 * a.sigmoid()
        a = a.unflatten(-1, (WIDTH // 2, 2)).mean(-1, keepdim=True)
        a = a.expand(-1, WIDTH // 2, 2).flatten(-2)
        recurrent = a * state["recurrent"] + (1 - a) * z.tanh()
        key = F.normalize(self.address(u), dim=-1)
        value, beta = self.payload(u).tanh(), self.write(u).sigmoid()
        error = value - torch.einsum("bk,bkv->bv", key, state["matrix"])
        matrix = state["matrix"] + (beta * key).unsqueeze(-1) * error.unsqueeze(-2)
        return {"recurrent": recurrent, "matrix": matrix}, u, key

    def prefix(self, h: Tensor, state: Optional[State], collect: bool):
        state = self.initial(h) if state is None else state
        keys = []
        for i in range(h.shape[1]):
            state, _, key = self.step(h[:, i], state)
            if collect:
                keys.append(key)
        return state, torch.stack(keys, 1) if collect else None

    def query(self, state: State, query: Tensor):
        # UNIFIED-020 used automatic gates: the query updates both states.
        updated, u, _ = self.step(query, state)
        reads = F.normalize(self.readaddr(u).reshape(-1, 2, self.kd), dim=-1)
        message = torch.einsum("brk,bkv->brv", reads, updated["matrix"])
        recurrent = updated["recurrent"]
        c = u + recurrent
        x = query + self.out(recurrent + self.combine(c).sigmoid() * self.direct(message.flatten(-2)))
        return x + self.ff(self.norm2(x)), reads


class PlainDeltaBlock(nn.Module):
    """Same normalized delta memory/query update, without the COG recurrence."""

    def __init__(self, ff: int):
        super().__init__()
        self.kd, self.vd = 16, 8
        self.norm = nn.LayerNorm(WIDTH)
        self.address = nn.Linear(WIDTH, self.kd)
        self.payload = nn.Linear(WIDTH, self.vd)
        self.write = nn.Linear(WIDTH, 1)
        self.readaddr = nn.Linear(WIDTH, 2 * self.kd)
        self.direct = nn.Linear(2 * self.vd, WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH, ff), nn.GELU(), nn.Linear(ff, WIDTH))

    def initial(self, h: Tensor) -> State:
        return {"matrix": h.new_zeros(h.shape[0], self.kd, self.vd)}

    def step(self, h: Tensor, state: State):
        u = self.norm(h)
        key = F.normalize(self.address(u), dim=-1)
        value, beta = self.payload(u).tanh(), self.write(u).sigmoid()
        error = value - torch.einsum("bk,bkv->bv", key, state["matrix"])
        matrix = state["matrix"] + (beta * key).unsqueeze(-1) * error.unsqueeze(-2)
        return {"matrix": matrix}, u, key

    def prefix(self, h: Tensor, state: Optional[State], collect: bool):
        state = self.initial(h) if state is None else state
        keys = []
        for i in range(h.shape[1]):
            state, _, key = self.step(h[:, i], state)
            if collect:
                keys.append(key)
        return state, torch.stack(keys, 1) if collect else None

    def query(self, state: State, query: Tensor):
        updated, u, _ = self.step(query, state)
        reads = F.normalize(self.readaddr(u).reshape(-1, 2, self.kd), dim=-1)
        message = torch.einsum("brk,bkv->brv", reads, updated["matrix"])
        x = query + self.out(self.direct(message.flatten(-2)))
        return x + self.ff(self.norm2(x)), reads


class GruBlock(nn.Module):
    """Fused GRU baseline; support projection is auxiliary, not its read path."""

    def __init__(self, ff: int):
        super().__init__()
        self.gru = nn.GRU(WIDTH, WIDTH, batch_first=True)
        self.support_keys = nn.Linear(WIDTH, 16)
        self.support_reads = nn.Linear(WIDTH, 32)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH, ff), nn.GELU(), nn.Linear(ff, WIDTH))

    def prefix(self, h: Tensor, state: Optional[State], collect: bool):
        initial = None if state is None else state["hidden"].unsqueeze(0).contiguous()
        history, final = self.gru(h, initial)
        # Clone the final view so inference state never retains sequence backing.
        result = {"hidden": final[0].clone()}
        support = F.normalize(self.support_keys(history), dim=-1) if collect else None
        return result, support

    def query(self, state: State, query: Tensor, collect_support: bool = True):
        sequence, _ = self.gru(query[:, None], state["hidden"].unsqueeze(0).contiguous())
        h = sequence[:, 0]
        reads = F.normalize(self.support_reads(h).reshape(-1, 2, 16), dim=-1) if collect_support else None
        return h + self.ff(self.norm2(h)), reads


class AttentionBlock(nn.Module):
    """Two-head SDPA with ten projected dimensions (640 B KV at eight records)."""

    def __init__(self, ff: int):
        super().__init__()
        self.heads, self.kd = 2, 10
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * self.kd)
        self.out = nn.Linear(self.kd, WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH, ff), nn.GELU(), nn.Linear(ff, WIDTH))

    def prefix(self, h: Tensor, state: Optional[State], collect: bool):
        b, n, _ = h.shape
        packed = self.qkv(self.norm(h)).reshape(b, n, 3, self.heads, self.kd // self.heads)
        _, keys, values = packed.permute(2, 0, 3, 1, 4).unbind(0)
        if state is not None:
            keys = torch.cat((state["keys"], keys), 2)
            values = torch.cat((state["values"], values), 2)
        # Exclude packed Q and each other's tensor backing from the cache.
        result = {"keys": keys.contiguous().clone(), "values": values.contiguous().clone()}
        return result, result["keys"] if collect else None

    def query(self, state: State, query: Tensor):
        b = query.shape[0]
        packed = self.qkv(self.norm(query)).reshape(b, 3, self.heads, self.kd // self.heads)
        reads = packed[:, 0].unsqueeze(2)
        # Historical merged-query attention includes the current query position
        # in K/V, just as the delta arms automatically update on that query.
        keys = torch.cat((state["keys"], packed[:, 1].unsqueeze(2)), 2)
        values = torch.cat((state["values"], packed[:, 2].unsqueeze(2)), 2)
        message = F.scaled_dot_product_attention(reads, keys, values)
        message = message.transpose(1, 2).reshape(b, self.kd)
        x = query + self.out(message)
        return x + self.ff(self.norm2(x)), reads.squeeze(2)


class QueryModel(nn.Module):
    """Common tokenizer-facing API for the four matched model families."""

    def __init__(self, family: str, vocab_size: int, pad_id: int, max_query_length: int, ff: int):
        super().__init__()
        self.family, self.ff = family, ff
        # Register every shared component before the family block.  The seeded
        # initializer consequently makes their initial tensors identical.
        self.query_encoder = TokenQueryEncoder(vocab_size, pad_id, max_query_length)
        self.key = nn.Embedding(KEY_COUNT, WIDTH)
        self.val = nn.Embedding(VALUE_COUNT, WIDTH)
        self.typ = nn.Embedding(2, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)
        self.read = nn.Linear(WIDTH, 2 * VALUE_COUNT)
        self.agg = nn.Linear(WIDTH, VALUE_COUNT)
        blocks = {"cog": CogDirectBlock, "delta": PlainDeltaBlock, "gru": GruBlock, "attention": AttentionBlock}
        if family not in blocks:
            raise ValueError(f"unknown model family: {family}")
        self.block = blocks[family](ff)
        self.support_kind = "auxiliary_gru_head" if family == "gru" else "native_address_scores"

    def _records(self, k: Tensor, v: Tensor) -> Tensor:
        if k.ndim != 2 or v.shape != k.shape or k.shape[1] == 0:
            raise ValueError("prefix keys and values must be nonempty [B,N] tensors")
        return self.key(k) + self.val(v) + self.typ.weight[0]

    def encode_query(self, tokens: Tensor) -> Tensor:
        return self.query_encoder(tokens) + self.typ.weight[1]

    def encode_prefix(self, k: Tensor, v: Tensor, state: Optional[State] = None) -> State:
        result, _ = self.block.prefix(self._records(k, v), state, collect=False)
        return result

    def _outputs(self, hidden: Tensor) -> Dict[str, Tensor]:
        hidden = self.norm(hidden)
        return {"values": self.read(hidden).reshape(-1, 2, VALUE_COUNT), "aggregate": self.agg(hidden)}

    def answer_encoded(self, state: State, query: Tensor) -> Dict[str, Tensor]:
        """Answer with a preencoded 32D query; used for historical port parity."""
        if self.family == "gru":
            hidden, _ = self.block.query(state, query, collect_support=False)
        else:
            hidden, _ = self.block.query(state, query)
        return self._outputs(hidden)

    def answer(self, state: State, tokens: Tensor) -> Dict[str, Tensor]:
        """Read a prefix without mutating it or receiving gold contributors."""
        return self.answer_encoded(state, self.encode_query(tokens))

    def forward(self, k: Tensor, v: Tensor, tokens: Tensor) -> Dict[str, Tensor]:
        state, keys = self.block.prefix(self._records(k, v), None, collect=True)
        hidden, reads = self.block.query(state, self.encode_query(tokens))
        outputs = self._outputs(hidden)
        if self.family == "attention":
            outputs["support"] = torch.einsum("brd,brnd->brn", reads, keys) / math.sqrt(reads.shape[-1])
        else:
            outputs["support"] = 10 * torch.einsum("brd,bnd->brn", reads, keys)
        return outputs

    @staticmethod
    def state_bytes(state: State) -> Dict[str, int]:
        """Logical tensor bytes and unique backing-storage bytes, excluding autograd."""
        logical = sum(t.numel() * t.element_size() for t in state.values())
        seen, backing = set(), 0
        for tensor in state.values():
            storage = tensor.untyped_storage()
            identity = (str(tensor.device), storage.data_ptr(), storage.nbytes())
            if identity not in seen:
                backing += storage.nbytes()
                seen.add(identity)
        return {"logical_bytes": logical, "backing_bytes": backing}


def _initialize(model: nn.Module) -> None:
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.Linear):
                module.weight.normal_(0, 1 / math.sqrt(module.in_features))
                if module.bias is not None:
                    module.bias.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.normal_(0, 0.1)
                if module.padding_idx is not None:
                    module.weight[module.padding_idx].zero_()
            elif isinstance(module, nn.Conv1d):
                module.weight.normal_(0, 1 / math.sqrt(module.in_channels * module.kernel_size[0]))
                if module.bias is not None:
                    module.bias.zero_()
            elif isinstance(module, nn.GRU):
                for name, parameter in module.named_parameters(recurse=False):
                    parameter.normal_(0, 1 / math.sqrt(WIDTH)) if "weight" in name else parameter.zero_()
            elif isinstance(module, nn.LayerNorm):
                module.weight.fill_(1)
                module.bias.zero_()


def make_model(
    family: str,
    seed: int,
    vocab_size: int,
    pad_id: int = 0,
    max_query_length: int = 64,
    target_params: int = 24000,
) -> QueryModel:
    """Match parameters by useful FF width; supervision fraction is not an input."""
    if vocab_size <= 1 or not 0 <= pad_id < vocab_size or max_query_length < 1:
        raise ValueError("invalid vocabulary/padding/query length")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        args = (family, vocab_size, pad_id, max_query_length)
        base = parameter_count(QueryModel(*args, 1))
        slope = parameter_count(QueryModel(*args, 2)) - base
        ff = max(4, round(1 + (target_params - base) / slope))
        model = QueryModel(*args, ff)
        if abs(parameter_count(model) - target_params) > target_params * 0.01:
            raise ValueError("target_params is too small for the chosen vocabulary and shared frontend")
        torch.manual_seed(seed + 1000003)
        _initialize(model)
    model.target_params = target_params
    return model
