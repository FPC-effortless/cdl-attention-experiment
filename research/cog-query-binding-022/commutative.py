"""COG-BIND-022C: order-independent associative storage for unique-key records.

Engineering candidate only. It has no learned accuracy or GPU qualification.
No parsed key, contributor position, or gold value enters query inference.
Unlike delta writes, additive storage DOES NOT replace prior key versions.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from model import LocalRoleComposer, WIDTH, KD, VD, VALUES

class CommutativeBinder(nn.Module):
    """Constant-size 16x8 store. Permutation invariant in exact arithmetic."""
    def __init__(self, vocab: int, ff: int = 96, pad_id: int = 0):
        super().__init__()
        self.query_encoder = LocalRoleComposer(vocab, pad_id)
        self.key = nn.Embedding(16, WIDTH)
        self.val = nn.Embedding(VALUES, WIDTH)
        self.key_norm = nn.LayerNorm(WIDTH)
        self.val_norm = nn.LayerNorm(WIDTH)
        self.address = nn.Linear(WIDTH, KD)
        self.payload = nn.Linear(WIDTH, VD)
        self.role_address = nn.Linear(WIDTH, KD)
        self.value_head = nn.Linear(VD, VALUES)
        self.combine = nn.Linear(2 * VD, WIDTH)
        self.post_norm = nn.LayerNorm(WIDTH)
        self.post = nn.Sequential(nn.Linear(WIDTH, ff), nn.GELU(), nn.Linear(ff, WIDTH))
        self.aggregate_head = nn.Linear(WIDTH, VALUES)

    def initial(self, keys):
        return {"matrix": self.key.weight.new_zeros(keys.shape[0], KD, VD)}

    def _parts(self, keys, values):
        address = F.normalize(self.address(self.key_norm(self.key(keys))), dim=-1)
        payload = self.payload(self.val_norm(self.val(values))).tanh()
        return address, payload

    def encode_prefix(self, keys, values, state=None, collect=False):
        if keys.ndim != 2 or values.shape != keys.shape or keys.shape[1] < 1:
            raise ValueError("nonempty packed key/value arrays [batch,record] required")
        address, payload = self._parts(keys, values)
        previous = self.initial(keys) if state is None else state
        updated = previous["matrix"] + torch.einsum("bnk,bnv->bkv", address, payload)
        return {"matrix": updated}, (address if collect else None)

    def _read(self, state, tokens):
        global_query, roles = self.query_encoder(tokens)
        reads = F.normalize(self.role_address(roles), dim=-1)
        memory_values = torch.einsum("brk,bkv->brv", reads, state["matrix"])
        combined = self.post_norm(global_query + self.combine(memory_values.flatten(-2)))
        combined = combined + self.post(combined)
        return {"values": self.value_head(memory_values),
                "aggregate": self.aggregate_head(combined)}, reads

    def answer(self, state, tokens):
        outputs, _ = self._read(state, tokens)
        return outputs

    def forward(self, keys, values, tokens):
        state, source_keys = self.encode_prefix(keys, values, collect=True)
        outputs, reads = self._read(state, tokens)
        outputs["support"] = 10.0 * torch.einsum("brk,bnk->brn", reads, source_keys)
        return outputs

    def orthogonality_loss(self):
        """Label-free learned key-code separation, not answer supervision."""
        key_ids = torch.arange(self.key.num_embeddings, device=self.key.weight.device)
        address = F.normalize(self.address(self.key_norm(self.key(key_ids))), dim=-1)
        gram = address @ address.T
        return (gram - torch.eye(len(key_ids), device=gram.device, dtype=gram.dtype)).square().mean()

    @staticmethod
    def state_bytes(state):
        return sum(t.numel() * t.element_size() for t in state.values())

def make_model(vocab: int, seed: int, target_params: int = 24000):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        low = sum(p.numel() for p in CommutativeBinder(vocab, 1).parameters())
        high = sum(p.numel() for p in CommutativeBinder(vocab, 2).parameters())
        ff = max(4, round(1 + (target_params-low)/(high-low)))
        model = CommutativeBinder(vocab, ff)
        params = sum(p.numel() for p in model.parameters())
        if abs(params-target_params) > target_params*.01:
            raise ValueError(f"Parameter-match failure: got {params}, target {target_params}")
    return model
