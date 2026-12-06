"""Train executable sparsity inside the existing native COG-040 FFN.

The shipped core, local predictor, recurrent state, and memory update are
not replaced. A separately selected compact-state serving path is unchanged.
"""
from __future__ import annotations
import math
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
for p in [HERE/'cog-native-sparse-001', HERE.parent/'cog-native-sparse-001']:
    if (p/'grouped_ffn.py').is_file():
        sys.path.insert(0, str(p)); break
from grouped_ffn import GroupedCogFFN

class TrainableSparseFFN(GroupedCogFFN):
    """Dense-compatible start, trainable transition, hard selected inference.

    This dispatch is the existing COG reference, not a speed optimization.
    """
    def set_mix(self, value):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("mix must be finite and in [0,1]")
        self.mix = float(value)

    def _route_flat(self, flat):
        scores = self.router(flat)
        probs = scores.float().softmax(-1)
        idx = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :self.active_groups]
        # At uniform scores, the coefficient is sqrt(G/K), not G/K.
        # This matches independent-group variance only as an initialization heuristic.
        gain = self.groups * math.sqrt(self.groups / self.active_groups)
        if self.training and self.record_aux:
            with torch.no_grad():
                hard = (idx[...,None] == torch.arange(self.groups,device=idx.device)).float().mean((0,1))
            self.auxiliary = self.groups * (hard * probs.mean(0)).sum()
            self.last_hard_fraction = hard
        return idx, (gain*probs.gather(1,idx)).to(flat.dtype)

    def forward(self, x):
        # Only the training API records auxiliary state, and only when explicitly enabled.
        if self.mix == 0.0:
            if self.training and self.record_aux: self.auxiliary = None
            p=self.flat_parameters()
            y=F.gelu(F.linear(x,p['w1'],p['b1']),approximate=self.gelu_approximate)
            return F.linear(y,p['w2'],p['b2'])
        if not self.training and self.mix != 1.0:
            raise RuntimeError("evaluation requires an explicit dense (0) or sparse (1) endpoint")
        sparse = super().forward(x)
        if self.mix == 1.0:
            return sparse
        p = self.flat_parameters()
        dense = F.linear(F.gelu(F.linear(x,p['w1'],p['b1']),approximate=self.gelu_approximate),p['w2'],p['b2'])
        return torch.lerp(dense, sparse, self.mix)

def install(model, k=4, seed=40040):
    if getattr(model,'kinds',None) != 'HH':
        raise ValueError('only the existing native COG-040 HH is admitted')
    for i,b in enumerate(model.core.blocks):
        f=TrainableSparseFFN.from_sequential(b.ff,groups=10,active_groups=k,mode='routed',router_seed=seed+i)
        f.record_aux=True; f.auxiliary=None; f.last_hard_fraction=None; f.set_mix(0)
        b.ff=f
    return model

def set_mix(model, mix):
    for b in model.core.blocks: b.ff.set_mix(mix)

def route_penalty(model):
    terms=[b.ff.auxiliary for b in model.core.blocks if b.ff.auxiliary is not None]
    if not terms: raise RuntimeError('perform a sparse or mixed training forward first')
    return torch.stack(terms).mean()

def restore(factory, payload):
    """Restore architecture config BEFORE loading parameters; do not guess a mode."""
    if payload.get('architecture') != 'cog040-trainable-spars-v1':
        raise ValueError('unsupported architecture')
    m=install(factory(),k=payload['active_groups'])
    m.load_state_dict(payload['model'],strict=True)
    set_mix(m,payload['mix'])
    return m.eval()
