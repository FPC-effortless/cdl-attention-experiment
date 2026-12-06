"""Opt-in CPU FP32 inference variants for the pinned COG-Liquid-001 model.

The original model, training code, and efficiency-001 evidence are unchanged.
``make_variant`` deep-copies an already loaded reference and changes only the
classes on that private copy. There are no process-global monkey patches,
packed-weight caches, modified checkpoint tensors, or state-schema changes.

Variants are cumulative with explicit compaction:

* compact: original arithmetic plus the original ``compact_clone`` diagnostic;
* recurrence: compact plus single-token scan/delta identities;
* conv: compact plus a single-token depthwise convolution reduction;
* combined: compact plus both single-token specializations.

All cloning is performed inside ``forward`` and therefore charged to callers.
``make_variant`` is a one-time model-copy cost, to be reported separately from
steady-state timing. These are inference-only CPU FP32 paths. GPU, reduced
precision, training and energy behavior are not qualified by this study.
"""
from __future__ import annotations

import copy
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cog-liquid-001"))
sys.path.insert(0, str(HERE.parent / "cog-efficiency-001"))
import model as reference_model
from checks import compact_clone


VARIANTS = ("compact", "recurrence", "conv", "combined")


def scan_one(z, a, state=None):
    """The length-one affine scan, with the reference arithmetic order.

    There is no prefix-combination iteration for one token. Keeping ``(1-a)*z``
    and ``a*state + C`` in their reference order avoids reassociation.
    """
    if z.shape[1] != 1 or a.shape[1] != 1:
        raise ValueError("scan_one requires exactly one token")
    if state is None:
        state = torch.zeros_like(z[:, 0])
    c = (1 - a) * z
    y = a * state[:, None] + c
    return y, y[:, -1]


def delta_one(k, v, q, g, state):
    """Reference delta update when its unit-triangular system is 1 by 1.

    ``solve_triangular(..., unitriangular=True)`` returns the RHS for this
    system. The read remains ``q @ old + (q @ k.T) @ rhs``: using ``q @ new``
    instead would reassociate FP32 operations. The reference FP32/autocast
    boundary and output dtype conversion are preserved.
    """
    if any(t.shape[1] != 1 for t in (k, v, q, g)):
        raise ValueError("delta_one requires exactly one token")
    dtype = v.dtype
    with torch.autocast(device_type=v.device.type, enabled=False):
        k, v, q, g, state = [t.float() for t in (k, v, q, g, state)]
        rhs = g[..., None] * (v - k @ state)
        out = q @ state + (q @ k.transpose(-1, -2)) @ rhs
        updated = state + k.transpose(-1, -2) @ rhs
    return out.to(dtype), updated


class RecurrenceMemory(reference_model.Memory):
    """Keep the original multi-token path; specialize the non-unified t=1 path."""

    def forward(self, x, state=None):
        if x.shape[1] != 1 or self.unified:
            return super().forward(x, state)
        b, _, d = x.shape
        c = self.c
        z, a = self.temporal(x).chunk(2, -1)
        a = .5 + .49 * a.sigmoid()
        a = a.unflatten(-1, (-1, 2)).mean(-1, keepdim=True).expand(
            *a.shape[:-1], d // 2, 2
        ).flatten(-2)
        r, rs = scan_one(z.tanh(), a, None if state is None else state[0])
        # Retain softmax followed by hard: argmax(logits) can disagree when
        # softmax rounding produces a tie, even if algebra suggests equality.
        addr = reference_model.hard(self.route(x).softmax(-1))
        role = reference_model.hard(self.role(x).softmax(-1))
        w = role[..., 1:2] + role[..., 3:4]
        rd = role[..., 2:3]
        g = w * addr
        value = self.payload(x).tanh() * role[..., 1:2]
        zz = value.unsqueeze(-2).expand(-1, -1, c.slots, -1)
        aa = (1 - g).unsqueeze(-1).expand_as(zz)
        old = x.new_zeros(b, c.slots, c.payload) if state is None else state[1]
        seq, ns = scan_one(zz.flatten(-2), aa.flatten(-2), old.flatten(-2))
        seq = seq.unflatten(-1, (c.slots, c.payload))
        ns = ns.unflatten(-1, (c.slots, c.payload))
        msg = (addr.unsqueeze(-1) * seq).sum(-2)
        k = F.normalize(self.key(x), dim=-1)
        q = F.normalize(self.query(x), dim=-1)
        value = self.value(x).tanh()
        gate = self.write(x).squeeze(-1).sigmoid().square() * role[..., 0]
        old = (
            x.new_zeros(b, c.key, c.payload, dtype=torch.float32)
            if state is None else state[2]
        )
        m, ms = delta_one(k, value, q, gate, old)
        msg = msg * (rd + w) + m * role[..., 0:1]
        y = r + self.combine(x + r).sigmoid() * self.direct(msg)
        return self.out(y), (rs, ns, ms)


class DecodeConv(reference_model.Conv):
    """Direct depthwise dot products for a single new token.

    This changes the FP32 reduction implementation, so exact bit equality is
    not asserted. Checkpoint continuation must satisfy the unchanged 2e-4
    absolute gate. The full/chunked prefill arithmetic stays untouched.
    """

    def forward(self, x, state=None):
        if x.shape[1] != 1:
            return super().forward(x, state)
        b, c, u = self.inp(x).chunk(3, -1)
        z = b * u
        if state is None:
            state = z.new_zeros(z.size(0), self.k - 1, z.size(-1))
        z = torch.cat((state, z), 1)
        # Weight layout is [channel, 1, kernel]; no learned weight is copied
        # or cached here. This is the same depthwise cross-correlation.
        y = (z.transpose(1, 2) * self.conv.weight[:, 0]).sum(-1).unsqueeze(1)
        # RuntimeModel compacts the returned slice; contiguous() alone would
        # retain the seven-token buffer for a six-token batch-one state.
        return self.out(c * y), z[:, -(self.k - 1):].contiguous()


class RuntimeModel(reference_model.Model):
    """Inference-only model preserving the reference checkpoint and state API."""

    def forward(self, ids, state=None, carry=False):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("COG-EFFICIENCY-002 variants require eval() and no_grad/inference_mode")
        if ids.device.type != "cpu" or self.emb.weight.device.type != "cpu":
            raise RuntimeError("COG-EFFICIENCY-002 variants are qualified only for CPU")
        if self.emb.weight.dtype != torch.float32 or torch.is_autocast_enabled("cpu"):
            raise RuntimeError("COG-EFFICIENCY-002 variants require FP32 without CPU autocast")
        result = super().forward(ids, state, carry=carry)
        if not carry:
            return result
        logits, returned_state = result
        return logits, compact_clone(returned_state)


def make_variant(reference, variant):
    """Return an isolated inference variant with strictly identical parameters.

    The caller must load and authenticate the checkpoint first. No model state
    is changed in the reference object. Construction is deliberately explicit
    and outside the steady-state inference API.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
    if type(reference) is not reference_model.Model:
        raise TypeError("make_variant requires the unchanged COG-Liquid-001 Model")
    if reference.training:
        raise ValueError("Load the reference checkpoint and call eval() before make_variant")
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in reference.parameters()):
        raise ValueError("Only CPU FP32 reference weights are supported")
    candidate = copy.deepcopy(reference)
    candidate.__class__ = RuntimeModel
    candidate.runtime_variant = variant
    for block in candidate.layers:
        if variant in ("recurrence", "combined") and type(block.mix) is reference_model.Memory:
            block.mix.__class__ = RecurrenceMemory
        if variant in ("conv", "combined") and type(block.mix) is reference_model.Conv:
            block.mix.__class__ = DecodeConv
    return candidate
