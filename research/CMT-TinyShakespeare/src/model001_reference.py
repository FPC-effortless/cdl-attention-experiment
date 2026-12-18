"""Independent differentiable reference for the CMT-001 two-pole equations."""
from dataclasses import dataclass
import math
import types
import torch
from torch.nn import functional as F
from model import Carry, Transformer, rope, stat_dtype


@dataclass(frozen=True)
class ReferenceCell:
    n: int
    start: int
    end: int
    mk: torch.Tensor
    mv: torch.Tensor
    var: torch.Tensor
    ck: torch.Tensor
    cv: torch.Tensor

    @classmethod
    def from_block(cls, keys, values, axis, start, mode="contrast"):
        if mode != "contrast":
            raise ValueError("CMT-001 reference defines contrast cells only")
        k = keys.to(stat_dtype(keys))
        v = values.to(stat_dtype(values))
        n = int(k.shape[2])
        if n < 1:
            raise ValueError("empty interval")
        mean_k = k.sum(dim=2) / n
        mean_v = v.sum(dim=2) / n
        centered_k = k - mean_k.unsqueeze(2)
        centered_v = v - mean_v.unsqueeze(2)
        projection = torch.einsum("bhtd,hd->bht", centered_k, axis.to(k.dtype))
        variance = projection.square().sum(dim=2) / n
        cov_key = torch.einsum("bhtd,bht->bhd", centered_k, projection) / n
        cov_value = torch.einsum("bhtd,bht->bhd", centered_v, projection) / n
        return cls(n, start, start + n, mean_k, mean_v, variance, cov_key, cov_value)

    def merge(self, right, axis):
        if self.end != right.start:
            raise ValueError("CMT-001 reference only merges adjacent intervals")
        total = self.n + right.n
        cross_weight = (self.n * right.n) / total
        delta_k = right.mk - self.mk
        delta_v = right.mv - self.mv
        projected_shift = torch.einsum("bhd,hd->bh", delta_k, axis.to(delta_k.dtype))
        mean_k = (self.n * self.mk + right.n * right.mk) / total
        mean_v = (self.n * self.mv + right.n * right.mv) / total
        variance = (
            self.n * self.var + right.n * right.var
            + cross_weight * projected_shift.square()
        ) / total
        cov_key = (
            self.n * self.ck + right.n * right.ck
            + cross_weight * delta_k * projected_shift.unsqueeze(-1)
        ) / total
        cov_value = (
            self.n * self.cv + right.n * right.cv
            + cross_weight * delta_v * projected_shift.unsqueeze(-1)
        ) / total
        return ReferenceCell(total, self.start, right.end, mean_k, mean_v,
                             variance, cov_key, cov_value)

    def poles(self, eps):
        threshold = eps * eps
        active = self.var > threshold
        denominator = self.var.clamp_min(threshold).sqrt().unsqueeze(-1)
        key_offset = self.ck / denominator
        value_offset = self.cv / denominator
        key_offset = torch.where(active.unsqueeze(-1), key_offset, 0.0)
        value_offset = torch.where(active.unsqueeze(-1), value_offset, 0.0)
        poles_k = torch.stack((self.mk - key_offset, self.mk + key_offset), dim=2)
        poles_v = torch.stack((self.mv - value_offset, self.mv + value_offset), dim=2)
        log_mass = math.log(self.n / 2.0)
        return poles_k, poles_v, (log_mass, log_mass)


def reference_attention_forward(self, x, old):
    c = self.c
    batch, length, _ = x.shape
    q = rope(self.q(x).view(batch, length, c.q_heads, c.hd).transpose(1, 2), old.pos)
    k = rope(self.k(x).view(batch, length, c.kv_heads, c.hd).transpose(1, 2), old.pos)
    v = self.v(x).view(batch, length, c.kv_heads, c.hd).transpose(1, 2)
    raw_k = torch.cat((old.k.to(k.dtype), k), dim=2)
    raw_v = torch.cat((old.v.to(v.dtype), v), dim=2)

    archive_keys, archive_values, log_masses = [], [], []
    for interval in old.cells:
        pole_k, pole_v, masses = interval.poles(c.eps)
        archive_keys.append(pole_k.to(q.dtype))
        archive_values.append(pole_v.to(q.dtype))
        log_masses.extend(masses)

    archive_count = len(log_masses)
    if archive_keys:
        keys = torch.cat((*archive_keys, raw_k), dim=2)
        values = torch.cat((*archive_values, raw_v), dim=2)
    else:
        keys, values = raw_k, raw_v
    repeat = c.q_heads // c.kv_heads
    keys = keys.repeat_interleave(repeat, dim=1)
    values = values.repeat_interleave(repeat, dim=1)
    raw_count = raw_k.shape[2]

    if c.mode == "full" and old.pos == 0:
        attended = F.scaled_dot_product_attention(q, keys, values,
                                                  is_causal=True, dropout_p=0.0)
    else:
        query_positions = torch.arange(old.pos, old.pos + length, device=q.device)
        key_positions = torch.arange(old.raw_start, old.raw_start + raw_count,
                                     device=q.device)
        visible = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
        if c.mode == "local":
            visible = visible & (
                key_positions.unsqueeze(0) > query_positions.unsqueeze(1) - c.recent
            )
        additive = q.new_zeros((length, archive_count + raw_count))
        if archive_count:
            additive[:, :archive_count] = torch.as_tensor(
                log_masses, device=q.device, dtype=q.dtype
            )
        additive[:, archive_count:] = additive[:, archive_count:].masked_fill(
            ~visible, float("-inf")
        )
        attended = F.scaled_dot_product_attention(
            q, keys, values, attn_mask=additive, dropout_p=0.0
        )

    projected = self.o(
        attended.transpose(1, 2).contiguous().view(batch, length, c.width)
    )
    new_pos = old.pos + length
    raw_start = old.raw_start
    intervals = old.cells

    if c.mode == "contrast" and new_pos % c.block == 0 and raw_k.shape[2] >= c.recent:
        if raw_k.shape[2] != c.recent:
            raise AssertionError("unexpected CMT-001 recent-cache boundary")
        interval = ReferenceCell.from_block(
            raw_k[:, :, :c.block], raw_v[:, :, :c.block],
            self.axis, raw_start, "contrast"
        )
        intervals = intervals + (interval,)
        if len(intervals) > c.max_cells:
            merge_index = min(
                range(len(intervals) - 1),
                key=lambda i: (intervals[i].n + intervals[i + 1].n, i),
            )
            combined = intervals[merge_index].merge(intervals[merge_index + 1], self.axis)
            intervals = intervals[:merge_index] + (combined,) + intervals[merge_index + 2:]
        raw_k = raw_k[:, :, c.block:].contiguous().clone()
        raw_v = raw_v[:, :, c.block:].contiguous().clone()
        raw_start += c.block
    elif c.mode == "local":
        trim = max(0, raw_k.shape[2] - c.recent)
        raw_k = raw_k[:, :, trim:].contiguous().clone()
        raw_v = raw_v[:, :, trim:].contiguous().clone()
        raw_start += trim

    return projected, Carry(new_pos, raw_start, raw_k, raw_v, intervals)


def build_reference_transformer(config):
    model = Transformer(config)
    for layer in model.blocks:
        layer.attn.forward = types.MethodType(reference_attention_forward, layer.attn)
    return model
