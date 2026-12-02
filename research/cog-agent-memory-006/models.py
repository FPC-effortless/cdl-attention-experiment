"""Structured-event COG and parameter-matched control controllers.

EventCOG retains the audited width-64 CogLayer recurrence, including its local
32-event pair-product delta implementation. It replaces the language front end
and FFN widths; it is a new from-scratch event model, not the original LM or a
claim of a strictly pair-free prefill kernel. The external indexed store belongs
to the environment and is shared by all controllers.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

ARMS = ('cog', 'gru', 'mlp')


def reference_directory() -> Path:
    return Path(os.environ.get('COG006_REFERENCE_DIR', str(
        Path(__file__).resolve().parents[1] /
        'recovered/evidence/cog040_native_sparse_impl'))).resolve()


def load_native_factory():
    root = reference_directory()
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location('cog006_audited_adapter', root / 'checkpoint_adapter.py')
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.build_reference


def parameter_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def state_map(state, fn):
    if isinstance(state, Tensor):
        return fn(state)
    if isinstance(state, tuple):
        return tuple(state_map(v, fn) for v in state)
    if isinstance(state, list):
        return [state_map(v, fn) for v in state]
    if state is None:
        return None
    raise TypeError(type(state))


def detach_state(state):
    return state_map(state, lambda t: t.detach())


def state_bytes(state) -> int:
    leaves = []
    state_map(state, lambda t: leaves.append(t))
    return sum(t.numel() * t.element_size() for t in leaves)


def reset_state_rows(state, rows: Tensor, arm: str):
    """Zero selected batch rows using only an observable episode/query boundary."""
    if state is None:
        return None
    axis = 1 if arm == 'gru' else 0
    def reset(t):
        shape = [1] * t.ndim
        shape[axis] = len(rows)
        return t * (~rows).to(t.dtype).reshape(shape)
    return state_map(state, reset)


class ChoiceHeads(nn.Module):
    def __init__(self, input_width: int, sizes: Mapping[str, int]):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(input_width, 64), nn.GELU())
        self.heads = nn.ModuleDict({name: nn.Linear(64, n) for name, n in sizes.items()})

    def forward(self, features):
        hidden = self.trunk(features)
        return {name: head(hidden) for name, head in self.heads.items()}


class EventCOG(nn.Module):
    def __init__(self, feature_dim: int, head_sizes: Mapping[str, int], ff_width=256):
        super().__init__()
        base = load_native_factory()()
        self.encoder = nn.Sequential(nn.Linear(feature_dim, 64), nn.LayerNorm(64), nn.GELU())
        self.roles = nn.Linear(64, 20)
        self.blocks = base.core.blocks
        self.payload_maps = base.payload_map
        self.norm = base.core.norm
        for block in self.blocks:
            block.ff = nn.Sequential(nn.Linear(64, ff_width), nn.GELU(), nn.Linear(ff_width, 64))
        self.choices = ChoiceHeads(64, head_sizes)
        self.arm = 'cog'
        self.architecture = dict(arm='cog', width=64, depth=2, ff_width=ff_width,
            native_memory_shape=[32, 32], direct_slots=[8, 8], native_delta_chunk=32,
            original_language_frontend=False, original_checkpoint=False,
            strict_pair_free_prefill=False, initialized_from_scratch=True)

    def forward(self, features, state=None):
        h = self.encoder(features)
        ax = self.roles(h).split((4, 8, 8), -1)
        states = []
        for index, block in enumerate(self.blocks):
            h, carried = block(h, ax, self.payload_maps[index],
                None if state is None else state[index])
            states.append(carried)
        return self.choices(self.norm(h)), states


class GRUController(nn.Module):
    def __init__(self, feature_dim, head_sizes, hidden_width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(feature_dim, 64), nn.LayerNorm(64), nn.GELU())
        self.recurrent = nn.GRU(64, hidden_width, num_layers=2, batch_first=True)
        self.choices = ChoiceHeads(hidden_width, head_sizes)
        self.arm = 'gru'
        self.architecture = dict(arm='gru', width=hidden_width, depth=2,
            initialized_from_scratch=True)

    def forward(self, features, state=None):
        h, state = self.recurrent(self.encoder(features), state)
        return self.choices(h), state


class MLPController(nn.Module):
    """Current-observation shortcut detector; no receipt/history buffer."""
    def __init__(self, feature_dim, head_sizes, hidden_width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(feature_dim, 64), nn.LayerNorm(64), nn.GELU())
        self.layers = nn.Sequential(nn.Linear(64, hidden_width), nn.GELU(),
            nn.Linear(hidden_width, hidden_width), nn.GELU(), nn.Linear(hidden_width, 64), nn.GELU())
        self.choices = ChoiceHeads(64, head_sizes)
        self.arm = 'mlp'
        self.architecture = dict(arm='mlp', width=hidden_width, hidden_layers=2,
            initialized_from_scratch=True, role='stateless_shortcut_baseline')

    def forward(self, features, state=None):
        return self.choices(self.layers(self.encoder(features))), None


def build_model(arm, feature_dim, head_sizes, seed=60601, ff_width=256):
    if arm not in ARMS:
        raise ValueError(arm)
    # Matching calculations must not consume initialization RNG in another arm.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        reference = EventCOG(feature_dim, head_sizes, ff_width)
    target = parameter_count(reference)
    torch.manual_seed(seed)
    if arm == 'cog':
        model = reference
    else:
        shared = (feature_dim + 1) * 64 + 128
        heads = 64 * 64 + 64 + sum(65 * size for size in head_sizes.values())
        if arm == 'gru':
            # Two GRU layers + width-dependent input to shared 64-wide head.
            count = lambda width: shared + 9 * width**2 + 204 * width + 64 * width + 64 + sum(65 * s for s in head_sizes.values())
            cls = GRUController
        else:
            count = lambda width: shared + width**2 + 130 * width + 64 + heads
            cls = MLPController
        width = min(range(16, 1025), key=lambda w: abs(count(w) - target))
        model = cls(feature_dim, head_sizes, width)
        assert count(width) == parameter_count(model), (count(width), parameter_count(model))
    model.architecture.update(feature_dim=feature_dim, head_sizes=dict(head_sizes),
        active_parameters=parameter_count(model), match_target_parameters=target,
        parameter_match_relative_error=abs(parameter_count(model) - target) / target)
    assert model.architecture['parameter_match_relative_error'] < .05
    return model


def supervised_loss(logits, targets, weights=None):
    weights = {} if weights is None else weights
    losses, counts, correct = {}, {}, {}
    for name, scores in logits.items():
        target = targets[name]
        valid = target != -100
        # No CPU scalar branch: avoid one GPU synchronization per choice head.
        raw = F.cross_entropy(scores.flatten(0, 1), target.flatten(),
            ignore_index=-100, reduction='none').reshape_as(target)
        count = valid.sum()
        losses[name] = raw.sum() / count.clamp_min(1)
        counts[name] = count.detach()
        correct[name] = ((scores.argmax(-1) == target) & valid).sum().detach()
    total = sum(float(weights.get(name, 1.)) * value for name, value in losses.items())
    return total, losses, counts, correct


def greedy(logits):
    return {name: scores.argmax(-1) for name, scores in logits.items()}
