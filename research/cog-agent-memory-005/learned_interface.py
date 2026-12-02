"""Untrained supervised control heads for an indexed native-memory interface.

This module is not a language parser, physical address learner, recurrent
backbone, memory store or agent. It consumes a native COG representation and
fixed-size observable candidate features. Supervision trains discrete choices;
hard evaluation choices do not pretend to have gradients through integer
addresses. No optimizer or training run is executed by importing this file.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


OPERATIONS = ('skip', 'read', 'upsert', 'complete', 'clarify')
# Exact current simulator action vocabulary. Schema changes require a new fit.
ACTIONS = ('start', 'wait', 'skip', 'decline', 'done', 'clarify')


@dataclass(frozen=True)
class InterfaceConfig:
    native_width: int = 64
    observable_width: int = 16
    owner_candidates: int = 4
    owner_feature_width: int = 8
    field_count: int = 8
    payload_candidates: int = 4
    payload_feature_width: int = 4
    hidden_width: int = 64


class IndexedControlHeads(nn.Module):
    """A fixed-size MLP interface, without memory search or recurrent state.

    Owner candidates are a bounded list of identities visible to the controller,
    not a history-wide set. Owner numeric identifiers are copied through the
    selected candidate, not treated as learnable class IDs. Candidate features
    and observable features must exclude gold operations/addresses/actions.
    Producing those features from raw language remains a separate learned task.
    """
    def __init__(self, config: InterfaceConfig = InterfaceConfig()):
        super().__init__()
        if any(v <= 0 for v in vars(config).values()):
            raise ValueError('All interface dimensions must be positive')
        self.config = config
        width = (config.native_width + config.observable_width
                 + config.owner_candidates * config.owner_feature_width
                 + config.payload_candidates * config.payload_feature_width)
        self.trunk = nn.Sequential(nn.Linear(width, config.hidden_width), nn.GELU())
        self.heads = nn.ModuleDict({
            'operation': nn.Linear(config.hidden_width, len(OPERATIONS)),
            'owner_choice': nn.Linear(config.hidden_width, config.owner_candidates),
            'field': nn.Linear(config.hidden_width, config.field_count),
            'payload_choice': nn.Linear(config.hidden_width, config.payload_candidates),
            'action': nn.Linear(config.hidden_width, len(ACTIONS)),
        })

    def forward(self, native: Tensor, observed: Tensor,
                owner_features: Tensor, payload_features: Tensor) -> dict[str, Tensor]:
        c = self.config
        prefix = native.shape[:-1]
        expected = ((native, prefix + (c.native_width,)),
                    (observed, prefix + (c.observable_width,)),
                    (owner_features, prefix + (c.owner_candidates, c.owner_feature_width)),
                    (payload_features, prefix + (c.payload_candidates, c.payload_feature_width)))
        if any(t.shape != shape for t, shape in expected):
            raise ValueError('Interface feature shapes differ from the declared schema')
        if any(t.device != native.device or t.dtype != native.dtype for t, _ in expected):
            raise ValueError('Interface features must share dtype and device')
        x = torch.cat((native, observed, owner_features.flatten(-2),
                       payload_features.flatten(-2)), dim=-1)
        z = self.trunk(x)
        return {name: head(z) for name, head in self.heads.items()}

    @staticmethod
    def supervised_loss(logits: Mapping[str, Tensor], targets: Mapping[str, Tensor],
                        weights: Mapping[str, float] | None = None) -> tuple[Tensor, dict[str, Tensor]]:
        """Train-mode auxiliary losses on declared labeled decisions.

        -100 means that a label is inapplicable, not silently correct. For
        example, skip events need no payload selection. There is no gradient
        from a later store read through an earlier argmax choice. The caller
        must disclose this supervised credit-assignment boundary.
        """
        if set(logits) != set(targets):
            raise ValueError('Supply one target tensor for each declared head')
        weights = {} if weights is None else weights
        losses = {}
        for name, scores in logits.items():
            target = targets[name]
            if target.shape != scores.shape[:-1] or target.dtype != torch.int64:
                raise ValueError(f'Invalid target shape/dtype for {name}')
            weight = float(weights.get(name, 1.0))
            if weight < 0:
                raise ValueError('Loss weights must be nonnegative')
            active = target != -100
            losses[name] = (F.cross_entropy(scores[active], target[active])
                            if bool(active.any()) else scores.sum() * 0)
        total = sum(float(weights.get(name, 1.0)) * loss for name, loss in losses.items())
        return total, losses

    @staticmethod
    @torch.no_grad()
    def greedy_decisions(logits: Mapping[str, Tensor],
                         observable_masks: Mapping[str, Tensor] | None = None) -> dict[str, Tensor]:
        """Hard evaluation choices; optional masks must reflect observable validity.

        A mask may hide absent candidate entries. It must not conceal an action
        merely because hidden ground truth says that action is wrong. An all-
        invalid row fails rather than selecting an arbitrary owner or payload.
        """
        masks = {} if observable_masks is None else observable_masks
        result = {}
        for name, scores in logits.items():
            if name in masks:
                valid = masks[name]
                if valid.shape != scores.shape or valid.dtype != torch.bool:
                    raise ValueError(f'Invalid observable mask for {name}')
                if not bool(valid.any(-1).all()):
                    raise ValueError(f'No valid candidate for {name}')
                scores = scores.masked_fill(~valid, -torch.inf)
            result[name] = scores.argmax(-1)
        return result


def detach_carried_state(state):
    """Explicit TBPTT graph cut, preserving values rather than resetting memory.

    Native COG normally carries nested tuples/lists of tensors. Calling this
    helper limits gradient credit to prior chunks; it never claims full-horizon
    backpropagation. Record every invocation in the training protocol.
    """
    if isinstance(state, Tensor):
        return state.detach()
    if isinstance(state, tuple):
        return tuple(detach_carried_state(x) for x in state)
    if isinstance(state, list):
        return [detach_carried_state(x) for x in state]
    if state is None:
        return None
    raise TypeError('Unsupported carried-state container')
