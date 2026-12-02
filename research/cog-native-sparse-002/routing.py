"""Explicit routing alternatives for the existing native COG grouped FFN.

This module chooses groups and their amplitudes; it does not evaluate group
projections or add sequence-model blocks. ``selected_softmax`` reproduces the
001 coefficient rule. ``full_softmax`` changes the function and supports K=1,
but does not provide counterfactual credit to uncomputed group outputs.

The optional auxiliary balances mean soft probabilities, NOT hard selections.
It is deliberately opt-in and must be explicitly added to a training objective.
All gradient statements are conditional on fixed top-K identities. No gradient
through the discrete identity choice or language-quality guarantee is implied.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import Tensor
from torch.nn import functional as F


MODES = frozenset(("selected_softmax", "full_softmax"))
FLOAT_DTYPES = frozenset((torch.float16, torch.bfloat16, torch.float32, torch.float64))


def _validate_scores(scores: Tensor) -> int:
    if scores.ndim < 1 or scores.shape[-1] < 2:
        raise ValueError("scores must end in a group dimension of size at least two")
    if scores.dtype not in FLOAT_DTYPES:
        raise TypeError("scores must use float16, bfloat16, float32 or float64")
    return scores.shape[-1]


def _probability_dtype(scores: Tensor) -> torch.dtype:
    return torch.float32 if scores.dtype in (torch.float16, torch.bfloat16) else scores.dtype


def _balance_from_probabilities(probabilities: Tensor) -> Tensor:
    groups = probabilities.shape[-1]
    flat = probabilities.reshape(-1, groups)
    if flat.shape[0] == 0:
        # Defined zero auxiliary for an empty token set, retaining autograd.
        return probabilities.sum() * 0
    mean = flat.mean(dim=0)
    # Nonnegative in exact arithmetic; tiny negative roundoff is not clipped.
    return groups * mean.square().sum() - 1


def soft_balance_loss(scores: Tensor) -> Tensor:
    """Return G*sum(mean_tokens(softmax(scores))**2)-1, without a loss weight.

    All leading dimensions are treated as token/sample dimensions. Probabilities
    and this reduction use FP32 for FP16/BF16 scores, otherwise the input dtype.
    An empty token set returns differentiable zero. This statistic can be zero
    even when hard assignments are badly imbalanced; see ROUTING_ANALYSIS.md.
    """
    _validate_scores(scores)
    probabilities = F.softmax(scores, dim=-1, dtype=_probability_dtype(scores))
    return _balance_from_probabilities(probabilities)


def route_scores(
    scores: Tensor,
    active_groups: int,
    mode: str = "selected_softmax",
    *,
    compute_auxiliary: bool = False,
    coefficient_dtype: Optional[torch.dtype] = None,
) -> Dict[str, Optional[Tensor]]:
    """Return indices, coefficients and optional unweighted balance auxiliary.

    ``indices`` and ``coefficients`` have shape scores.shape[:-1] + [K].
    Stable descending sort breaks exact score ties by smaller group index.
    ``auxiliary`` is None unless compute_auxiliary=True; no full softmax is
    evaluated in selected mode when that option is disabled.

    selected_softmax: a_i=G*softmax(scores[I])_i; requires K>=2.
    full_softmax:     a_i=G*softmax(scores)_i for i in I; permits K>=1.

    Low-precision normalization is evaluated in FP32. Coefficients are returned
    in scores.dtype by default; coefficient_dtype can instead match an external
    FFN input dtype, as in implementation 001's final cast. Finite scores are
    expected. The function does not synchronize a device to validate finiteness.
    """
    groups = _validate_scores(scores)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}, got {mode!r}")
    minimum = 2 if mode == "selected_softmax" else 1
    if (isinstance(active_groups, bool) or not isinstance(active_groups, int)
            or not minimum <= active_groups <= groups):
        raise ValueError(f"active_groups must be an integer in [{minimum}, {groups}] for {mode}")
    output_dtype = scores.dtype if coefficient_dtype is None else coefficient_dtype
    if output_dtype not in FLOAT_DTYPES:
        raise TypeError("coefficient_dtype must be a supported floating-point dtype")
    indices = torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :active_groups]
    probability_dtype = _probability_dtype(scores)
    full_probabilities = None
    if mode == "selected_softmax":
        selected_scores = scores.gather(-1, indices)
        coefficients = groups * F.softmax(selected_scores, dim=-1, dtype=probability_dtype)
    else:
        full_probabilities = F.softmax(scores, dim=-1, dtype=probability_dtype)
        coefficients = groups * full_probabilities.gather(-1, indices)
    auxiliary = None
    if compute_auxiliary:
        if full_probabilities is None:
            full_probabilities = F.softmax(scores, dim=-1, dtype=probability_dtype)
        auxiliary = _balance_from_probabilities(full_probabilities)
    return {
        "indices": indices,
        "coefficients": coefficients.to(dtype=output_dtype),
        "auxiliary": auxiliary,
    }
