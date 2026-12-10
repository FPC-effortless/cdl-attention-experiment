"""Label-blind policies receive immutable prefix observations, never endpoints."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log
from typing import Mapping, Sequence


@dataclass(frozen=True)
class PrefixPoint:
    arm: str
    family: str
    budget: float
    actual_seconds: float
    targets: int
    loss: float

    def __post_init__(self):
        if not self.arm or not self.family:
            raise ValueError("Missing arm or structural family")
        if any(type(x) not in (int, float) or not isfinite(x) or x <= 0
               for x in (self.budget, self.actual_seconds)):
            raise ValueError("Invalid prefix resource coordinate")
        if type(self.targets) is not int or self.targets <= 0:
            raise ValueError("Invalid target exposure")
        if self.actual_seconds < self.budget:
            raise ValueError("Recorded training must reach the requested budget")
        if type(self.loss) not in (int, float) or not isfinite(self.loss) or self.loss < 0:
            raise ValueError("Invalid development loss")


def checked_prefix(histories: Mapping[str, Sequence[PrefixPoint]], cutoff: float,
                   terminal_budget: float = 60.0) -> None:
    if (type(cutoff) not in (int, float) or type(terminal_budget) not in (int, float)
            or not isfinite(cutoff) or not isfinite(terminal_budget)
            or not histories or not 0 < cutoff < terminal_budget):
        raise ValueError("Selection needs a nonempty preterminal prefix")
    for arm, points in histories.items():
        if not points or any(p.arm != arm or p.budget > cutoff for p in points):
            raise ValueError("Future observation or mismatched arm in prefix")
        if points[-1].budget != cutoff:
            raise ValueError("Missing required cutoff observation")
        if len({p.family for p in points}) != 1:
            raise ValueError("Structural family changed within a fit")
        if any(a.budget >= b.budget or a.actual_seconds >= b.actual_seconds or a.targets >= b.targets
               for a, b in zip(points, points[1:])):
            raise ValueError("Resource observations must increase strictly")


def rank_scores(scores: Mapping[str, float], k: int) -> list[str]:
    if type(k) is not int or not 1 <= k <= len(scores):
        raise ValueError("Invalid shortlist size")
    if any(type(v) not in (int, float) or not isfinite(v) for v in scores.values()):
        raise ValueError("Nonfinite selector score")
    return sorted(scores, key=lambda arm: (scores[arm], arm))[:k]


def prefix_select(histories, cutoff: float, k: int, terminal_budget=60.0) -> list[str]:
    checked_prefix(histories, cutoff, terminal_budget)
    return rank_scores({a: float(v[-1].loss) for a, v in histories.items()}, k)


def diverse_select(histories, cutoff: float, k: int, terminal_budget=60.0) -> list[str]:
    """Take one per structural group in loss order, then fill remaining slots.

    Structural coverage is not proof of competence. If k is smaller than the
    number of groups, the best-prefix groups still get priority.
    """
    checked_prefix(histories, cutoff, terminal_budget)
    order = prefix_select(histories, cutoff, len(histories), terminal_budget)
    if type(k) is not int or not 1 <= k <= len(order):
        raise ValueError("Invalid shortlist size")
    chosen, seen = [], set()
    for arm in order:
        family = histories[arm][-1].family
        if family not in seen:
            chosen.append(arm)
            seen.add(family)
        if len(chosen) == k:
            return chosen
    return (chosen + [a for a in order if a not in chosen])[:k]


def protected_select(histories, cutoff: float, k: int, protected_families: tuple[str, ...],
                     terminal_budget=60.0) -> list[str]:
    """Reserve declared lineage slots before filling by loss; no outcome labels."""
    checked_prefix(histories, cutoff, terminal_budget)
    if len(set(protected_families)) != len(protected_families):
        raise ValueError("Duplicate protected family")
    order = prefix_select(histories, cutoff, len(histories), terminal_budget)
    available = {v[-1].family for v in histories.values()}
    missing = set(protected_families) - available
    if missing:
        raise ValueError("Declared protected lineage is unavailable")
    if type(k) is not int or not max(1, len(protected_families)) <= k <= len(histories):
        raise ValueError("Cannot fit declared protections in shortlist")
    chosen = [next(a for a in order if histories[a][-1].family == f) for f in protected_families]
    return (chosen + [a for a in order if a not in chosen])[:k]


def extrapolate(histories, cutoff: float, terminal_budget=60.0, form="log_time") -> dict[str, float]:
    """Fixed two-point diagnostic; no fitted shape or confidence interval.

    Actual measured training-loop seconds are the x coordinate. Increasing
    losses receive a constant-last-value forecast. Forecasts are floored at 0.
    The endpoint is never supplied. All forms were specified for this audit,
    after historical results were known; this is not a prospective policy.
    """
    checked_prefix(histories, cutoff, terminal_budget)
    if form not in {"log_time", "inverse_sqrt", "inverse_time"}:
        raise ValueError("Unknown fixed extrapolation form")
    forecasts = {}
    for arm, points in histories.items():
        if len(points) < 2:
            raise ValueError("At least two trained prefix observations required; abstain")
        p, q = points[-2:]
        if q.actual_seconds >= terminal_budget:
            raise ValueError("No forward extrapolation horizon")
        f = log if form == "log_time" else (lambda t: t ** (-0.5 if form == "inverse_sqrt" else -1.0))
        slope = (q.loss - p.loss) / (f(q.actual_seconds) - f(p.actual_seconds))
        forecast = q.loss + slope * (f(terminal_budget) - f(q.actual_seconds))
        forecasts[arm] = float(max(0.0, forecast) if q.loss < p.loss else q.loss)
    return forecasts
