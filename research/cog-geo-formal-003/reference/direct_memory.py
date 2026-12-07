"""Executable NumPy algebra reference for COG GEO FORMAL 003.

Routes and event coefficients are supplied fixtures. This is not a learned
model, training procedure, semantic evaluator, or throughput benchmark. There
is no slot scoring or weighted slot read: the reader is a decision-tree route
followed by one direct gather.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np


@dataclass
class Memory:
    # Spec shapes: P[S,dv], C[S], Z[S,F], J[S,F,r]. Z and J are complex.
    P: np.ndarray
    C: np.ndarray
    Z: np.ndarray
    J: np.ndarray

    @classmethod
    def zeros(cls, slots: int, value_dim: int, frequencies: int, rank: int) -> "Memory":
        return cls(np.zeros((slots, value_dim), dtype=float),
                   np.zeros(slots, dtype=float),
                   np.zeros((slots, frequencies), dtype=np.complex128),
                   np.zeros((slots, frequencies, rank), dtype=np.complex128))

    def copy(self) -> "Memory":
        return Memory(*(x.copy() for x in (self.P, self.C, self.Z, self.J)))


@dataclass(frozen=True)
class Event:
    address: int             # supplied write route a(h_t)
    weight: float            # c_t * eta_t, already computed from local input
    theta_f: np.ndarray      # shape (F,), shared across slots as in the spec
    value: np.ndarray        # shape (dv,)


def _validate_event(state: Memory, event: Event, W: np.ndarray) -> None:
    S, dv = state.P.shape
    F = state.Z.shape[1]
    r = state.J.shape[2]
    if not 0 <= event.address < S:
        raise IndexError(f"route {event.address} outside [0,{S})")
    if not 0.0 <= event.weight <= 1.0:
        raise ValueError("write weight must lie in [0,1]")
    if np.asarray(event.value).shape != (dv,):
        raise ValueError(f"value must have shape ({dv},)")
    if np.asarray(event.theta_f).shape != (F,):
        raise ValueError(f"theta_f must have shape ({F},)")
    if np.asarray(W).shape != (r, dv):
        raise ValueError(f"W must have shape ({r},{dv})")


def step(state: Memory, event: Event, W: np.ndarray) -> Memory:
    """Apply the exact P/C/Z/J update, including global Z/J phase rotation.

    w[j] = event.weight * 1[j == event.address]. P and C are unchanged at
    non-target slots. At w=0 all slots' Z and J still rotate by exp(i theta_f).
    The J injection is w * (W @ v), broadcast over frequency and therefore
    real-valued before being added to the complex state.
    """
    W = np.asarray(W)
    _validate_event(state, event, W)
    out = state.copy()
    s, w = event.address, event.weight
    alpha = 1.0 - w
    out.P[s] = alpha * state.P[s] + w * event.value
    out.C[s] = alpha * state.C[s] + w
    phase = np.exp(1j * np.asarray(event.theta_f))
    out.Z = phase[None, :] * state.Z
    out.J = phase[None, :, None] * state.J
    out.Z[s] *= alpha
    out.J[s] *= alpha
    out.Z[s] += w
    out.J[s] += w * (W @ event.value)[None, :]
    return out


def normalized_payload(state: Memory, address: int) -> np.ndarray:
    """P/C for C>0; the specified zero feature for an empty slot."""
    if state.C[address] <= 0.0:
        return np.zeros_like(state.P[address])
    return state.P[address] / state.C[address]


@dataclass(frozen=True)
class Record:
    P: np.ndarray
    C: float
    Z: np.ndarray
    J: np.ndarray


def direct_read(state: Memory, address: int, *, empty_as_zero: bool = True) -> Record:
    """Gather one record at a supplied address; no comparison over slots."""
    if not 0 <= address < state.P.shape[0]:
        raise IndexError("read address out of range")
    if empty_as_zero and state.C[address] == 0.0:
        return Record(np.zeros_like(state.P[address]), 0.0,
                      np.zeros_like(state.Z[address]), np.zeros_like(state.J[address]))
    return Record(state.P[address].copy(), float(state.C[address]),
                  state.Z[address].copy(), state.J[address].copy())


class BinaryRouteTree:
    """Static balanced decision tree with tests n.T h + c >= 0.

    Internal nodes use heap numbering (root 1, children 2i and 2i+1); leaves
    0..S-1 hold addresses. The constructor accepts explicit node parameters,
    demonstrating route execution only; it does not train or verify them.
    """
    def __init__(self, normals: np.ndarray, offsets: np.ndarray, leaves: np.ndarray):
        self.normals = np.asarray(normals, dtype=float)
        self.offsets = np.asarray(offsets, dtype=float)
        self.leaves = np.asarray(leaves, dtype=int)
        if self.normals.ndim != 2 or self.offsets.shape != (self.normals.shape[0],):
            raise ValueError("normals must be node x feature and offsets one per node")
        if self.leaves.ndim != 1 or len(self.leaves) < 2:
            raise ValueError("leaves must contain at least two addresses")
        if len(self.leaves) & (len(self.leaves) - 1):
            raise ValueError("leaf count must be a power of two")
        if self.normals.shape[0] != len(self.leaves) - 1:
            raise ValueError("full balanced tree needs leaves-1 internal nodes")

    def route(self, h: np.ndarray) -> int:
        h = np.asarray(h, dtype=float)
        if h.shape != (self.normals.shape[1],):
            raise ValueError("query feature width mismatch")
        node = 1
        while node < len(self.leaves):
            row = node - 1
            node = 2 * node if self.normals[row] @ h + self.offsets[row] >= 0 else 2 * node + 1
        return int(self.leaves[node - len(self.leaves)])


def fixture_tree() -> BinaryRouteTree:
    """Small deterministic 4-leaf tree for the address execution check."""
    # Root tests h[0] >= 0; each side then tests h[1] >= 0.
    return BinaryRouteTree(
        normals=np.array([[1, 0], [0, 1], [0, 1]], dtype=float),
        offsets=np.array([0.0, 0.0, 0.0]),
        leaves=np.array([0, 1, 2, 3]),
    )


Affine = tuple[np.ndarray, np.ndarray]
Summary = tuple[Affine, Affine, Affine, Affine]  # P, C, Z, J


def _compose(later: Affine, earlier: Affine) -> Affine:
    """Compose affine maps x -> a*x+b; later is applied after earlier."""
    a2, b2 = later
    a1, b1 = earlier
    return a2 * a1, a2 * b1 + b2


def _concat(earlier: Affine, later: Affine) -> Affine:
    """Summary for sequence earlier followed by later."""
    return _compose(later, earlier)


def event_summary(event: Event, slots: int, dv: int, F: int, r: int, W: np.ndarray) -> Summary:
    """Full-state diagonal affine summary for one supplied event."""
    aP, bP = np.ones((slots, dv)), np.zeros((slots, dv))
    aC, bC = np.ones(slots), np.zeros(slots)
    aZ, bZ = np.ones((slots, F), dtype=complex), np.zeros((slots, F), dtype=complex)
    aJ, bJ = np.ones((slots, F, r), dtype=complex), np.zeros((slots, F, r), dtype=complex)
    s, w = event.address, event.weight
    aP[s] = 1.0 - w
    bP[s] = w * event.value
    aC[s] = 1.0 - w
    bC[s] = w
    phase = np.exp(1j * np.asarray(event.theta_f))
    aZ *= phase[None, :]
    aJ *= phase[None, :, None]
    aZ[s] *= 1.0 - w
    aJ[s] *= 1.0 - w
    bZ[s] = w
    bJ[s] = w * (W @ event.value)[None, :]
    return (aP, bP), (aC, bC), (aZ, bZ), (aJ, bJ)


def _identity_summary(shapes: tuple[tuple[int, ...], ...]) -> Summary:
    return tuple((np.ones(shape, dtype=complex if i >= 2 else float),
                  np.zeros(shape, dtype=complex if i >= 2 else float))
                 for i, shape in enumerate(shapes))  # type: ignore[return-value]


def _concat_summary(earlier: Summary, later: Summary) -> Summary:
    return tuple(_concat(a, b) for a, b in zip(earlier, later))  # type: ignore[return-value]


def _apply_summary(state: Memory, summary: Summary) -> Memory:
    P, C, Z, J = state.P, state.C, state.Z, state.J
    (aP, bP), (aC, bC), (aZ, bZ), (aJ, bJ) = summary
    return Memory(aP * P + bP, aC * C + bC, aZ * Z + bZ, aJ * J + bJ)


def work_efficient_inclusive_scan(items: list[Summary]) -> list[Summary]:
    """Blelloch scan with O(n) combines and O(log n) tree depth.

    Padding to the next power of two uses identity summaries. The ordered
    associative operation is sequence concatenation, never a reordering.
    """
    n = len(items)
    if n == 0:
        return []
    shapes = tuple(x[0].shape for x in items[0])
    ident = _identity_summary(shapes)
    size = 1 << (n - 1).bit_length()
    tree = [ident] * (2 * size)
    for i, item in enumerate(items):
        tree[size + i] = item
    for i in range(size - 1, 0, -1):
        tree[i] = _concat_summary(tree[2 * i], tree[2 * i + 1])
    prefix = [ident] * (2 * size)
    prefix[1] = ident
    for i in range(1, size):
        prefix[2 * i] = prefix[i]
        prefix[2 * i + 1] = _concat_summary(prefix[i], tree[2 * i])
    return [_concat_summary(prefix[size + i], items[i]) for i in range(n)]


def serial_prefixes(initial: Memory, events: Iterable[Event], W: np.ndarray) -> list[Memory]:
    states = [initial.copy()]
    for event in events:
        states.append(step(states[-1], event, W))
    return states


def tree_prefixes(initial: Memory, events: Iterable[Event], W: np.ndarray) -> list[Memory]:
    events = list(events)
    S, dv = initial.P.shape
    F, r = initial.Z.shape[1], initial.J.shape[2]
    summaries = [event_summary(e, S, dv, F, r, W) for e in events]
    prefixes = work_efficient_inclusive_scan(summaries)
    return [initial.copy()] + [_apply_summary(initial, x) for x in prefixes]


def chunked_prefixes(initial: Memory, events: Iterable[Event], W: np.ndarray, chunk_size: int) -> list[Memory]:
    """Restart each chunk from its entering state; return every global prefix."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    events = list(events)
    S, dv = initial.P.shape
    F, r = initial.Z.shape[1], initial.J.shape[2]
    state = initial.copy()
    output = [state.copy()]
    for start in range(0, len(events), chunk_size):
        chunk = events[start:start + chunk_size]
        chunk_entry = state.copy()
        summaries = [event_summary(e, S, dv, F, r, W) for e in chunk]
        for local_prefix in work_efficient_inclusive_scan(summaries):
            state = _apply_summary(chunk_entry, local_prefix)
            output.append(state.copy())
    return output


def rotate3(axis: int, angle: float) -> np.ndarray:
    """Right-handed 3-D coordinate-plane rotation."""
    c, s = np.cos(angle), np.sin(angle)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)
    if axis == 2:
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)
    raise ValueError("axis must be 0, 1, or 2")


def ordered_matrix_product(matrices: Iterable[np.ndarray]) -> np.ndarray:
    """Return M_n...M_1 (apply the iterable's matrices in order)."""
    result = np.eye(3)
    for matrix in matrices:
        result = matrix @ result
    return result
