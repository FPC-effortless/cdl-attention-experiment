"""Function-preserving dispatch alternatives for the existing sparse COG FFN.

Only singleton-token execution is changed. Prefill/batched rows use the checked
reference grouped gather dispatcher. These implementations gather each selected
group's weights once for the singleton call; they never expand group weights per
token during prefill. Gathered weights are temporary allocations, not a cache.
No router, coefficient, memory operator, parameter layout or state is changed.
"""
from __future__ import annotations

from pathlib import Path
import sys

import torch
from torch import Tensor
from torch.nn import functional as F

_SIBLINGS = Path(__file__).resolve().parent.parent
REFERENCE = _SIBLINGS / 'cog040_native_sparse_impl'
if not (REFERENCE / 'grouped_ffn.py').is_file():
    REFERENCE = _SIBLINGS / 'cog-native-sparse-001'
if not (REFERENCE / 'grouped_ffn.py').is_file():
    raise ImportError('Expected the checked 001 grouped_ffn.py in a sibling source folder')
if str(REFERENCE) not in sys.path:
    sys.path.insert(0, str(REFERENCE))
from grouped_ffn import GroupedCogFFN, ForwardResult


class OptimizedGroupedCogFFN(GroupedCogFFN):
    """Same sparse function, selectable reference or singleton dispatch.

    ``singleton_bmm`` performs both group projections with batched matmul.
    ``singleton_linear`` packs the selected first projections into one Linear
    operation, then uses batched matmul for the second projections. Both sum
    weighted group contributions and add the shared output bias once.

    Dispatch is configuration and must accompany a serialized state_dict. The
    parameter and state_dict layouts are identical to GroupedCogFFN.
    """

    DISPATCHES = frozenset(('reference', 'singleton_bmm', 'singleton_linear'))

    def __init__(self, *args, dispatch='singleton_bmm', **kwargs):
        super().__init__(*args, **kwargs)
        self.dispatch = dispatch
        self._validate_dispatch()

    @classmethod
    def from_sequential(cls, source, *, dispatch='singleton_bmm', **kwargs):
        result = super().from_sequential(source, **kwargs)
        result.dispatch = dispatch
        result._validate_dispatch()
        return result

    def _validate_dispatch(self):
        if self.dispatch not in self.DISPATCHES:
            raise ValueError(f'dispatch must be one of {sorted(self.DISPATCHES)}')

    def forward(self, x: Tensor, return_routes: bool = False) -> ForwardResult:
        self._validate_dispatch()
        # No parameter gathering for dense mode, prefill, batched decode or empty
        # inputs. Reuse the checked behavior including its gradient convention.
        if (self.dispatch == 'reference' or self.mode != 'routed'
                or x.numel() != self.input_dim):
            return super().forward(x, return_routes=return_routes)
        self._validate_configuration()
        flat = self._flatten_input(x)
        indices, coefficients = self._route_flat(flat)
        selected = indices[0]
        first = self.w1.index_select(0, selected)
        second = self.w2.index_select(0, selected)
        bias = None if self.b1 is None else self.b1.index_select(0, selected)
        if self.dispatch == 'singleton_bmm':
            hidden = torch.bmm(
                first, flat.reshape(1, self.input_dim, 1).expand(self.active_groups, -1, -1)
            ).squeeze(-1)
            if bias is not None:
                hidden = hidden + bias
        else:
            hidden = F.linear(
                flat, first.reshape(self.active_groups*self.group_width, self.input_dim),
                None if bias is None else bias.reshape(-1)
            ).reshape(self.active_groups, self.group_width)
        hidden = F.gelu(hidden, approximate=self.gelu_approximate)
        contributions = torch.bmm(second, hidden.unsqueeze(-1)).squeeze(-1)
        output = (contributions * coefficients[0, :, None]).sum(0)
        if self.b2 is not None:
            output = output + self.b2
        output = output.reshape(*x.shape[:-1], self.output_dim)
        if not return_routes:
            return output
        route_shape = (*x.shape[:-1], self.active_groups)
        return output, {'indices': indices.reshape(route_shape),
                        'coefficients': coefficients.reshape(route_shape)}

    def extra_repr(self):
        return super().extra_repr() + f', dispatch={self.dispatch!r}'
