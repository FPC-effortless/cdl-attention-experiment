"""Partition the existing COG feedforward layer into executable hidden groups.

Dense and all_groups modes reproduce the source function (up to summation-order
roundoff) and never evaluate the router. Routed mode changes that function and
needs training: it executes only selected token/group pairs, with coefficients
G * softmax(selected_scores). In particular, routed K=G is generally NOT the
dense function. Discrete group identities are nondifferentiable; gradients pass
through selected scores and executed groups only.

The Python dispatch loop is a correctness implementation, not an optimized
kernel or a speed claim. Dynamic nonzero/gather dispatch can synchronize a GPU.
No model-state, attention, recurrent, or additional expert blocks are added.
All groups' weights remain allocated even when few groups execute.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F


Routes = Dict[str, Optional[Tensor]]
ForwardResult = Union[Tensor, Tuple[Tensor, Routes]]


class GroupedCogFFN(nn.Module):
    """A copied Linear-GELU-Linear FFN partitioned along its hidden dimension.

    Use ``from_sequential`` to construct this module from an existing FFN.
    ``w1`` has shape [groups, group_width, input_dim]; ``w2`` has shape
    [groups, output_dim, group_width]. ``b2`` is shared and is added exactly
    once. Source parameters are copied, never shared, retaining requires_grad.
    Device, dtype, GELU approximation, and module training flag are preserved.

    ``active_groups`` must be at least two and no greater than ``groups``.
    Renormalized top-1 would give a constant coefficient and no router-score
    gradient, so this API rejects it instead of silently introducing that case.
    """

    MODES = frozenset(("dense", "all_groups", "routed"))

    def __init__(
        self,
        first: nn.Linear,
        activation: nn.GELU,
        second: nn.Linear,
        *,
        groups: int = 10,
        mode: str = "all_groups",
        active_groups: int = 2,
        router_seed: int = 0,
    ) -> None:
        super().__init__()
        if not isinstance(first, nn.Linear) or not isinstance(second, nn.Linear):
            raise TypeError("The first and third layers must be nn.Linear.")
        if not isinstance(activation, nn.GELU):
            raise TypeError("The middle layer must be nn.GELU.")
        if isinstance(groups, bool) or not isinstance(groups, int) or groups < 2:
            raise ValueError("groups must be an integer of at least two.")
        if first.out_features != second.in_features:
            raise ValueError("The two Linear layers have incompatible hidden dimensions.")
        if first.out_features % groups:
            raise ValueError("The hidden dimension must be divisible by groups.")
        if first.weight.device != second.weight.device or first.weight.dtype != second.weight.dtype:
            raise ValueError("The two Linear layers must share a device and dtype.")
        for layer in (first, second):
            if layer.bias is not None and (
                layer.bias.device != layer.weight.device or layer.bias.dtype != layer.weight.dtype
            ):
                raise ValueError("Each bias must share its weight's device and dtype.")

        self.groups = groups
        self.group_width = first.out_features // groups
        self.input_dim = first.in_features
        self.hidden_dim = first.out_features
        self.output_dim = second.out_features
        self.gelu_approximate = activation.approximate
        self.mode = mode
        self.active_groups = active_groups
        self._validate_configuration()

        self.w1 = nn.Parameter(
            first.weight.detach().reshape(groups, self.group_width, self.input_dim).clone(),
            requires_grad=first.weight.requires_grad,
        )
        self.w2 = nn.Parameter(
            second.weight.detach().reshape(self.output_dim, groups, self.group_width)
            .permute(1, 0, 2).clone(memory_format=torch.contiguous_format),
            requires_grad=second.weight.requires_grad,
        )
        if first.bias is None:
            self.register_parameter("b1", None)
        else:
            self.b1 = nn.Parameter(
                first.bias.detach().reshape(groups, self.group_width).clone(),
                requires_grad=first.bias.requires_grad,
            )
        if second.bias is None:
            self.register_parameter("b2", None)
        else:
            self.b2 = nn.Parameter(second.bias.detach().clone(),
                                   requires_grad=second.bias.requires_grad)

        # Construct on CPU under a forked RNG, then overwrite from a private
        # generator. Neither construction nor seeded initialization changes the
        # caller's CPU/CUDA random stream. Moving afterward supports the source
        # parameter's device and dtype without consuming its device RNG.
        with torch.random.fork_rng(devices=[]):
            self.router = nn.Linear(self.input_dim, groups, bias=True,
                                    device="cpu", dtype=torch.float32)
        generator = torch.Generator(device="cpu").manual_seed(router_seed)
        with torch.no_grad():
            self.router.weight.copy_(
                torch.randn((groups, self.input_dim), generator=generator) * 1e-3
            )
            self.router.bias.zero_()
        self.router.to(device=first.weight.device, dtype=first.weight.dtype)
        self.train(first.training)

    @classmethod
    def from_sequential(
        cls,
        source: nn.Sequential,
        *,
        groups: int = 10,
        mode: str = "all_groups",
        active_groups: int = 2,
        router_seed: int = 0,
    ) -> "GroupedCogFFN":
        """Copy a three-layer ``Sequential(Linear, GELU, Linear)``.

        ``flat_parameters()`` reconstructs differentiable dense weight views
        for checkpoint export or independent output/gradient comparisons.
        No source Parameter or mutable tensor storage is shared.
        """
        if not isinstance(source, nn.Sequential) or len(source) != 3:
            raise TypeError("source must be Sequential(Linear, GELU, Linear).")
        result = cls(source[0], source[1], source[2], groups=groups, mode=mode,
                     active_groups=active_groups, router_seed=router_seed)
        result.train(source.training)
        return result

    def _validate_configuration(self) -> None:
        if self.mode not in self.MODES:
            raise ValueError(f"mode must be one of {sorted(self.MODES)}, got {self.mode!r}.")
        if (isinstance(self.active_groups, bool) or not isinstance(self.active_groups, int)
                or not 2 <= self.active_groups <= self.groups):
            raise ValueError("active_groups must be an integer in [2, groups]; top-1 is unsupported.")

    def _flatten_input(self, x: Tensor) -> Tensor:
        if x.ndim < 1 or x.shape[-1] != self.input_dim:
            raise ValueError(f"Expected last input dimension {self.input_dim}, got {tuple(x.shape)}.")
        return x.reshape(-1, self.input_dim)

    def flat_parameters(self) -> Dict[str, Optional[Tensor]]:
        """Return ``w1,b1,w2,b2`` in original Linear layouts, without detach.

        These tensors preserve autograd links to grouped Parameters. Some are
        views; callers must not mutate them. The output weight reconstruction
        may allocate a contiguous tensor after permuting its group dimension.
        """
        return {
            "w1": self.w1.reshape(self.hidden_dim, self.input_dim),
            "b1": None if self.b1 is None else self.b1.reshape(self.hidden_dim),
            "w2": self.w2.permute(1, 0, 2).reshape(self.output_dim, self.hidden_dim),
            "b2": self.b2,
        }

    def _route_flat(self, flat: Tensor) -> Tuple[Tensor, Tensor]:
        scores = self.router(flat)
        # Stable sorting defines deterministic ties: smaller group index wins.
        # Unlike topk, the tie convention is explicit on every supported device.
        indices = torch.argsort(scores, dim=-1, descending=True, stable=True)[
            :, :self.active_groups
        ]
        selected_scores = scores.gather(1, indices)
        probability_dtype = (
            torch.float32 if scores.dtype in (torch.float16, torch.bfloat16) else scores.dtype
        )
        coefficients = (
            self.groups * F.softmax(selected_scores, dim=-1, dtype=probability_dtype)
        ).to(dtype=flat.dtype)
        return indices, coefficients

    def route_details(self, x: Tensor) -> Routes:
        """Explicitly evaluate routing; shape is input leading dims + [K].

        This method computes routes even when forward is in a router-bypassing
        mode. Statistics can be calculated externally from returned indices;
        forward does not perform host-side counters or Tensor.item() calls.
        """
        self._validate_configuration()
        indices, coefficients = self._route_flat(self._flatten_input(x))
        shape = (*x.shape[:-1], self.active_groups)
        return {"indices": indices.reshape(shape), "coefficients": coefficients.reshape(shape)}

    def forward(self, x: Tensor, return_routes: bool = False) -> ForwardResult:
        self._validate_configuration()
        flat = self._flatten_input(x)
        indices = coefficients = None
        if self.mode == "dense":
            weights = self.flat_parameters()
            hidden = F.gelu(F.linear(flat, weights["w1"], weights["b1"]),
                            approximate=self.gelu_approximate)
            output = F.linear(hidden, weights["w2"], weights["b2"])
        elif self.mode == "all_groups":
            output = None
            for group in range(self.groups):
                bias = None if self.b1 is None else self.b1[group]
                hidden = F.gelu(F.linear(flat, self.w1[group], bias),
                                approximate=self.gelu_approximate)
                contribution = F.linear(hidden, self.w2[group], None)
                output = contribution if output is None else output + contribution
            if self.b2 is not None:
                output = output + self.b2
        else:
            indices, coefficients = self._route_flat(flat)
            output = flat.new_zeros((flat.shape[0], self.output_dim))
            for group in range(self.groups):
                positions = (indices == group).nonzero(as_tuple=False)
                if positions.shape[0] == 0:
                    continue
                rows, selected_slots = positions[:, 0], positions[:, 1]
                group_input = flat.index_select(0, rows)
                bias = None if self.b1 is None else self.b1[group]
                hidden = F.gelu(F.linear(group_input, self.w1[group], bias),
                                approximate=self.gelu_approximate)
                contribution = F.linear(hidden, self.w2[group], None)
                contribution = contribution * coefficients[rows, selected_slots, None]
                output = output.index_add(0, rows, contribution)
            if self.b2 is not None:
                output = output + self.b2
        output = output.reshape(*x.shape[:-1], self.output_dim)
        if not return_routes:
            return output
        if indices is None:
            routes = {"indices": None, "coefficients": None}
        else:
            route_shape = (*x.shape[:-1], self.active_groups)
            routes = {"indices": indices.reshape(route_shape),
                      "coefficients": coefficients.reshape(route_shape)}
        return output, routes

    def extra_repr(self) -> str:
        return (f"input_dim={self.input_dim}, hidden_dim={self.hidden_dim}, "
                f"output_dim={self.output_dim}, groups={self.groups}, "
                f"active_groups={self.active_groups}, mode={self.mode!r}")
