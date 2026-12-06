"""Deployable frozen-head repairs without diagnostic history or oracle inputs.

This is an experimental inference adapter, not a promoted architecture.  The
matrix-only query mechanism changes inference behavior; it is not a numerical
optimization.  Original model objects and checkpoint tensors remain unchanged.
"""
from __future__ import annotations

import copy
from pathlib import Path
import sys

import torch
from torch import Tensor
from torch.nn import functional as F

PARENT = Path(__file__).resolve().parents[1] / "cog-query-supervision-021"
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))
from models import CogDirectBlock  # noqa: E402


class MatrixOnlyNoQueryWriteBlock(CogDirectBlock):
    """Keep the original query recurrent update; read the prefix matrix.

    The original ``step`` still executes exactly, including its discarded
    query matrix update.  This deliberately isolates a mechanism and does not
    claim the cost savings of an unimplemented optimized no-write kernel.
    No keys, values, histories, contributor positions, or labels are retained
    beyond the original bounded matrix/recurrent state.
    """

    def query(self, state, query):
        updated, u, _ = self.step(query, state)
        reads = F.normalize(self.readaddr(u).reshape(-1, 2, self.kd), dim=-1)
        messages = torch.einsum("brk,bkv->brv", reads, state["matrix"])
        recurrent = updated["recurrent"]
        c = u + recurrent
        x = query + self.out(
            recurrent + self.combine(c).sigmoid() * self.direct(messages.flatten(-2))
        )
        return x + self.ff(self.norm2(x)), reads


@torch.no_grad()
def apply_repair(original, deltaW: Tensor | None = None, matrix_only: bool = False):
    """Return an isolated model with a local read-head update, if supplied.

    ``deltaW`` is the [16,33] update to concatenated [weight | bias].  Addition
    is performed in FP64 and then rounded once to the original parameter
    dtype; fitting/selection code should evaluate these actual parameters.
    Only ``read.weight`` and ``read.bias`` may change numerically.  Matrix-only
    mode additionally changes the query mechanism but retains identical block
    parameter values and names.  No gradient history is created.
    """
    if getattr(original, "family", None) != "cog":
        raise ValueError("apply_repair is restricted to the frozen COG family")
    if original.read.weight.shape != (16, 32) or original.read.bias.shape != (16,):
        raise ValueError("expected the frozen 32-to-16 read head with bias")
    if deltaW is not None:
        if not isinstance(deltaW, Tensor) or deltaW.shape != (16, 33):
            raise ValueError("deltaW must have shape [16,33]")
        if not deltaW.is_floating_point() or not torch.isfinite(deltaW).all():
            raise ValueError("deltaW must be finite and floating point")
    result = copy.deepcopy(original)
    if matrix_only:
        # Preserve caller RNG and all tensor values while selecting a named,
        # serializable mechanism.  This adds no parameters or inference state.
        with torch.random.fork_rng(devices=[]):
            block = MatrixOnlyNoQueryWriteBlock(original.ff)
        reference = next(original.block.parameters())
        block.to(device=reference.device, dtype=reference.dtype)
        block.load_state_dict(original.block.state_dict(), strict=True)
        for name, parameter in block.named_parameters():
            parameter.requires_grad_(dict(original.block.named_parameters())[name].requires_grad)
        block.train(original.block.training)
        result.block = block
    if deltaW is not None:
        delta64 = deltaW.detach().to(device=result.read.weight.device, dtype=torch.float64)
        result.read.weight.copy_((original.read.weight.double() + delta64[:, :32]).to(result.read.weight.dtype))
        result.read.bias.copy_((original.read.bias.double() + delta64[:, 32]).to(result.read.bias.dtype))
    result.repair_matrix_only = bool(matrix_only)
    return result
