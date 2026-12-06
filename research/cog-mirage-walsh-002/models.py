"""Controlled channel-mixer and additive-memory variants of the recovered HH.

The native HH/A0 implementation and GeoBus are imported unchanged from the
source-pinned PR167 parent tree.  Only the specified FFNs are replaced.  The
combined candidates add the existing slow recurrence and delayed cross-layer
bus; they are hypotheses, not validated improvements.  There are no preset
entity identities, gold roles, or additional attention blocks in COG arms.
"""

from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F


_SOURCE_ROOT = Path(__file__).resolve().parents[1] / "cog-geo-fusion" / "cog_geo_fusion_002"


def _load_source(name: str, filename: str):
    """Use private module names so unrelated files named model.py cannot win."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _SOURCE_ROOT / filename)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load recovered source: {filename}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # Required by dataclass type resolution/pickling.
    spec.loader.exec_module(module)
    return module


_native = _load_source("_cog_walsh002_native", "model.py")
_fusion = _load_source("_cog_walsh002_fusion", "fusion.py")
D = _native.D
NativeLM = _native.NativeLM
GeoBus = _fusion.GeoBus
BusState = _fusion.BusState

ARMS = (
    "native", "walsh", "band", "dense_small", "transformer",
    "native_slow", "walsh_slow", "band_slow",
    "native_cross", "native_geo", "combined_cross", "combined_geo",
)


@contextmanager
def _seeded_cpu(seed: int):
    """Isolate CPU construction without consuming callers' RNG state."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed % (2**63 - 1))
        yield


def sequency_permutation(width: int) -> torch.Tensor:
    if width < 1 or width & (width - 1):
        raise ValueError("Walsh width must be a positive power of two")
    bits = width.bit_length() - 1
    if bits == 0:
        return torch.zeros(1, dtype=torch.long)
    return torch.tensor(
        [int(f"{j ^ (j >> 1):0{bits}b}"[::-1], 2) for j in range(width)],
        dtype=torch.long,
    )


def walsh(x: torch.Tensor, permutation: torch.Tensor | None = None) -> torch.Tensor:
    """Orthonormal sequency-ordered Walsh transform on channels only.

    W[j,k] = (-1)**popcount(reverse_bits(gray(j)) & k) / sqrt(width).
    This ordering is symmetric, so the same operation is its inverse.
    """
    width = x.shape[-1]
    if width < 1 or width & (width - 1):
        raise ValueError("Walsh width must be a positive power of two")
    if permutation is None:
        permutation = sequency_permutation(width).to(x.device)
    if permutation.shape != (width,):
        raise ValueError("Walsh permutation has the wrong width")
    stride = 1
    while stride < width:
        left, right = x.reshape(*x.shape[:-1], -1, 2, stride).unbind(-2)
        x = torch.stack((left + right, left - right), dim=-2).flatten(-3)
        stride *= 2
    return x.index_select(-1, permutation) / math.sqrt(width)


class Band(nn.Module):
    """Distinct weights per output channel, with zero-padded edge taps."""

    def __init__(self, width: int, taps: int):
        super().__init__()
        if taps < 1 or taps > width or taps % 2 != 1:
            raise ValueError("Band width must be odd and between 1 and channels")
        self.width = width
        self.taps = taps
        self.weight = nn.Parameter(torch.empty(width, taps))
        nn.init.normal_(self.weight, std=taps ** -0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        radius = self.taps // 2
        windows = F.pad(x, (radius, radius)).unfold(-1, self.taps, 1)
        return (windows * self.weight).sum(-1)


class BandedGLU(nn.Module):
    def __init__(self, width: int, taps: int, transformed: bool):
        super().__init__()
        self.gate = Band(width, taps)
        self.value = Band(width, taps)
        self.output = Band(width, taps)
        self.bias = nn.Parameter(torch.zeros(width))
        self.transformed = transformed
        # Both arms register the identical nontrainable buffer; only its use differs.
        self.register_buffer("permutation", sequency_permutation(width), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = walsh(x, self.permutation) if self.transformed else x
        gated = F.gelu(self.gate(u) + self.bias, approximate="tanh") * self.value(u)
        y = self.output(gated)
        return walsh(y, self.permutation) if self.transformed else y


class DenseSmall(nn.Module):
    """Narrow dense GEGLU with the same nominal fan-in initialization policy.

    At width 128/taps 17 this has 6,545 stored parameters, compared with
    6,656 in the banded mixer.  The 1.67% mixer difference is reported rather
    than hidden by adding unused parameters.
    """

    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(width, hidden)
        self.value = nn.Linear(width, hidden, bias=False)
        self.output = nn.Linear(hidden, width, bias=False)
        for module in (self.gate, self.value, self.output):
            nn.init.normal_(module.weight, std=module.in_features ** -0.5)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(F.gelu(self.gate(x), approximate="tanh") * self.value(x))


class SlowPath(nn.Module):
    """The existing Side's slow recurrence, without reflection machinery."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.inp = nn.Linear(D, 16)
        self.proj = nn.Linear(8, D, bias=False)
        retention = torch.tensor([.75, .75, .97, .97, .997, .997, .9999, .9999])
        self.register_buffer("retention", torch.logit(retention))
        # Starts as the corresponding unmodified core, then learns a contribution.
        nn.init.zeros_(self.proj.weight)

    def forward(self, h: torch.Tensor, state: torch.Tensor | None = None):
        z, gate = self.inp(self.norm(h)).chunk(2, dim=-1)
        slow, state = _native.scan(z.tanh(), (gate + self.retention).sigmoid(), state)
        return self.proj(slow), state


class AugmentedHH(nn.Module):
    """Preserve every native, slow and bus state across arbitrary boundaries.

    Bus reads see only previously completed blocks.  Current layer outputs are
    published after every layer has finished the block.  Thus the bus cannot
    leak a later token into an earlier token within a parallel block.
    """

    def __init__(self, native: nn.Module, slow: nn.ModuleList | None, bus: nn.Module | None):
        super().__init__()
        if native.kind != "HH" or native.with_side:
            raise ValueError("AugmentedHH requires the unchanged HH core")
        self.native = native
        self.slow = slow
        self.bus = bus

    def forward(self, x: torch.Tensor, state=None, carry: bool = False):
        if x.ndim != 2 or x.shape[1] < 1:
            raise ValueError("Expected a nonempty batch of token sequences")
        native_state = None if state is None else state["native"]
        slow_state = None if state is None else state["slow"]
        bus_state = None if state is None else state["bus"]
        outputs = []
        offset = 0
        while offset < x.shape[1]:
            size = x.shape[1] - offset
            if self.bus is not None:
                phase = 0 if bus_state is None else bus_state.phase
                size = min(size, self.bus.block - phase)
            h, last, auxiliary = self.native.local(
                x[:, offset:offset + size], self.native.core.emb,
                None if native_state is None else native_state[1],
            )
            if self.bus is not None and bus_state is None:
                bus_state = self.bus.initial(h)
            next_native, next_slow, publications = [], [], []
            for i, layer in enumerate(self.native.core.blocks):
                side = None
                if self.slow is not None:
                    side, s = self.slow[i](h, None if slow_state is None else slow_state[i])
                    next_slow.append(s)
                if self.bus is not None:
                    message = self.bus.read(i, h, bus_state)
                    side = message if side is None else side + message
                h, s = layer(
                    h, auxiliary, self.native.payload_map[i],
                    None if native_state is None else native_state[0][i], side,
                )
                next_native.append(s)
                if self.bus is not None:
                    publications.append(self.bus.collect(i, h))
            outputs.append(F.linear(self.native.core.norm(h), self.native.core.emb.weight))
            native_state = (next_native, last)
            slow_state = next_slow if self.slow is not None else None
            if self.bus is not None:
                bus_state = self.bus.advance(bus_state, publications, size)
            offset += size
        logits = torch.cat(outputs, dim=1)
        if carry:
            return logits, {"native": native_state, "slow": slow_state, "bus": bus_state}
        return logits


def build_model(arm: str, seed: int = 17, band: int = 17) -> nn.Module:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    if band < 1 or band > D or band % 2 != 1:
        raise ValueError("Band must be odd and between 1 and model width")
    # Construct exactly the same inherited HH before changing any selected FFN.
    with _seeded_cpu(seed):
        native = NativeLM("A0" if arm == "transformer" else "HH")
    mixer = "walsh" if arm.startswith("combined_") else arm.split("_")[0]
    if arm == "dense_small":
        mixer = "dense_small"
    if mixer in ("walsh", "band", "dense_small"):
        for i, layer in enumerate(native.core.blocks):
            # Identical bands across Walsh/Band and their respective extensions.
            with _seeded_cpu(seed + 100_003 + i):
                layer.ff = (DenseSmall(D, band) if mixer == "dense_small"
                            else BandedGLU(D, band, mixer == "walsh"))
    use_slow = arm.endswith("_slow") or arm.startswith("combined_")
    bus_mode = arm.rsplit("_", 1)[-1] if arm.endswith(("_cross", "_geo")) else None
    slow = None
    if use_slow:
        slow = nn.ModuleList()
        for i in range(len(native.core.blocks)):
            with _seeded_cpu(seed + 200_003 + i):
                slow.append(SlowPath())
    bus = None
    if bus_mode is not None:
        with _seeded_cpu(seed + 300_007):
            bus = GeoBus(d=D, layers=len(native.core.blocks), mode=bus_mode)
    model = AugmentedHH(native, slow, bus) if use_slow or bus is not None else native
    model.experiment_arm = arm
    model.experiment_seed = seed
    model.experiment_band = band
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def parameter_breakdown(model: nn.Module) -> dict[str, int]:
    core = model.native if isinstance(model, AugmentedHH) else model
    mixer = sum(count_parameters(layer.ff) for layer in core.core.blocks)
    inactive_edge_taps = sum(
        3 * (layer.ff.gate.taps // 2) * (layer.ff.gate.taps // 2 + 1)
        for layer in core.core.blocks if isinstance(layer.ff, BandedGLU)
    )
    slow = count_parameters(model.slow) if isinstance(model, AugmentedHH) and model.slow is not None else 0
    bus = count_parameters(model.bus) if isinstance(model, AugmentedHH) and model.bus is not None else 0
    return {
        "total": count_parameters(model),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "mixer": mixer,
        "mixer_inactive_edge_taps": inactive_edge_taps,
        "mixer_effective": mixer - inactive_edge_taps,
        "inherited_nonmixer": count_parameters(core) - mixer,
        "slow": slow,
        "bus": bus,
    }
