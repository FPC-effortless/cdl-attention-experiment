"""Optional patch for the audited expanded COG-040 HH layer."""
from functools import lru_cache
import inspect
from pathlib import Path
from types import MethodType
from checkpoint_adapter import sha

SOURCE_SHA = "eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8"

def _once(src, old, new):
    if src.count(old) != 1:
        raise RuntimeError(f"Unexpected COG-040 source: {old}")
    return src.replace(old, new)

@lru_cache(maxsize=None)
def _patched(base, expanded):
    source = Path(inspect.getsourcefile(base))
    if sha(source) != SOURCE_SHA:
        raise ValueError("Wrong native COG source revision")
    # Match the four transformations of the pinned checkpoint factory.
    from textwrap import dedent
    code = dedent(inspect.getsource(base))
    for old, new in (
        ("32,8) if state", "32,self.payload.out_features) if state"),
        ("s[:,:8],s[:,8:]", "s[:,:8,:8],s[:,8:]"),
        ("msg=msg*(rd+w)+mb", "msg=torch.nn.functional.pad(msg*(rd+w),(0,self.payload.out_features-8))+mb"),
        ("torch.cat((ns,nb),1)", "torch.cat((torch.nn.functional.pad(ns,(0,self.payload.out_features-8)),nb),1)"),
    ):
        code = _once(code, old, new)
    # Native writer and write-through read keep the original address.
    # At read-only positions, add residual scores from the otherwise unused
    # first eight rows of the existing per-layer background read projection.
    code = _once(code,
        "msg=(a.unsqueeze(-1)*seq).sum(-2);k=F.normalize(self.address(u)[...,8:],dim=-1);q=F.normalize(self.readaddr(u)[...,8:],dim=-1);",
        """read_scores=self.readaddr(u)
    reader=hard((key+self.slot_mix*read_scores[...,:8]).softmax(-1))
    chosen=a+rd*(reader-a)
    msg=(chosen.unsqueeze(-1)*seq).sum(-2)
    k=F.normalize(self.address(u)[...,8:],dim=-1);q=F.normalize(read_scores[...,8:],dim=-1);""")
    ns = dict(expanded.__globals__)
    exec(compile(code, str(source) + ":slot_route", "exec"), ns)
    return ns["forward"]

def _forward(layer, *args, **kwargs):
    original, candidate = layer._slot_forwards
    return (original if layer.slot_mix == 0.0 else candidate)(layer, *args, **kwargs)

def install(model):
    if model.kinds != "HH" or model.with_side:
        raise ValueError("Needs the pinned two-layer expanded HH model")
    for layer in model.core.blocks:
        cls = type(layer)
        if cls.__name__ != "Expanded" or layer.payload.out_features != 32 or hasattr(layer, "_slot_forwards"):
            raise ValueError("Expected an unpatched expanded checkpoint layer")
        old = cls.forward
        layer._slot_forwards = (old, _patched(cls.__mro__[1].forward, old))
        layer.slot_mix = 0.0
        layer.forward = MethodType(_forward, layer)
    return model

def set_mix(model, value):
    if not 0.0 <= value <= 1.0:
        raise ValueError("slot mix outside [0,1]")
    for layer in model.core.blocks:
        if not hasattr(layer, "_slot_forwards"):
            raise ValueError("Slot patch not installed")
        layer.slot_mix = float(value)

def compact_carry(state):
    """Detach backing storage from scan views, preserving values and autograd."""
    layers, last = state
    def own(t):
        if (t.storage_offset() != 0 or
                t.untyped_storage().nbytes() != t.numel() * t.element_size()):
            return t.contiguous().clone()
        return t
    return ([(own(recurrent), own(memory)) for recurrent, memory in layers], own(last))

def stream(model, x, state=None):
    """Use this same entry point for both native COG arms."""
    logits, state = model(x, state=state, carry=True)
    return logits, compact_carry(state)
