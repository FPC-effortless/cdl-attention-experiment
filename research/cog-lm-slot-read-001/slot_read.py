"""An opt-in contextual read address for the existing fixed TRI slot bank."""
import hashlib
import inspect
from pathlib import Path
import textwrap
import types

PIN = '5a0602df385663a169e853847c09a1fbe16cb914'

def add_slot_reader(parent, model, *, source='history', layer=0):
    import torch
    from torch import nn
    from torch.nn import functional as F
    if source not in ('history','local'): raise ValueError(source)
    raw=Path(parent.__file__).read_bytes()
    if hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()!=PIN: raise ValueError('Wrong parent')
    b=model.blocks[layer]
    if type(b) is not parent.Native or hasattr(b,'slot_reader'): raise ValueError('Expected unmodified native block')
    before=textwrap.dedent(inspect.getsource(parent.Native.forward))
    seam='    msg=(addr.unsqueeze(-1)*seq).sum(-2)*(rd+w)'
    if before.count(seam)!=1:raise ValueError('Wrong slot read seam')
    new=seam+"""
    read_input = r if self.slot_reader_source == 'history' else z.tanh()
    read_scores = key + self.slot_reader(F.layer_norm(read_input,(self.d,)))
    read_addr = hard(read_scores.softmax(-1))
    msg = msg + ((read_addr-addr).unsqueeze(-1)*seq).sum(-2)*rd
"""
    scope={}
    exec(compile(before.replace(seam,new),'slot_read_internal','exec'),vars(parent),scope)
    # Only the content read route changes. Existing write step and bandwidth are intact.
    b.slot_reader=nn.Linear(b.d,parent.SLOTS,bias=False,device=b.norm.weight.device,dtype=b.norm.weight.dtype)
    nn.init.zeros_(b.slot_reader.weight)
    b.slot_reader_source=source
    b.forward=types.MethodType(scope['forward'],b)
    return b.slot_reader
