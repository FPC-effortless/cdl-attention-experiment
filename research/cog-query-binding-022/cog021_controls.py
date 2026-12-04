"""Source-preserving 021 COG causal controls: no-query-write and stable source keys.

Each arm is identical to the original 021 COG model, including parameter
tensor names/count and initial weights, except for exactly one specified
operation. A fresh trained fit is needed for a scientific mechanism ranking.
Frozen-checkpoint interventions are diagnostics, not evidence of learned
capability. Never feed parsed query fields or contributor IDs to forward.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
import models as old

class ControlBlock(old.CogDirectBlock):
    def __init__(self,ff, no_query_write=False):
        super().__init__(ff)
        self.no_query_write=no_query_write

    def source_step(self,h,state,source_key):
        """Only source-address computation differs from 021's original step."""
        u=self.norm(h)
        z,a=self.inp(u).chunk(2,-1)
        a=.5+.49*a.sigmoid()
        a=a.unflatten(-1,(old.WIDTH//2,2)).mean(-1,keepdim=True)
        a=a.expand(-1,old.WIDTH//2,2).flatten(-2)
        recurrent=a*state["recurrent"]+(1-a)*z.tanh()
        key=F.normalize(self.address(self.norm(source_key)),dim=-1)
        value,beta=self.payload(u).tanh(),self.write(u).sigmoid()
        error=value-torch.einsum("bk,bkv->bv",key,state["matrix"])
        matrix=state["matrix"]+(beta*key).unsqueeze(-1)*error.unsqueeze(-2)
        return {"recurrent":recurrent,"matrix":matrix},u,key

    def prefix(self,h,state,collect,source_keys=None):
        if source_keys is None:
            return super().prefix(h,state,collect)
        state=self.initial(h[:,0]) if state is None else state
        keys=[]
        for i in range(h.shape[1]):
            state,_,key=self.source_step(h[:,i],state,source_keys[:,i])
            if collect:keys.append(key)
        return state,(torch.stack(keys,1) if collect else None)

    def query(self,state,query):
        if not self.no_query_write:
            return super().query(state,query)
        # Same exact addressing and decoding as historical 021, but the
        # ephemeral query step DOES NOT update recurrent or matrix state.
        u=self.norm(query)
        reads=F.normalize(self.readaddr(u).reshape(-1,2,self.kd),dim=-1)
        message=torch.einsum("brk,bkv->brv",reads,state["matrix"])
        recurrent=state["recurrent"]
        c=u+recurrent
        x=query+self.out(recurrent+self.combine(c).sigmoid()*self.direct(message.flatten(-2)))
        return x+self.ff(self.norm2(x)),reads

class ControlledCog(old.QueryModel):
    def __init__(self,seed,vocab_size,ff,stable_address=False,no_query_write=False):
        super().__init__("cog",vocab_size,0,64,ff)
        self.stable_address=stable_address
        self.block=ControlBlock(ff,no_query_write=no_query_write)

    def _prefix_with_keys(self,k,v,state,collect):
        records=self._records(k,v)
        if self.stable_address:
            source=self.key(k)+self.typ.weight[0]
        else:source=None
        return self.block.prefix(records,state,collect,source_keys=source)

    def encode_prefix(self,k,v,state=None):
        s,_=self._prefix_with_keys(k,v,state,collect=False)
        return s

    def forward(self,k,v,tokens):
        s,keys=self._prefix_with_keys(k,v,None,collect=True)
        hidden,reads=self.block.query(s,self.encode_query(tokens))
        out=self._outputs(hidden)
        out["support"]=10*torch.einsum("brd,bnd->brn",reads,keys)
        return out

def make_control(kind,seed,vocab_size):
    if kind not in ("no_query_write","stable_source_address","both"):
        raise ValueError(f"Unknown 021 control {kind}")
    original=old.make_model("cog",seed,vocab_size)
    control=ControlledCog(seed,vocab_size,original.ff,
                          stable_address=kind in ("stable_source_address","both"),
                          no_query_write=kind in ("no_query_write","both"))
    # All tensors and parameter counts must match the pinned 021 source.
    control.load_state_dict(original.state_dict(),strict=True)
    if old.parameter_count(control)!=old.parameter_count(original):
        raise RuntimeError("Source-preserving ablation accidentally changed parameters")
    return control
