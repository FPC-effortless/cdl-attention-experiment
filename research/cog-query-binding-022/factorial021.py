"""COG-BIND-022F: 2x2 query-role and value-readout controls on exact 021 memory.

Preserve 021 COG's prefix updates, query-state update, recurrent state, key
and value memory, packed input protocol and auxiliary support scoring. Change
only query-role composition, direct role-value output, or both.

No parsed key IDs, contributor positions, labels, role strings or generator
targets are passed to a model; all learned role gates are trained from outputs.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
import models as old

class RoleLocalEncoder(old.TokenQueryEncoder):
    """Reuses the historical token/positional/conv/projection path.

    Adds 16->2 learned soft role gates over local token features; pooled
    query output stays exactly the 021 computation.
    """
    def __init__(self, vocab_size, pad_id, max_length):
        super().__init__(vocab_size,pad_id,max_length)
        self.role_gate = nn.Linear(16,2)

    def forward_with_roles(self,tokens):
        if tokens.ndim!=2 or not 0<tokens.shape[1]<=self.max_length:
            raise ValueError("query tokens must have shape [B,L]")
        valid=tokens.ne(self.pad_id)
        pos=torch.arange(tokens.shape[1],device=tokens.device)
        x=self.embedding(tokens)+self.position(pos)[None]
        x=x*valid[...,None]
        x=F.gelu(self.conv(x.transpose(1,2))).transpose(1,2)
        mean=(x*valid[...,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        maximum=x.masked_fill(~valid[...,None],-torch.inf).amax(1)
        maximum=torch.where(valid.any(1,keepdim=True),maximum,torch.zeros_like(maximum))
        pooled=self.norm(self.projection(torch.cat((mean,maximum),-1)))
        # Both role gates see the same tokens; neither receives a parsed role ID.
        weights=self.role_gate(x).sigmoid()*valid[...,None]
        denominator=weights.sum(1).clamp_min(1e-6)
        role_mean=torch.einsum("blr,bld->brd",weights,x)/denominator[...,None]
        # Reweight local evidence rather than assigning a known role position.
        role_max=(x[:,:,None,:]*weights[...,None]).masked_fill(~valid[...,None,None],-torch.inf).amax(1)
        features=torch.cat((role_mean,role_max),-1)
        roles=self.norm(self.projection(features))
        return pooled,roles

    def forward(self,tokens):
        pooled,_=self.forward_with_roles(tokens)
        return pooled

class MessageCogBlock(old.CogDirectBlock):
    """Identical query update; optional role-specific address substitution."""
    def query_messages(self,state,query,role_queries=None):
        updated,u,_=self.step(query,state)
        if role_queries is None:
            reads=F.normalize(self.readaddr(u).reshape(-1,2,self.kd),dim=-1)
        else:
            role_u=self.norm(role_queries)
            all_addr=self.readaddr(role_u).reshape(-1,2,2,self.kd)
            # Reuse original head-specific half of the readaddr projection.
            reads=F.normalize(torch.stack((all_addr[:,0,0],all_addr[:,1,1]),dim=1),dim=-1)
        messages=torch.einsum("brk,bkv->brv",reads,updated["matrix"])
        recurrent=updated["recurrent"]
        c=u+recurrent
        x=query+self.out(recurrent+self.combine(c).sigmoid()*self.direct(messages.flatten(-2)))
        hidden=x+self.ff(self.norm2(x))
        return hidden,reads,messages

class FactorialCog(old.QueryModel):
    """Original 021 memory with role-gate and/or direct-value readout ablations."""
    def __init__(self,vocab_size,ff,role_split=False,direct_value=False):
        super().__init__("cog",vocab_size,0,64,ff)
        self.role_split=role_split
        self.direct_value=direct_value
        self.block=MessageCogBlock(ff)
        if role_split:
            self.query_encoder=RoleLocalEncoder(vocab_size,0,64)
        if direct_value:
            # The historical 'read' weights remain for exact source parity,
            # but are dormant in the direct-value arm: account active params.
            self.role_value_head=nn.Linear(self.block.vd,old.VALUE_COUNT)

    def query_with_messages(self,state,tokens):
        if self.role_split:
            pooled,roles=self.query_encoder.forward_with_roles(tokens)
            token_type=self.typ.weight[1]
            query=pooled+token_type
            roles=roles+token_type
        else:
            query=self.encode_query(tokens)
            roles=None
        return self.block.query_messages(state,query,roles)

    def _fused_outputs(self,hidden,messages):
        out=self._outputs(hidden)
        if self.direct_value:
            out["values"]=self.role_value_head(messages)
        return out

    def answer(self,state,tokens):
        hidden,_,messages=self.query_with_messages(state,tokens)
        return self._fused_outputs(hidden,messages)

    def forward(self,k,v,tokens):
        state,source_keys=self.block.prefix(self._records(k,v),None,collect=True)
        hidden,reads,messages=self.query_with_messages(state,tokens)
        out=self._fused_outputs(hidden,messages)
        out["support"]=10*torch.einsum("brd,bnd->brn",reads,source_keys)
        return out

def make_control(name,seed,vocab_size):
    configs={
        "pooled_merged":(False,False),
        "role_split_only":(True,False),
        "direct_value_only":(False,True),
        "role_and_value":(True,True),
    }
    if name not in configs:raise ValueError(f"unknown factorial arm: {name}")
    original=old.make_model("cog",seed,vocab_size)
    role,direct=configs[name]
    result=FactorialCog(vocab_size,original.ff,role_split=role,direct_value=direct)
    missing,extra=result.load_state_dict(original.state_dict(),strict=False)
    expect=set()
    if role:expect.update(("query_encoder.role_gate.weight","query_encoder.role_gate.bias"))
    if direct:expect.update(("role_value_head.weight","role_value_head.bias"))
    if set(missing)!=expect or extra:
        raise RuntimeError(f"unexpected parameter mismatch: missing {missing}, extra {extra}")
    if abs(old.parameter_count(result)-old.parameter_count(original))>0.01*old.parameter_count(original):
        raise RuntimeError("parameter match >1%")
    # Caller must distinguish active params from total (dormant old 'read').
    return result
