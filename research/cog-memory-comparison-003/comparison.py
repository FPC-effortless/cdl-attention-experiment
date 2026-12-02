"""Bounded temporary memory-read comparison inside native COG.

The parent layer supplies two causal associative reads and two causal direct-slot
reads. This module owns their queries, common projection and nonlinear readout.
It adds no recurrent state, token-history cache, writes or external architecture.
Zero-initialized output projections make its returned residual exactly zero for
finite inputs at construction. Query/comparator task gradients are consequently
zero at that initialization; output projections can learn first.
"""
from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class MemoryComparison(nn.Module):
    """Four memory rows: associative 0/1, then projected direct-slot 0/1.

    ``context(u,r)`` returns [...,32]. ``queries(c)`` returns normalized
    associative queries [...,2,24] and differentiable slot probabilities
    [...,2,8]. ``assemble`` projects two slot payloads from 8 to 32 features
    before concatenating them with the two associative payloads. ``combine``
    returns [...,64], for the parent COG residual path.

    Modes:
      pooled: mean the four rows and apply one zero-initialized linear map.
      independent: shared nonlinear processing of each row separately, plus
        a zero-initialized linear map of the ordered flattened readout table.
      pairs: shared nonlinear processing of selected directed pairs, plus the
        same ordered flattened-table path as independent mode.

    Pooled differs in raw-content parameterization from independent/pairs; it is
    a strict mean-pooling control, not a parameter-matched comparator control.
    ``linear`` is an extra control with the identical flattened content path and
    no nonlinear branch. No attention over token positions is implemented here.
    """

    MODES = frozenset(('pooled', 'linear', 'independent', 'pairs'))
    PAIR_SETS = frozenset(('all', 'cycle'))
    rows = 4
    read_width = 32
    context_width = 32
    tag_width = 4
    model_width = 64

    PROJECTIONS = frozenset(('concatenated','factorized'))

    def __init__(self, mode='pairs', pair_set='all', *, projection='concatenated',device=None, dtype=None):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f'mode must be one of {sorted(self.MODES)}')
        if pair_set not in self.PAIR_SETS:
            raise ValueError(f'pair_set must be one of {sorted(self.PAIR_SETS)}')
        if projection not in self.PROJECTIONS:
            raise ValueError(f'projection must be one of {sorted(self.PROJECTIONS)}')
        self.mode = mode
        self.pair_set = pair_set
        self.projection = projection
        kwargs = {'device':device, 'dtype':dtype}
        self.context_net = nn.Sequential(nn.Linear(128,32,**kwargs), nn.GELU())
        self.assoc_query = nn.Linear(32,48,**kwargs)
        self.slot_query = nn.Linear(32,16,**kwargs)
        self.slot_projection = nn.Linear(8,32,bias=False,**kwargs)
        if mode in ('independent','pairs'):
            self.tags = nn.Parameter(torch.empty(4,4,**kwargs))
            nn.init.normal_(self.tags, std=0.02)
        else:
            # No dormant tag parameters in the linear-only controls.
            self.register_parameter('tags',None)
        raw_width = 32 if mode == 'pooled' else 128
        self.read_out = nn.Linear(raw_width,64,bias=False,**kwargs)
        nn.init.zeros_(self.read_out.weight)
        if mode in ('independent','pairs'):
            feature_width = 68 if mode == 'independent' else 168
            self.relation_net = nn.Sequential(nn.Linear(feature_width,32,**kwargs),
                                              nn.GELU(),nn.Linear(32,32,**kwargs))
            self.relation_out = nn.Linear(32,64,bias=False,**kwargs)
            nn.init.zeros_(self.relation_out.weight)
        else:
            self.relation_net = None
            self.relation_out = None
        edges = ([(i,j) for i in range(4) for j in range(4) if i != j]
                 if pair_set == 'all' else [(0,1),(1,2),(2,3),(3,0)])
        self.register_buffer('edge_index',torch.tensor(edges,dtype=torch.long,device=device))

    def context(self, u:Tensor, r:Tensor) -> Tensor:
        if u.shape != r.shape or u.ndim < 1 or u.shape[-1] != 64:
            raise ValueError('u and r must have identical shape ending in 64')
        return self.context_net(torch.cat((u,r),dim=-1))

    def queries(self, c:Tensor) -> Tuple[Tensor,Tensor]:
        if c.ndim < 1 or c.shape[-1] != 32:
            raise ValueError('context must end in 32 features')
        q = self.assoc_query(c).reshape(*c.shape[:-1],2,24)
        # Match the existing native key/query normalization convention. Near-zero
        # norms use PyTorch's epsilon convention and need not yield a unit vector.
        q = F.normalize(q,dim=-1,eps=1e-12)
        slot = self.slot_query(c).reshape(*c.shape[:-1],2,8)
        p = F.softmax(slot,dim=-1)
        return q,p

    def assemble(self, associative:Tensor, slots:Tensor) -> Tensor:
        if (associative.ndim < 2 or associative.shape[-2:] != (2,32)
                or slots.shape[-2:] != (2,8)
                or slots.shape[:-2] != associative.shape[:-2]):
            raise ValueError('expected matching leading dims with associative [...,2,32] and slots [...,2,8]')
        return torch.cat((associative,self.slot_projection(slots)),dim=-2)

    def _validate_table(self, table:Tensor, c:Tensor):
        if (table.ndim < 2 or table.shape[-2:] != (4,32)
                or c.shape != (*table.shape[:-2],32)):
            raise ValueError('table must be [...,4,32] and context [...,32]')

    def pair_features(self, table:Tensor, c:Tensor) -> Tensor:
        """Construct only configured directed pairs, shape [...,P,168]."""
        self._validate_table(table,c)
        if self.tags is None:
            raise ValueError('linear-only controls do not allocate relation tags')
        i,j = self.edge_index.unbind(-1)
        bi,bj = table.index_select(-2,i),table.index_select(-2,j)
        leading = table.shape[:-2]
        count = self.edge_index.shape[0]
        ci = c.unsqueeze(-2).expand(*leading,count,32)
        ti = self.tags.index_select(0,i).expand(*leading,count,4)
        tj = self.tags.index_select(0,j).expand(*leading,count,4)
        return torch.cat((bi,bj,bi-bj,bi*bj,ci,ti,tj),dim=-1)

    def independent_features(self, table:Tensor, c:Tensor) -> Tensor:
        self._validate_table(table,c)
        if self.tags is None:
            raise ValueError('linear-only controls do not allocate relation tags')
        leading = table.shape[:-2]
        ctx = c.unsqueeze(-2).expand(*leading,4,32)
        tags = self.tags.expand(*leading,4,4)
        return torch.cat((table,ctx,tags),dim=-1)

    def relationship_vectors(self, table:Tensor, c:Tensor) -> Tensor:
        """Expose unpooled vectors for tests/diagnostics; no recurrent storage."""
        if self.mode not in ('independent','pairs'):
            raise ValueError('this mode has no nonlinear relation branch')
        if self.mode=='pairs' and self.projection=='factorized':
            preactivation=self.factorized_pair_projection(table,c)
            return self.relation_net[2](self.relation_net[1](preactivation))
        features = (self.pair_features(table,c) if self.mode=='pairs'
                    else self.independent_features(table,c))
        return self.relation_net(features)

    def factorized_pair_projection(self, table:Tensor, c:Tensor) -> Tensor:
        """Algebraically identical first relation Linear without [...,P,168].

        Linear terms in bi,bj and bi-bj share row projections; context and tags
        are projected before pair gathering. Only the product term is projected
        per selected pair. Weights/biases and their autograd paths are unchanged.
        Floating-point operation ordering differs from concatenated evaluation.
        This is not used by pooled/linear/independent modes.
        """
        if self.mode!='pairs':
            raise ValueError('factorized pair projection requires pairs mode')
        self._validate_table(table,c)
        weight=self.relation_net[0].weight
        wa,wb,wd,wp,wc,wti,wtj=weight.split((32,32,32,32,32,4,4),dim=-1)
        i,j=self.edge_index.unbind(-1)
        source=F.linear(table,wa+wd).index_select(-2,i)
        destination=F.linear(table,wb-wd).index_select(-2,j)
        product=table.index_select(-2,i)*table.index_select(-2,j)
        pair_product=F.linear(product,wp)
        context=F.linear(c,wc).unsqueeze(-2)
        source_tags=F.linear(self.tags,wti).index_select(0,i)
        destination_tags=F.linear(self.tags,wtj).index_select(0,j)
        return (source+destination+pair_product+context+source_tags+destination_tags
                +self.relation_net[0].bias)

    def combine(self, table:Tensor, c:Tensor) -> Tensor:
        self._validate_table(table,c)
        content = table.mean(dim=-2) if self.mode=='pooled' else table.flatten(-2)
        result = self.read_out(content)
        if self.relation_net is not None:
            vectors = self.relationship_vectors(table,c)
            result = result + self.relation_out(vectors.mean(dim=-2))
        return result

    def forward(self, table:Tensor, c:Tensor) -> Tensor:
        return self.combine(table,c)

    def extra_repr(self):
        return (f'mode={self.mode!r}, pair_set={self.pair_set!r}, '
                f'projection={self.projection!r}, rows=4, read_width=32')
