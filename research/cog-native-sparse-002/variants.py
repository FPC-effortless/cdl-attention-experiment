"""Independent routing and dispatch switches within the existing COG FFN."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
REFERENCE=next(p for p in (HERE.parent/'cog040_native_sparse_impl',HERE.parent/'cog-native-sparse-001') if p.is_dir())
sys.path.insert(0,str(REFERENCE))
from checkpoint_adapter import load_reference, hidden, state_bytes, leaves, DEFAULT_CHECKPOINT
from dispatch import OptimizedGroupedCogFFN
from routing import route_scores, soft_balance_loss

class RoutingVariant(OptimizedGroupedCogFFN):
    routing_mode='selected_softmax'
    def _route_flat(self, flat):
        result=route_scores(self.router(flat),self.active_groups,mode=self.routing_mode,
                            coefficient_dtype=flat.dtype)
        return result['indices'],result['coefficients']

def convert(model, k=2, routing='selected_softmax', dispatch='reference'):
    for i,block in enumerate(model.core.blocks):
        block.ff=RoutingVariant.from_sequential(block.ff,groups=10,mode='routed',
            active_groups=k,router_seed=40040+i,dispatch=dispatch)
        block.ff.routing_mode=routing
    return model
