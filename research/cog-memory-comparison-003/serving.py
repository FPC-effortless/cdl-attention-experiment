"""Use the memory comparison with the previously checked compact-state handoff."""
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
from model import hidden
HERE=Path(__file__).resolve().parent
PREVIOUS=next(p for p in (HERE.parent/'cog040_native_sparse_002',HERE.parent/'cog-native-sparse-002') if p.is_dir())
sys.path.insert(0,str(PREVIOUS))
from state_compaction import compact_state

def advance(model,tokens,state=None):
    """Call in inference_mode; replace the previous state reference with this one."""
    features,new_state=hidden(model,tokens,state)
    logits=F.linear(features[:,-1],model.core.emb.weight)
    return logits,compact_state(new_state)

def load_fit(path,source_checkpoint,device='cpu'):
    """Reconstruct an explicitly identified continuation, never the source optimizer."""
    from train import make_model
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    identity=checkpoint['identity']
    model,_=make_model(identity['arm'],source_checkpoint,identity['initialization_seed'])
    for layer in model.core.blocks:
        if getattr(layer,'comparison',None) is not None:
            layer.comparison.projection=identity['pair_projection']
    model.load_state_dict(checkpoint['model'],strict=True)
    return model.to(device).eval(),identity
