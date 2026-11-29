"""Load the pooled-panel candidate or the independently tested interpolated candidate."""
from study031 import ROOT, SEEDS, install, winner_model, torch
def load_candidate(seed,variant='joint'):
    if seed not in SEEDS or variant not in ('joint','interpolated'):
        raise ValueError('Expected a COG-029 seed and joint or interpolated variant')
    model=winner_model(seed,'prefix')
    def update(tag):return torch.load(ROOT/f'update-{seed}-{tag}.pt',weights_only=True)
    if variant=='joint':
        state=update('1-1');scope=1.
    else:
        left,right=update('0-1'),update('1-0')
        state={k:torch.lerp(v,right[k],.5) for k,v in left.items()};scope=.5
    model.load_state_dict(state,strict=False)
    coef=torch.load(ROOT/f'scope-{seed}.pt',weights_only=True)
    install(model,coef,scope,0)
    return model.eval()
