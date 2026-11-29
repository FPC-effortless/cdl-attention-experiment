"""Reconstruct the selected autonomous endpoint-veto candidate for CPU inference."""
from dual032 import ROOT, SEEDS, install, model, torch, json
def load_candidate032(seed):
    if seed not in SEEDS:
        raise ValueError(f'Expected a COG-031 seed in {SEEDS}')
    m=model(seed)
    style,threshold=json.loads((ROOT/'dual-choice.json').read_text())['best'].split('-')
    coeff=torch.load(ROOT/f'dual-{seed}.pt',weights_only=True)
    install(m,coeff,float(threshold),style)
    return m.eval()

def load_selective032(seed):
    from selective032 import conditional
    if seed not in SEEDS:
        raise ValueError(f'Expected a COG-031 seed in {SEEDS}')
    m=model(seed)
    t=float(json.loads((ROOT/'sel-choice.json').read_text())['best'])
    co=torch.load(ROOT/f'dual-{seed}.pt',weights_only=True)
    conditional(m,co[:1],t)
    return m.eval()

def load_assertion032(seed):
    from assert032 import mask
    if seed not in SEEDS:
        raise ValueError(f'Expected a COG-031 seed in {SEEDS}')
    m=model(seed)
    mode,t=json.loads((ROOT/'assert-choice.json').read_text())['best'].split('-')
    mask(m,torch.load(ROOT/f'assert-{seed}.pt',weights_only=True),float(t),mode)
    return m.eval()
