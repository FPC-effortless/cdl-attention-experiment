"""Bundle the learned clause models with their complete COG-033 parent checkpoint."""
from checkpoint034 import *
from gain034 import load_gain
from limit034 import limited,LimitedGainLayer
def rebuild(path,variant='pooled'):
    from checkpoint033 import load_checkpoint
    from framelayer import FrameLayer
    from distilledlayer import DistilledFrameLayer
    from residuallayer import ResidualLayer
    from residual034 import Residual,Fix
    from gainlayer import GainLayer
    pkg=torch.load(path,weights_only=True,map_location='cpu')
    # The COG-033 loader needs only tensor weights. Use an in-memory file.
    import io
    buf=io.BytesIO();torch.save(pkg['base'],buf);buf.seek(0);parent=load_checkpoint(buf).m
    if variant=='residual':
        m=Residual.__new__(Residual);nn.Module.__init__(m);m.m=parent;l=m.layer;l.__class__=ResidualLayer
        cue,cut=pkg['reschoice'].split('-');l.fix=Fix(int(cue));l.fix.load_state_dict(pkg['resweights']);l.cut=float(cut);l.collect=False;l.use_residual=True
    else:
        if variant not in ('pooled','positive','gain','limit'):raise ValueError('Unknown candidate')
        m=FrameModel.__new__(FrameModel);nn.Module.__init__(m);m.core=parent;l=m.layer
        l.__class__={'pooled':FrameLayer,'gain':GainLayer,'limit':LimitedGainLayer,'positive':DistilledFrameLayer}[variant];del l.guard_head
        cho=pkg['choice'];cue=int(pkg['poscue']) if variant=='positive' else int(cho[0]);l.policy=Policy(cue)
        l.policy.load_state_dict(pkg['posweights'] if variant=='positive' else pkg['weights']);l.threshold=.5;l.coupled=(variant!='positive' and cho[1]=='1');l.collect=False
        if variant in ('gain','limit'):
            l.gain_head=nn.Sequential(nn.Linear(20,32),nn.Tanh(),nn.Linear(32,1));l.gain_head.load_state_dict(pkg['gainweights']);l.blend=float(pkg['blend']);l.record_gain=False;l.correct_gain=True
        if variant=='limit':l.low,l.min_diff,l.blend=pkg['limit']
    return m.eval()
@torch.inference_mode()
def export():
    torch.set_num_threads(1);out={}
    for seed in SEEDS:
        c=read(ROOT/'choice.json')['ALL'];p=read(ROOT/'positive-choice.json')['cue'];r=read(ROOT/'res-choice.json')['best'];blend=read(ROOT/'gain-choice.json')['best']
        def weights(f):return torch.load(f,weights_only=True,map_location='cpu')
        pkg=dict(limit=list(map(float,read(ROOT/'limit-choice.json')['best'].split('_'))),base=weights(PREV/f'COG033-{seed}.pt'),choice=c,weights=weights(ROOT/f'{seed}-ALL-{c}.pt'),poscue=p,posweights=weights(ROOT/f'positive-{seed}-{p}.pt'),reschoice=r,resweights=weights(ROOT/f'residual-{seed}-{r[0]}.pt'),blend=blend,gainweights=weights(ROOT/f'gain-{seed}.pt'))
        path=ROOT/f'COG034-{seed}.pt';torch.save(pkg,path);w,n,pair=read(ROOT/'panel2.json')[0]
        for label in ('pooled','positive','residual','gain','limit'):
            orig=limited(seed,pkg['limit']) if label=='limit' else load_gain(seed) if label=='gain' else load_candidate(seed,'veto' if label=='pooled' else label)
            m=rebuild(path,label);errs=[]
            for mk in ('Log','Desk','Local file'):
                text=change(make_rows(w,n,pair,0,'match','far')[0][0],mk);x=s.old.ids([text]);z=orig(x)
                errs.append((m(x)-z).abs().max().item());_,st=m(x[:,:47],carry=True);errs.append((m(x[:,47:],state=st)-z[:,47:]).abs().max().item())
            assert max(errs)<.002;out[f'{seed}-{label}']=max(errs)
    dump('portable-verification.json',out)
if __name__=='__main__':export()
