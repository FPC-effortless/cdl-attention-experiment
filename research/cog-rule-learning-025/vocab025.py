"""Exact decomposition of held-out byte loss into answer-alphabet mass and within-group loss."""
from language025 import *
@torch.inference_mode()
def decompose(job):
    seed,arm,tag=job
    m=build(seed,arm[2])
    if tag!='parent':m.load_state_dict(torch.load(ROOT/(tag+'.pt'),weights_only=True))
    m.eval();blocks,_=prose()
    terms=[]
    for b in blocks.split(8):
        z=m(b[:,:-1]).double().log_softmax(-1)
        y=b[:,1:];is_answer=(y>=48)&(y<=51)
        in_group=torch.logsumexp(z[...,48:52],dim=-1)
        outside=torch.logsumexp(torch.cat((z[...,:48],z[...,52:]),-1),dim=-1)
        target=z.gather(-1,y[...,None]).squeeze(-1)
        group=torch.where(is_answer,in_group,outside)
        vals=torch.stack((-target,-group,group-target),dim=-1)/math.log(2.)
        assert torch.allclose(vals[...,0],vals[...,1]+vals[...,2])
        terms.extend(torch.cat((vals.mean(1),in_group.exp().mean(1)[:,None]),1).tolist())
    (ROOT/f'vocab-{seed}-{tag}.json').write_text(json.dumps(terms,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(decompose,[(seed,(0,0,0),'parent') for seed in SEEDS]))
        while not (ROOT/'long-selection.json').exists():time.sleep(4)
        arm,mode=choose()
        list(pool.map(decompose,[(seed,arm,f'long-{seed}-{name(arm)}-{mode}-640') for seed in SEEDS]))
        while len(list(ROOT.glob('adapt-*.json')))<9:time.sleep(4)
        list(pool.map(decompose,[(seed,arm,f'adapt-{seed}-{w}') for seed in SEEDS for w in (0,.05,.25)]))
