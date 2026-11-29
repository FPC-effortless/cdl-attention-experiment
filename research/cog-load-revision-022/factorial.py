"""Matched changes in later records and source-conditioned revisions."""
import sys,json,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/'cog-owner-binding-021'
sys.path.insert(0,str(PREV))
from owners import s,torch,F,np
SEEDS=s.SEEDS
FRESH=('Jay','Kim','Pam','Roy')
def model(seed,start):
    m=s.setup(seed,False);p=PREV/(f'preserve-{seed}-role_value.pt' if start=='owner' else f'mix-{seed}-control.pt')
    m.load_state_dict(torch.load(p,weights_only=True));return m
def worlds(n,rng):
    out=[]
    for i in range(n):
        ids=rng.permutation(4);v=rng.permutation(4);target=int(rng.integers(2))
        out.append((ids,v,target,int(rng.choice([x for x in range(4) if x not in v[:2]]))))
    return out
def render(w,names,load,revision):
    ids,v,target,new=w;ns=[names[i] for i in ids]
    prefix=''.join(f'Log:           {name}:{digit}. ' for name,digit in zip(ns[:2],v[:2]))
    revised=f'{revision}: {ns[target]}:{new}. '
    distract=''.join(f'Log: {name}:{digit}. ' for name,digit in zip(ns[2:],v[2:]))
    if revision=='none':revised=''
    if revision=='pads':revised=' '*len(revised)
    if load=='none':distract=''
    elif load=='pads':distract=' '*len(distract)
    order=[target,1-target]+([2,3] if load=='facts' else [])
    return [(prefix+revised+distract+f'What code for {ns[i]}?',48+(new if i==target and revision=='File' else int(v[i]))) for i in order]
@torch.inference_mode()
def assess(m,ws,names,loads=('none','pads','facts'),roles=('none','pads','File','Tale')):
    m.eval();out={}
    for load,role in itertools.product(loads,roles):
        groups=[render(w,names,load,role) for w in ws];flags=[]
        for j in range(0,len(groups),16):
            z,y=s.old.forward(m,sum(groups[j:j+16],[]));flags+=(z.argmax(1)==y).reshape(-1,len(groups[0])).int().tolist()
        out[load+'_'+role]=flags
    return out
def run(job):
    seed,start=job;m=model(seed,start)
    ws=worlds(128,np.random.default_rng(22301))
    d={k:assess(m,ws,ns) for k,ns in [('familiar',s.NAMES),('fresh',FRESH)]}
    (ROOT/f'base-{seed}-{start}.json').write_text(json.dumps(d,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(5) as ex:list(ex.map(run,itertools.product(SEEDS,('owner','revision'))))
