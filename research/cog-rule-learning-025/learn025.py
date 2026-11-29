"""Factorial search and matched continuations on counterfactual source rules."""
import itertools,json,sys
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/'cog-rule-reversal-024'
sys.path.insert(0,str(PREV))
from study import (SEEDS, make_rows, evaluate, panel, key, worlds, names, s, np, torch, F, restore)

BASE=('File','Tale')
DEV=(('Cavo','Neru'),('Weli','Bomu'))
TEST=(('Sovu','Heki'),('Jamu','Vori'),('Deni','Kupa'),('Goru','Lemi'))
ARMS=list(itertools.product((0,1),repeat=3))
@lru_cache(None)
def panels():
    records=panel(128,25248)
    return records[:32],records[32:]
@lru_cache(None)
def training(seed):
    dev,test=panels()
    reserved={key(w) for w,_ in dev+test}
    banned={n for _,roster in dev+test for n in roster}
    forbidden={x for p in (*DEV,*TEST,BASE) for x in p}
    rng=np.random.default_rng(25351+seed)
    rows=[]
    for i in range(736):
        w=worlds(1,rng)[0]
        while key(w) in reserved:w=worlds(1,rng)[0]
        ns=names(rng)
        while banned.intersection(ns):ns=names(rng)
        if rng.random()<.2:ns=s.NAMES
        def word():
            return ''.join(rng.choice(list(a)) for a in ('BCDFGHJKLMNPRSTVWZ','aeiou','bcdfghjklmnprstvwz','aeiou'))
        a,b=word(),word()
        while a in forbidden or b in forbidden or a==b:a,b=word(),word()
        rows.append((w,ns,(a,b),rng.random(),rng.random(),int(rng.integers(3))+1))
    return rows

def build(seed,interaction):
    m=restore(seed,'owner','ctx-{}-owner-2')
    m.load_state_dict(torch.load(PREV/f'{seed}-match-near-single-margin.pt',weights_only=True))
    if interaction:
        layer=m.parent.core.blocks[0]
        # Each write projection sees u+2r in the parent. Add u*(2r), elementwise.
        # The activation lives only for the current forward pass.
        cache={}
        layer.norm.register_forward_hook(lambda mod,args,out:cache.update(u=out))
        def mix(mod,args):
            x=args[0];u=cache['u']
            return (x+u*(x-u),)
        for proj in (layer.write,layer.address,layer.payload):proj.register_forward_pre_hook(mix)
    return m

def update(m,opt,record,arm):
    w,ns,p,lexdraw,posdraw,q=record
    pair=p if arm[1] and lexdraw<.75 else BASE
    pos='far' if arm[0] and posdraw<.5 else 'near'
    rows=[group[j] for src in (0,1) for group in [make_rows(w,ns,pair,src,'match',pos)] for j in (0,q,4,4+q)]
    m.train()
    z,y=s.old.forward(m,rows)
    gap=(z[:,y[0]]-z[:,y[2]]).reshape(2,4)
    loss=F.cross_entropy(z,y)+.25*F.softplus(2.-(gap[:,0]-gap[:,2])).mean()
    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()

def measure(m,data,pairs):
    return {f'{pos}_{label}':[flag for j in range(0,len(data),4) for flag in evaluate(m,'match',pos,data[j:j+4],source,True)]
            for pos in ('near','far') for label,source in [('known',(BASE,)),('novel',pairs)]}

def name(arm):return ''.join(map(str,arm))
def save(tag,m,metrics):
    torch.save(m.state_dict(),ROOT/(tag+'.pt'))
    (ROOT/(tag+'.json')).write_text(json.dumps(metrics,separators=(',',':')))
def optimizer(m):
    return torch.optim.AdamW(m.parameters(),lr=.00025,betas=(.9,.95))
def screen(job):
    seed,arm=job;m=build(seed,arm[2]);opt=optimizer(m)
    for record in training(seed)[:96]:update(m,opt,record,arm)
    save(f'screen-{seed}-{name(arm)}',m,measure(m,panels()[0],DEV))
def selection():
    scores={}
    for arm in ARMS:
        metrics=[json.loads((ROOT/f'screen-{seed}-{name(arm)}.json').read_text()) for seed in SEEDS]
        counts=[np.array(x[c],bool) for x in metrics for c in ('near_novel','far_novel')]
        scores[name(arm)]=[int(sum(a.all((1,2,3)).sum() for a in counts)),int(sum(a[:,:,:,0].all((1,2)).sum() for a in counts)),int(sum(a[:,:,:,0].all(2).sum() for a in counts))]
    (ROOT/'selection.json').write_text(json.dumps(scores))
    return max(ARMS,key=lambda arm:scores[name(arm)])
def longfit(job):
    seed,arm,mode=job
    m=build(seed,arm[2])
    m.load_state_dict(torch.load(ROOT/f'screen-{seed}-{name(arm)}.pt',weights_only=True))
    opt=optimizer(m);stream=training(seed)
    for j in range(640):
        update(m,opt,stream[96+j if mode=='fresh' else j%96],arm)
        if j+1 in (320,640):
            save(f'long-{seed}-{name(arm)}-{mode}-{j+1}',m,measure(m,panels()[0],DEV))
def audit(job):
    seed,arm,tag=job
    m=build(seed,arm[2])
    if tag!='parent':m.load_state_dict(torch.load(ROOT/(tag+'.pt'),weights_only=True))
    metrics=measure(m,panels()[1],TEST)
    (ROOT/f'test-{seed}-{tag}.json').write_text(json.dumps(metrics,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(screen,itertools.product(SEEDS,ARMS)))
        best=selection()
        arms=list(dict.fromkeys([best,(0,0,0)]))
        list(pool.map(longfit,[(seed,arm,mode) for arm in arms for mode in ('fresh','replay') for seed in SEEDS]))
        jobs=[]
        for seed in SEEDS:
            jobs.append((seed,(0,0,0),'parent'))
            for arm in arms:
                jobs.append((seed,arm,f'screen-{seed}-{name(arm)}'))
                for mode in ('fresh','replay'):
                    for step in (320,640):
                        jobs.append((seed,arm,f'long-{seed}-{name(arm)}-{mode}-{step}'))
        list(pool.map(audit,jobs))
