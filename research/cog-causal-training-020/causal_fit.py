"""Learn the native answer response to within-pair counterfactual bank substitutions."""
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cog-native-write-repair-018'))
from repair import s,torch,F,np,SOURCE

def examples(w,f,names,words,count,seed):
    return sum((s.render(v,f,names,words,count,np.random.default_rng(seed)) for v in (w,s.old.swap(w))),[])
def forward(m,rows,arm):
    x=s.old.ids([t for t,_ in rows]);y=torch.tensor([v for _,v in rows])
    cut=rows[0][0].index("What code")
    _,st=m(x[:,:cut],carry=True)
    suffix=x[:,cut:]
    z=m(suffix,state=st)[:,-1];loss=F.cross_entropy(z,y)
    donor=y.roll(4)
    if arm=='ordinary':return loss
    ls=list(st[0]);h,bank=ls[0];A=bank[:,8:]
    D=A.roll(4,0)-A
    alpha=5 if arm=='amplified' else 1
    B=A+alpha*D if arm!='paired' else A
    ls[0]=h,torch.cat((bank[:,:8],B),1)
    alt=m(suffix,state=(ls,*st[1:]))[:,-1]
    idx=torch.arange(len(y));mask=y!=donor
    if arm=='paired':gap=alt[idx,y]-alt[idx,donor]
    else:gap=(alt[idx,donor]-alt[idx,y])-(z[idx,donor]-z[idx,y])
    return loss+.5*F.softplus(2-gap[mask]).mean()
def fit(job):
    seed,arm,opened,steps=job
    m=s.setup(seed,False)
    if opened:
        p=m.parent;l=p.core.blocks[0]
        with torch.no_grad():
            x=s.old.ids([f'Log: {n}:{d}' for n in s.NAMES for d in range(4)])
            h,_,_=p.local(x,p.core.emb)
            l.write.bias.add_((2-l.write(l.norm(h)[:,-1]).median()).clamp_min(0))
    opt=torch.optim.AdamW(m.parameters(),lr=.0004,betas=(.9,.95))
    pool,_=s.old.split(seed);rng=np.random.default_rng(seed+2000)
    for step in range(steps):
        w=pool[rng.integers(len(pool))];f=2*int(rng.integers(2))+w[5]%2
        ns=tuple(rng.choice(s.TRAIN_NAMES,4,replace=False)) if rng.random()<.5 else s.NAMES
        pair=SOURCE[rng.integers(len(SOURCE))] if rng.random()<.5 else s.FAMILIES[f]
        n=2 if rng.random()<.75 else 0
        rows=examples(w,f,ns,pair,n,int(rng.integers(2**31)))
        loss=forward(m,rows,arm);opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
    dev={k:sum(v) for k,v in s.assess(m,seed,False,False).items()}
    tag=f'{seed}-{arm}-{opened}'
    (ROOT/f'dev-{steps}-{tag}.json').write_text(json.dumps(dev))
    if steps>32:
        torch.save(m.state_dict(),ROOT/f'{tag}.pt')
        data=s.assess(m,seed,True,True)
        (ROOT/f'audit-{tag}.json').write_text(json.dumps(data))
    return sum(dev.values())
if __name__=='__main__':
    torch.set_num_threads(1)
    arms=('ordinary','paired','transplant','amplified')
    with ProcessPoolExecutor(5) as pool:
        jobs=[(seed,a,o,32) for seed in s.SEEDS for a in arms for o in ([0,1] if seed==9731 else [0])]
        scores=dict(zip(jobs,pool.map(fit,jobs)))
        best=max(arms[2:],key=lambda a:sum(scores[seed,a,0,32] for seed in s.SEEDS))
        (ROOT/'selection.json').write_text(json.dumps({'winner':best}))
        jobs=[(seed,a,o,160) for seed in s.SEEDS for a in ('ordinary','paired',best) for o in ([0,1] if seed==9731 else [0])]
        list(pool.map(fit,jobs))
