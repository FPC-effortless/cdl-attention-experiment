"""Paired owner assignments, identity supervision and untouched native inference."""
import hashlib,itertools,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cog-causal-training-020'))
from causal_fit import s,torch,F,np
FRESH=('Jay','Kim','Pam','Roy')
BLOCK=set(s.NAMES+s.DEV_NAMES+s.TEST_NAMES+FRESH)
def start(seed):
    m=s.setup(seed,False)
    if seed==9731:
        path=ROOT.parent/'cog-causal-training-020'/'bridge-1-1.pt'
        m.load_state_dict(torch.load(path,weights_only=True))
    return m
def roster(rng,synthetic):
    if not synthetic:return tuple(rng.choice(s.NAMES,2,replace=False))
    ns=[]
    while len(ns)<2:
        n=chr(65+int(rng.integers(26)))+''.join(chr(97+int(x)) for x in rng.integers(26,size=2))
        if n not in BLOCK and n not in ns:ns.append(n)
    return tuple(ns)
def quartet(a,b,x,y):
    return [(f'Log:           {n}:{x}. Log:           {o}:{y}. What code for {who}?',48+(x if who==n else y))
            for n,o in ((a,b),(b,a)) for who in (a,b)]
def geometry(m,texts):
    x=s.old.ids(texts);p=m.parent;h,_,_=p.local(x,p.core.emb)
    layer=p.core.blocks[0];u=layer.norm(h)
    idx=[j for j,c in enumerate(texts[0]) if c.isdigit()]
    k=F.normalize(layer.address(u[:,idx])[:,:,8:],dim=-1)
    q=F.normalize(layer.readaddr(u[:,-1])[:,8:],dim=-1)
    target=torch.tensor([0 if t.split(':')[1].strip()==t.split()[-1][:-1] else 1 for t in texts])
    return F.cross_entropy(8*(k*q[:,None]).sum(-1),target)
ARMS=('independent','paired','rank','key','rank_key')
def loss_for(m,rows,arm):
    z,y=s.old.forward(m,rows);loss=F.cross_entropy(z,y)
    if 'rank' in arm:
        # Each quartet keeps positions and digits fixed. Compare the same query across the owner swap.
        z4=z.reshape(-1,4,z.size(-1));y4=y.reshape(-1,4)
        aa=z4[:,:2];bb=z4[:,2:];ya=y4[:,:2,None];yb=y4[:,2:,None]
        gap=(aa-bb).gather(2,ya)-(aa-bb).gather(2,yb)
        loss=loss+.4*F.softplus(2-gap).mean()
    if 'key' in arm:loss=loss+.4*geometry(m,[t for t,_ in rows])
    return loss
@torch.inference_mode()
def test(m,ns):
    m.eval()
    cases=[quartet(a,b,x,y) for a,b in itertools.combinations(ns,2) for x,y in itertools.permutations(range(4),2)]
    flags=[]
    for j in range(0,len(cases),12):
        z,y=s.old.forward(m,sum(cases[j:j+12],[]))
        flags.extend((z.argmax(1)==y).reshape(-1,4).int().tolist())
    return flags
def fit(job):
    seed,arm,diverse,steps=job;m=start(seed);rng=np.random.default_rng(21021)
    opt=torch.optim.AdamW(m.parameters(),lr=.0006,betas=(.9,.95))
    for i in range(steps):
        rows=[]
        for _ in range(2):
            use_new=rng.random()<.8
            n1,n2=roster(rng,True);f1,f2=roster(rng,False)
            a,b=(n1,n2) if use_new and diverse else (f1,f2)
            x,y=rng.choice(4,2,replace=False)
            data=quartet(a,b,x,y)
            ns=roster(rng,True);fs=roster(rng,False);ds=rng.choice(4,2,replace=False)
            alt=quartet(*(ns if use_new and diverse else fs),*ds)
            rows.extend(data if arm!='independent' else data[:2]+alt[2:])
        loss=loss_for(m,rows,arm);opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
    dev=test(m,s.DEV_NAMES);familiar=test(m,s.NAMES)
    rec=dict(dev=dev,familiar=familiar)
    if steps>40:
        rec['fresh']=test(m,FRESH);rec['second_roster']=test(m,s.TEST_NAMES)
        rec['standard']=s.assess(m,seed,True,True)
        torch.save(m.state_dict(),ROOT/f'{seed}-{arm}-{diverse}.pt')
    (ROOT/f'run-{seed}-{arm}-{diverse}-{steps}.json').write_text(json.dumps(rec))
    return sum(all(v) for v in dev),sum(map(sum,dev)),sum(all(v) for v in familiar)
if __name__=='__main__':
    torch.set_num_threads(1)
    arms=[(a,1) for a in ARMS]+[('paired',0),('rank_key',0)]
    with ProcessPoolExecutor(6) as pool:
        jobs=[(seed,a,d,40) for a,d in arms for seed in s.SEEDS]
        scores=dict(zip(jobs,pool.map(fit,jobs)))
        by=lambda arm:tuple(sum(scores[(seed,*arm,40)][k] for seed in s.SEEDS) for k in range(3))
        best=max([a for a in arms if a[0] not in ('paired','independent')],key=by)
        finalists=sorted(set([('independent',1),('paired',1),('paired',0),best]))
        (ROOT/'selection.json').write_text(json.dumps(dict(best=best,finalists=finalists)))
        list(pool.map(fit,[(seed,a,d,320) for a,d in finalists for seed in s.SEEDS]))
