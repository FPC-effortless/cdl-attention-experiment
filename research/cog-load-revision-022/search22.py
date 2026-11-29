from factorial import *
from owners import BLOCK
ARMS=('independent','paired','graded','varied_graded')
def names(rng):
    ns=[]
    while len(ns)<4:
        name=''.join(chr((65 if j==0 else 97)+int(rng.integers(26))) for j in range(3))
        if name not in BLOCK and name not in ns:ns.append(name)
    return ns
def metric(out):
    a,b=[np.array(out['facts_'+role],bool) for role in ('File','Tale')]
    return [int((a&b).all(1).sum()),int((a[:,:2]&b[:,:2]).all(1).sum()),int((a&b).sum())]
def fit(job):
    seed,start,arm,steps=job;m=model(seed,start)
    rng=np.random.default_rng(22101+seed);opt=torch.optim.AdamW(m.parameters(),lr=.00035,betas=(.9,.95))
    for i in range(steps):
        w,u=worlds(2,rng);ns=names(rng);r1,r2=rng.integers(2,size=2)
        use_names=rng.random()<.7;difficulty=rng.random()
        roster=ns if arm=='varied_graded' and use_names else s.NAMES
        graded=arm in ('graded','varied_graded')
        load='none' if graded and difficulty<.3 else 'facts'
        roles=('File','Tale') if not graded or difficulty>.16 else ('none','none')
        # Both arms ask the same number of questions; duplicating short groups preserves batch size.
        if arm=='independent': episodes=[(w,roles[r1]),(u,roles[r2])]
        else:episodes=[(w,roles[r1]),(w,roles[1-r1])]
        groups=[render(v,roster,load,r) for v,r in episodes]
        rows=sum([g*(4//len(g)) for g in groups],[])
        z,y=s.old.forward(m,rows);loss=F.cross_entropy(z,y)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    tag=f'{seed}-{start}-{arm}-{steps}'
    ws=worlds(48,np.random.default_rng(22004))
    dev=[metric(assess(m,ws,ns,('facts',),('File','Tale'))) for ns in (s.NAMES,s.DEV_NAMES)]
    out={'dev':dev}
    if steps>48:
        torch.save(m.state_dict(),ROOT/(tag+'.pt'))
        ws=worlds(128,np.random.default_rng(22301))
        out['audit']={k:assess(m,ws,ns,('none','facts'),('none','File','Tale')) for k,ns in [('familiar',s.NAMES),('fresh',FRESH)]}
        out['historical']=s.assess(m,seed,True,True)
    (ROOT/(tag+'.json')).write_text(json.dumps(out,separators=(',',':')))
    return dev
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(6) as ex:
        jobs=list(itertools.product(SEEDS,('revision','owner'),ARMS,[48]));scores=dict(zip(jobs,ex.map(fit,jobs)))
        winners={}
        for start in ('revision','owner'):
            def score(a):
                v=np.array([scores[(seed,start,a,48)] for seed in SEEDS])
                return tuple(v.sum((0,1)))
            winners[start]=max(ARMS[1:],key=score)
        (ROOT/'selection.json').write_text(json.dumps(winners))
        jobs=[(seed,start,arm,256) for seed in SEEDS for start in winners for arm in ('independent',winners[start])]
        list(ex.map(fit,jobs))
