"""Prime the existing native read and write projections on raw spelling matches."""
from owners import *
def addresses(m,ns,digits):
    p=m.parent;l=p.core.blocks[0]
    x=s.old.ids([f' {n}:{d}' for n,d in zip(ns,digits)]+[f'  {n}?' for n in ns])
    h,_,_=p.local(x,p.core.emb);u=l.norm(h[:,-1])
    k=F.normalize(l.address(u[:len(ns)])[:,8:],dim=1)
    q=F.normalize(l.readaddr(u[len(ns):])[:,8:],dim=1)
    return q@k.T
def names_batch(rng):
    ns=[]
    while len(ns)<16:
        a,b=roster(rng,True)
        # Half of the negatives differ from an existing name in just one character.
        if len(ns)%2:
            old=ns[-1];i=int(rng.integers(3));a=old[:i]+a[i]+old[i+1:]
        if a not in ns and a not in BLOCK:ns.append(a)
    return ns
def match_test(m):
    rng=np.random.default_rng(23111);correct=0
    with torch.inference_mode():
        for _ in range(16):
            ns=names_batch(rng);mat=addresses(m,ns,rng.integers(4,size=16))
            correct+=int((mat.argmax(1)==torch.arange(16)).sum())
    return correct
def run(job):
    seed,mode=job;m=start(seed);rng=np.random.default_rng(21201)
    l=m.parent.core.blocks[0];local=m.parent.local
    parts=[local,l.address,l.readaddr];params=[v for part in parts for v in part.parameters()]
    opt=torch.optim.AdamW(params,lr=.001,betas=(.9,.95))
    counts=[match_test(m)]
    if mode!='none':
        for step in range(240):
            ns=names_batch(rng);mat=addresses(m,ns,rng.integers(4,size=16))
            target=torch.arange(16)
            if mode=='shuffle':target=target[torch.from_numpy(rng.permutation(16))]
            loss=F.cross_entropy(12*mat,target)+F.cross_entropy(12*mat.T,target.argsort())
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step()
    counts.append(match_test(m))
    if mode=='freeze':
        for p in params:p.requires_grad_(False)
    opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=.0006,betas=(.9,.95))
    rng=np.random.default_rng(21202)
    for step in range(320):
        groups=[]
        for _ in range(2):
            a,b=roster(rng,rng.random()<.8);x,y=rng.choice(4,2,replace=False)
            groups+=quartet(a,b,x,y)
        loss=loss_for(m,groups,'rank')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    counts.append(match_test(m))
    tag=f'prime-{seed}-{mode}'
    torch.save(m.state_dict(),ROOT/(tag+'.pt'))
    panels={k:test(m,ns) for k,ns in [('familiar',s.NAMES),('dev',s.DEV_NAMES),('fresh',FRESH),('second_roster',s.TEST_NAMES)]}
    (ROOT/(tag+'.json')).write_text(json.dumps(dict(match=counts,**panels,standard=s.assess(m,seed,True,True))))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(5) as ex:list(ex.map(run,[(seed,mode) for mode in ('tune','freeze','none','shuffle') for seed in s.SEEDS]))
