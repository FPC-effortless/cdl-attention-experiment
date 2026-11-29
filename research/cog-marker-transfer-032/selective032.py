"""At suspected erroneous hard loads, veto both operations at that same endpoint."""
from dual032 import *
from full032 import fresh
from study031 import names
def conditional(m,coef,t):
    l=m.parent.core.blocks[0];flag=[]
    def load(mod,args,z):
        correct=args[0]@coef[0,:-1]+coef[0,-1]
        unwanted=(z>0)&(correct[...,None]<t)&l.edges
        flag.append(unwanted)
        return z.masked_fill(unwanted,-24)
    def sample(mod,args,z):
        return z.masked_fill(flag.pop(),-24)
    return [l.load_key.register_forward_hook(load),l.sample_match.register_forward_hook(sample)]
@torch.inference_mode()
def dev3(seed):
    torch.set_num_threads(1);m=model(seed);c=torch.load(ROOT/f'dual-{seed}.pt',weights_only=True);ds={}
    for t in (0.,.25,.5,.7,.9):
        h=conditional(m,c,t)
        try:ds[str(t)]={k:evaluate(m,panel()[:12],k) for k in ('Log','List','Ink')}
        finally:
            for g in h:g.remove()
    dump(f'seldev-{seed}.json',ds)
@lru_cache(None)
def independent():
    # Use distinct identities and world structures from all previous evaluations and fits.
    from study031 import cases,sealed,panels
    used=panel()+fresh()+second()+third()
    for r in panels():used+=r
    old={key(w) for w,n,p in used};ban={x for w,n,p in used for x in n}
    for w,n in sealed()[0]+cases()[0]:old.add(key(w));ban.update(n)
    for seed in SEEDS:
        for shift,lim in ((0,736),(901,160),(2600,128),(2700,320),(2800,448),(2900,256),(3100,736),(3200,736)):
            for w,n,*_ in training(seed+shift)[:lim]:old.add(key(w));ban.update(n)
    rng=np.random.default_rng(32999);out=[]
    while len(out)<48:
        ids=rng.permutation(4);v=rng.integers(4,size=4)
        if v[0]==v[1] or len(set(v))==4:continue
        w=ids,v,int(rng.integers(2)),int(rng.choice([i for i in range(4) if i not in v[:2]]));n=names(rng)
        if key(w) in old or ban.intersection(n):continue
        old.add(key(w));ban.update(n);out.append((w,n,words(rng,7,'first')))
    return out
@torch.inference_mode()
def chk(job):
    seed,t=job;torch.set_num_threads(1);m=model(seed);coef=torch.load(ROOT/f'dual-{seed}.pt',weights_only=True);res={}
    for tag in ('parent','selective'):
        h=conditional(m,coef,t) if tag=='selective' else []
        try:
            out={k:evaluate(m,independent(),k) for k in ('Log','Tag','Note','Memo','bare','New fact')}
            out['freshC']=evaluate(m,third(),'Log')
            for n in (4,9):
                rng=np.random.default_rng(32871+n);ds=[(w,ns,words(rng,n,'first')) for w,ns,p in independent()]
                out[f'Note{n}']=evaluate(m,ds,'Note')
            w,ns,p=independent()[0];x=s.old.ids([change(make_rows(w,ns,p,0,'match','far')[0][0],'Note')]);z=m(x);_,st=m(x[:,:46],carry=True)
            err=(m(x[:,46:],state=st)-z[:,46:]).abs().max().item();assert err<.002;out['chunk_error']=err
            res[tag]=out
        finally:
            for g in h:g.remove()
    dump(f'seltest-{seed}.json',res)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(dev3,SEEDS));ds=[json.loads((ROOT/f'seldev-{s}.json').read_text()) for s in SEEDS]
        b=np.array([json.loads((ROOT/f'markers-{s}.json').read_text())['Log'][:12] for s in SEEDS]).sum((0,1));scores={}
        for k in ds[0]:
            v=np.array([[d[k][mark] for mark in ('Log','List','Ink')] for d in ds]).sum((0,2))
            scores[k]=[int(np.all(v[0]>=b)),int(v[:,2].min()),int(v[:,1].min()),int(v[:,2].sum())]
        best=max(scores,key=scores.get);dump('sel-choice.json',dict(best=best,scores=scores));list(ex.map(chk,[(s,float(best)) for s in SEEDS]))
