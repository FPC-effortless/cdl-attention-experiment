"""Learn a positive assertion-boundary detector from raw hidden features."""
from selective032 import *
@torch.inference_mode()
def coefficients3(m,seed):
    rng=np.random.default_rng(seed+32888);l=m.parent.core.blocks[0];cache=[];xdata=[];ys=[]
    spy=l.load_key.register_forward_pre_hook(lambda mod,args:cache.append(args[0]))
    try:
        for step,(w,n,*_) in enumerate(training(seed+3200)[:128]):
            p=words(rng,int(rng.choice((4,5,6,7,8))),str(rng.choice(('first','middle','last'))))
            tag=str(rng.choice(('Log','Book','Record','Entry','Map','bare'))) if step%2==0 else words(rng,int(rng.integers(2,8)),'wide')[0]
            if tag in ('Tag','Note','Memo','Ink','List','Cue'):tag='Map'
            texts=[change(make_rows(w,n,p,src,'match','far')[j][0],tag) for src in (0,1) for j in (0,4)]
            m(s.old.ids(texts));h=cache.pop()
            for i,t in enumerate(texts):
                pos={a.end()-1 for a in re.finditer(re.escape(tag)+':',t)} if tag!='bare' else set()
                for j in range(1,len(t)):
                    if t[j-1].isalpha() and not t[j].isalpha():
                        ys.append(float(j in pos));xdata.append(h[i,j])
    finally:spy.remove()
    x=torch.stack(xdata).double();x=torch.cat((x,torch.ones_like(x[:,:1])),1);y=torch.tensor(ys).double()
    return torch.linalg.solve(x.T@x+.1*torch.eye(x.shape[1]),x.T@y).float()
def mask(m,c,t,mode):
    buf=[];l=m.parent.core.blocks[0]
    def ld(mod,args,z):
        active=((args[0]@c[:-1]+c[-1])>t)[...,None]&l.edges
        if mode=='conflict':active=active&(z>0)
        buf.append(active);return z.masked_fill(active,-24)
    return [l.load_key.register_forward_hook(ld),l.sample_match.register_forward_hook(lambda mod,args,z:z.masked_fill(buf.pop(),-24))]
@torch.inference_mode()
def fit(seed):
    torch.set_num_threads(1);m=model(seed);c=coefficients3(m,seed);torch.save(c,ROOT/f'assert-{seed}.pt');out={}
    for mode,t in itertools.product(('all','conflict'),(.25,.5,.75,.9)):
        hooks=mask(m,c,t,mode)
        try:out[f'{mode}-{t}']={k:evaluate(m,panel()[:12],k) for k in ('Log','Ink','List')}
        finally:
            for h in hooks:h.remove()
    dump(f'assertdev-{seed}.json',out)
@torch.inference_mode()
def test4(job):
    seed,best=job;torch.set_num_threads(1);m=model(seed);mode,t=best.split('-')
    h=mask(m,torch.load(ROOT/f'assert-{seed}.pt',weights_only=True),float(t),mode)
    ds=independent();out={k:evaluate(m,ds,k) for k in ('Log','Note','Tag','Memo','bare','New fact')};out['freshC']=evaluate(m,third(),'Log')
    for n in (4,9):
        rng=np.random.default_rng(32871+n);a=[(w,ns,words(rng,n,'first')) for w,ns,p in ds];out[f'Note{n}']=evaluate(m,a,'Note')
    for g in h:g.remove()
    dump(f'asserttest-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(fit,SEEDS));ds=[json.loads((ROOT/f'assertdev-{s}.json').read_text()) for s in SEEDS];scores={}
        b=np.array([json.loads((ROOT/f'markers-{s}.json').read_text())['Log'][:12] for s in SEEDS]).sum((0,1))
        for k in ds[0]:
            v=np.array([[d[k][mark] for mark in ('Log','List','Ink')] for d in ds]).sum((0,2))
            scores[k]=[int(np.all(v[0]>=b)),int(v[:,2].min()),int(v[:,1].min()),int(v[:,2].sum())]
        best=max(scores,key=scores.get);dump('assert-choice.json',dict(best=best,scores=scores));list(ex.map(test4,[(s,best) for s in SEEDS]))
