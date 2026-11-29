"""Train endpoint supervision only on the existing source-register load decision."""
from marker032 import *
from collections import defaultdict
@torch.inference_mode()
def fitgate(m,records):
    l=m.parent.core.blocks[0];cache=[];features=[];labels=[]
    h=l.load_key.register_forward_pre_hook(lambda mod,args:cache.append(args[0]))
    try:
        for wi,(w,n,p) in enumerate(records):
            mk=('Log','Book','Record','Map','bare','Entry')[wi%6]
            texts=[change(make_rows(w,n,p,src,'match','far')[j][0],mk) for src in (0,1) for j in (0,4)]
            m(s.old.ids(texts));x=cache.pop()
            for i,t in enumerate(texts):
                for j in range(1,len(t)):
                    if t[j-1].isalpha() and not t[j].isalpha():
                        features.append(x[i,j]);labels.append(float(j==t.index('.')))
    finally:h.remove()
    x=torch.stack(features).double();x=torch.cat((x,torch.ones_like(x[:,:1])),1);y=torch.tensor(labels).double()
    w=torch.where(y>0,1.,.15).double()
    return torch.linalg.solve(x.T@(w[:,None]*x)+.1*torch.eye(x.shape[1]),x.T@(w*y)).float()
def apply(m,coef,threshold,mode):
    l=m.parent.core.blocks[0]
    def hook(mod,args,z):
        score=args[0]@coef[:-1]+coef[-1]-threshold
        proposed=20*score[...,None]
        return proposed if mode=='replace' else torch.minimum(z,proposed)
    return l.load_key.register_forward_hook(hook)
@torch.inference_mode()
def dev(seed):
    torch.set_num_threads(1);m=model(seed);features=[];rng=np.random.default_rng(seed+32541);reserved={key(w) for w,n,p in panel()}
    for w,n,*_ in training(seed+3200):
        if key(w) in reserved:continue
        features.append((w,n,words(rng,int(rng.choice((4,6,7))),str(rng.choice(('first','middle','last'))))))
        if len(features)==64:break
    coef=fitgate(m,features);torch.save(coef,ROOT/f'load-{seed}.pt');out={}
    for mode,t in itertools.product(('replace','veto'),(.1,.3,.5,.7)):
        h=apply(m,coef,t,mode)
        try:out[f'{mode}-{t}']={k:evaluate(m,panel()[:12],k) for k in ('Log','Ink','List')}
        finally:h.remove()
    dump(f'loaddev-{seed}.json',out)
@torch.inference_mode()
def check(job):
    from full032 import fresh
    seed,best=job;torch.set_num_threads(1);m=model(seed);mode,t=best.split('-');coef=torch.load(ROOT/f'load-{seed}.pt',weights_only=True)
    h=apply(m,coef,float(t),mode)
    try:
        out={k:evaluate(m,fresh(),k) for k in ('Log','Tag','Note','Memo','bare','Entry')}
        out['freshC']=evaluate(m,third(),'Log')
    finally:h.remove()
    dump(f'loadtest-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(dev,SEEDS));ds=[json.loads((ROOT/f'loaddev-{s}.json').read_text()) for s in SEEDS];scores={}
        for k in ds[0]:
            v=np.array([[d[k][mark] for mark in ('Log','Ink','List')] for d in ds]).sum((0,2))
            scores[k]=[int(v[:,2].min()),int(v[:,2].sum()),int(v[:,1].min())]
        best=max(scores,key=scores.get);dump('load-choice.json',dict(best=best,scores=scores));list(ex.map(check,[(s,best) for s in SEEDS]))
