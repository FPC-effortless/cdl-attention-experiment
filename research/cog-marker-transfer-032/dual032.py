"""Calibrate both endpoint decisions with randomized marker examples, no new state."""
from load032 import *
from full032 import fresh
@torch.inference_mode()
def coefficients(m,seed):
    rng=np.random.default_rng(seed+32888);l=m.parent.core.blocks[0];features=[];ys=[]
    rs=training(seed+3200);cache=[]
    spy=l.load_key.register_forward_pre_hook(lambda mod,args:cache.append(args[0]))
    try:
        for step,(w,n,*_) in enumerate(rs[:128]):
            p=words(rng,int(rng.choice((4,5,6,7,8))),str(rng.choice(('first','middle','last'))))
            # Include dozens of invented assertion tags; keep all evaluation labels excluded.
            tag=('Log','Map','Book','Entry','Record','bare')[step%6] if step%2==0 else words(rng,int(rng.integers(2,8)),'wide')[0]
            if tag in ('Tag','Note','Memo','Ink','List','Cue'):tag='Map'
            texts=[change(make_rows(w,n,p,src,'match','far')[j][0],tag) for src in (0,1) for j in (0,4)]
            m(s.old.ids(texts));x=cache.pop()
            for i,t in enumerate(texts):
                load=t.index('.');compare=t.index(p[i//2]+':')+len(p[i//2])
                for j in range(1,len(t)):
                    if t[j-1].isalpha() and not t[j].isalpha():
                        features.append(x[i,j]);ys.append((j==load,j==compare))
    finally:spy.remove()
    x=torch.stack(features).double();x=torch.cat((x,torch.ones_like(x[:,:1])),1);y=torch.tensor(ys).double();cols=[]
    for z in y.T:
        w=torch.where(z>0,1.,.15).double();cols.append(torch.linalg.solve(x.T@(w[:,None]*x)+.1*torch.eye(x.shape[1]),x.T@(w*z)))
    return torch.stack(cols).float()
def install(m,co,thr,style):
    l=m.parent.core.blocks[0];handles=[]
    for j,mod in enumerate((l.load_key,l.sample_match)):
        def hook(mod,args,z,j=j):
            val=24*((args[0]@co[j,:-1]+co[j,-1])-thr)
            return torch.minimum(z,val[...,None]) if style=='veto' else val[...,None]
        handles.append(mod.register_forward_hook(hook))
    return handles
@torch.inference_mode()
def dev2(seed):
    torch.set_num_threads(1);m=model(seed);co=coefficients(m,seed);torch.save(co,ROOT/f'dual-{seed}.pt');d={}
    for style,t in itertools.product(('veto','replace'),(.3,.5,.7)):
        h=install(m,co,t,style)
        try:d[f'{style}-{t}']={z:evaluate(m,panel()[:12],z) for z in ('Log','Ink','List')}
        finally:
            for x in h:x.remove()
    dump(f'dualdev-{seed}.json',d)
@torch.inference_mode()
def eval2(job):
    seed,best=job;torch.set_num_threads(1);m=model(seed);style,t=best.split('-')
    h=install(m,torch.load(ROOT/f'dual-{seed}.pt',weights_only=True),float(t),style)
    out={z:evaluate(m,fresh(),z) for z in ('Log','Tag','Note','Memo','bare')};out['freshC']=evaluate(m,third(),'Log')
    for x in h:x.remove()
    dump(f'dualtest-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(dev2,SEEDS));ds=[json.loads((ROOT/f'dualdev-{s}.json').read_text()) for s in SEEDS];scores={}
        for k in ds[0]:
            v=np.array([[d[k][mark] for mark in ('Log','Ink','List')] for d in ds]).sum((0,2))
            scores[k]=[int(v[:,2].min()),int(v[:,2].sum()),int(v[:,1].min())]
        best=max(scores,key=scores.get);dump('dual-choice.json',dict(best=best,scores=scores));list(ex.map(eval2,[(s,best) for s in SEEDS]))
