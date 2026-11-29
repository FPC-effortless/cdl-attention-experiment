"""Scope a frozen source comparator; probe protection derived from current memory."""
import sys,re,json,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cog-angular-gate-029'))
from transfer029 import winner_model, sealed, cases, training, names, key, words, make_rows, SEEDS, torch, np, s
import altlayer
F=torch.nn.functional
native=altlayer.delta

def panels():
    prior,_=sealed();forbid={key(w) for w,ns in prior+cases()[0]};owners={n for _,ns in prior+cases()[0] for n in ns}
    for seed in SEEDS:
        for shift,lim in ((0,736),(901,160),(2600,128),(2700,320),(2800,448),(2900,256)):
            for w,ns,*_ in training(seed+shift)[:lim]:forbid.add(key(w));owners.update(ns)
    def draw(seed,n):
        rng=np.random.default_rng(seed);out=[]
        while len(out)<n:
            ids=rng.permutation(4);v=rng.integers(4,size=4)
            if v[0]==v[1] or len(set(v))==4:continue
            w=ids,v,int(rng.integers(2)),int(rng.choice([i for i in range(4) if i not in v[:2]]))
            if key(w) in forbid:continue
            ns=names(rng)
            if owners.intersection(ns):continue
            forbid.add(key(w));owners.update(ns);out.append((w,ns,words(rng,7,'first')))
        return out
    return draw(31011,16),draw(31027,12),draw(31051,48)

def scope_fit(m,records):
    l=m.parent.core.blocks[0];xs=[];ys=[]
    for w,ns,p in records:
        texts=[r[0] for src in (0,1) for r in make_rows(w,ns,p,src,'match','far')]
        cache=[];h=l.sample_match.register_forward_pre_hook(lambda mod,args:cache.append(args[0]))
        try:m(s.old.ids(texts))
        finally:h.remove()
        for i,t in enumerate(texts):
            src=i//8;pos=t.index(p[src]+':')+len(p[src])
            for j in range(1,len(t)):
                if t[j-1].isalpha() and not t[j].isalpha():
                    xs.append(cache[0][i,j]);ys.append(float(pos==j))
    X=torch.stack(xs).double();X=torch.cat((X,torch.ones_like(X[:,:1])),1);y=torch.tensor(ys).double()
    weight=torch.where(y>0,torch.tensor(1.),torch.tensor(.12)).double()
    return torch.linalg.solve(X.T@(weight[:,None]*X)+.1*torch.eye(X.shape[1]),X.T@(weight*y)).float()

def projection(k,v,q,g,mem,strength):
    out=[]
    for i in range(k.shape[1]):
        a=k[:,i];old=(a[:,None]@mem).squeeze(1)
        # Remove a fraction of the address parallel to the current memory response gradient.
        z=F.normalize((mem@old[:,:,None]).squeeze(2),dim=1)
        direction=a-strength*(a*z).sum(1,keepdim=True)*z
        mem=mem+direction[:,:,None]*((v[:,i]-old)*g[:,i,None])[:,None,:]
        out.append((q[:,i,None]@mem).squeeze(1))
    return torch.stack(out,1),mem

def install(m,coef,scope,protect):
    l=m.parent.core.blocks[0]
    def scoped(mod,args,z):
        prob=(args[0]@coef[:-1]+coef[-1]).clamp(0,1)
        return torch.logit((z.sigmoid()*(1-scope+scope*prob[...,None])).clamp(1e-7,1-1e-7))
    hook=l.sample_match.register_forward_hook(scoped) if scope else None
    if protect:altlayer.delta=lambda k,v,q,g,b:projection(k,v,q,g,b,protect)
    return hook

def evaluate(m,records,assertion_tag='Log'):
    groups={}
    for wi,(w,ns,p) in enumerate(records):
        for src in (0,1):
            for j,(t,y) in enumerate(make_rows(w,ns,p,src,'match','far')):
                group=[(0,t)]
                if j%4>=2:
                    logs=list(re.finditer(r'Log: +[A-Za-z]+:[0-3]\. ',t))
                    group.append((1,t[:logs[j%4].end()]+t[t.index('What code for '):]))
                for stage,text in group:groups.setdefault(len(text.replace('Log:',assertion_tag+':')),[]).append((wi,src,j,stage,text.replace('Log:',assertion_tag+':'),y))
    flags=np.zeros((len(records),2,2,4),int);imm=np.zeros((len(records),2,2,2),int)
    for rows in groups.values():
        for j in range(0,len(rows),64):
            batch=rows[j:j+64];pred=m(s.old.ids([r[4] for r in batch]))[:,-1].argmax(-1).tolist()
            for (wi,src,jj,stage,t,y),p in zip(batch,pred):
                if stage:imm[wi,src,jj//4,jj%4-2]=p==y
                else:flags[wi,src,jj//4,jj%4]=p==y
    return np.stack((imm.sum((1,2,3)),flags[...,0].all(2).sum(1),flags.all((1,2,3))),1)
GRID=list(itertools.product((0,.5,1.),(0,.25,.5,.75,1.)))
@torch.inference_mode()
def run(job):
    seed,phase,arms=job;fit,dev,test=panels();m=winner_model(seed,'prefix');coef=scope_fit(m,fit)
    data={}
    for a,b in arms:
        h=install(m,coef,a,b)
        try:data[f'{a:g},{b:g}']=evaluate(m,dev if phase=='dev' else test).tolist()
        finally:
            altlayer.delta=native
            if h:h.remove()
    torch.save(coef,ROOT/f'scope-{seed}.pt')
    (ROOT/f'{phase}-{seed}.json').write_text(json.dumps(data))
def agg(phase):
    ds=[json.loads((ROOT/f'{phase}-{s}.json').read_text()) for s in SEEDS]
    return {k:np.array([d[k] for d in ds]) for k in ds[0]}
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(run,[(s,'dev',GRID) for s in SEEDS]))
        d=agg('dev');base=d['0,0'].sum((0,1))
        def rank(k):
            diff=d[k].sum((0,1))-base
            return (int((diff[0]>0) and (diff[1]>=0) and (diff[2]>0)),int(diff[2]),int(diff[1]),int(diff[0]))
        best=max((k for k in d if k!='0,0'),key=rank)
        a,b=map(float,best.split(','));arms=list(dict.fromkeys([(0,0),(a,b),(1,0),(0,b or .5),(1,b or .5)]))
        (ROOT/'choice.json').write_text(json.dumps({'best':best,'ranks':{k:rank(k) for k in d}}))
        list(ex.map(run,[(s,'test',arms) for s in SEEDS]))
