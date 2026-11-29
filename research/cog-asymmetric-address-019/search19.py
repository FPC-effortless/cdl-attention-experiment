"""Within-passage asymmetric address margin, paired training and evaluation."""
import json,sys,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"cog-native-write-repair-018"))
import repair as r
from repair import s,np,torch,F

def margin(m,rows):
    texts=[t for t,y in rows]
    x=s.old.ids(texts)
    p=m.parent
    h,_,_=p.local(x,p.core.emb)
    l=p.core.blocks[0]
    keys=F.normalize(l.address(l.norm(h))[...,8:],dim=-1)
    terms=[]
    for i,t in enumerate(texts):
        latest={}
        for record in r.FACT.finditer(t):
            # A rejected revision does not enter the active binding set.
            pos=record.start(2)
            if len(latest)==2 and record[1] in latest and i%4>=2:continue
            k=keys[i,pos]
            for name,old in latest.items():
                if name!=record[1]:
                    terms.append((k@old.detach()).abs().sub(.25).relu().square())
            latest[record[1]]=k
    return torch.stack(terms).mean()

def fit(job):
    seed,coef,freeze,steps=job
    m=s.setup(seed,False)
    rng=np.random.default_rng(seed+1919);prose=np.random.default_rng(815)
    pool,_=s.old.split(seed)
    opt=torch.optim.AdamW(m.parameters(),lr=.0004,betas=(.9,.95))
    # Freeze the native layer-one payload decoder and direct output projection only.
    l=m.parent.core.blocks[0]
    frozen=list(l.direct.parameters())+list(m.parent.payload_map[0].parameters())
    for step in range(steps):
        for p in frozen:p.requires_grad_(not freeze or step>=16)
        w=pool[rng.integers(len(pool))]
        f=2*int(rng.integers(2))+w[5]%2
        names=tuple(rng.choice(s.TRAIN_NAMES,4,replace=False)) if rng.random()<.5 else s.NAMES
        words=r.SOURCE[rng.integers(len(r.SOURCE))] if rng.random()<.5 else s.FAMILIES[f]
        count=2 if rng.random()<.75 else 0
        a=s.render(w,f,names,words,count,rng)
        b=s.render(s.old.swap(w),f,names,words,count,rng)
        rows=a+(r.bystander_rows(b) if count and step%2==0 else b)
        z,y=s.old.forward(m,rows)
        loss=F.cross_entropy(z,y)
        if coef:loss+=coef*margin(m,rows)
        lm=torch.from_numpy(CORP.batch("train",prose,2,64))
        loss+=.15*F.cross_entropy(m(lm[:,:-1]).flatten(0,1),lm[:,1:].flatten())
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    dev={k:sum(v) for k,v in s.assess(m,seed,False,False).items()}
    (ROOT/f"dev-{seed}-{coef}-{freeze}-{steps}.json").write_text(json.dumps(dev))
    if steps>32:
        torch.save(m.state_dict(),ROOT/f"model-{seed}-{coef}-{freeze}.pt")
        scores=s.assess(m,seed,True,True)
        _,(_,ws)=s.old.split(seed); rng=np.random.default_rng(1901)
        groups=[]
        for w in ws:
            for f in range(4):
                if s.old.parity(w,f)==1:
                    a=s.render(w,f,s.NAMES,s.FAMILIES[f],2,rng)
                    groups.append(a+r.bystander_rows(a))
        vals=[]
        with torch.inference_mode():
            for j in range(0,len(groups),10):
                z,y=s.old.forward(m,sum(groups[j:j+10],[]))
                vals.extend((z.argmax(1)==y).reshape(-1,8).int().tolist())
        scores['joint']=vals
        (ROOT/f"audit-{seed}-{coef}-{freeze}.json").write_text(json.dumps(scores))
    return sum(dev.values())
if __name__=="__main__":
    torch.set_num_threads(1);CORP=s.old.load_corpus("trace_corpus")
    arms=list(itertools.product((0,.2,1,4),(0,1)))
    with ProcessPoolExecutor(6) as ex:
        vals=list(ex.map(fit,[(seed,c,f,32) for c,f in arms for seed in s.SEEDS]))
        best=max(range(2,8),key=lambda i:sum(vals[3*i:3*i+3]))
        selected=sorted(set([arms[0],(0,arms[best][1]),arms[best]]))
        (ROOT/"selection.json").write_text(json.dumps(dict(arms=arms,screen=vals,selected=selected)))
        list(ex.map(fit,[(seed,c,f,128) for c,f in selected for seed in s.SEEDS]))
