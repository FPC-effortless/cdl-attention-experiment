"""Matched fine-tunes of first-layer write address and gain, with optional interference loss."""
from study031 import *
ARMS=[(a,b) for a in (0,1) for b in (0,1)]
def fitjob(seed):
    torch.set_num_threads(1);fit,dev,test=panels()
    forbid={key(w) for w,n,p in dev+test};forbid_names={x for w,n,p in dev+test for x in n}
    trainrows=[(w,n) for w,n,*_ in training(seed+3100) if key(w) not in forbid and not forbid_names.intersection(n)][:80]
    assert len(trainrows)==80
    ds={}
    for scope,penalty in ARMS:
        m=winner_model(seed,'prefix');l=m.parent.core.blocks[0]
        with torch.no_grad():coef=scope_fit(m,fit)
        h=install(m,coef,scope,0);m.requires_grad_(False)
        for mod in (l.address,l.write):mod.requires_grad_(True)
        opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.0003)
        rng=np.random.default_rng(seed+31600)
        for w,n in trainrows:
            p=words(rng,int(rng.choice([4,6,7])),rng.choice(['first','middle','last','wide']))
            src=int(rng.integers(2));rows=make_rows(w,n,p,src,'match','far')
            t=rows[0][0];logs=list(re.finditer(r'Log: +[A-Za-z]+:([0-3])\. ',t));bounds=[i.start(1) for i in logs]
            rd=t.index('.',t.index(p[src]+':'))-1
            reg=[]
            def watch(k,v,q,g,b):
                if penalty:
                    for at,prior in [(rd,[1]),(bounds[2],[0,1]),(bounds[3],[0,1,2])]:
                        with torch.no_grad():seen=native(k[:,:at],v[:,:at],q[:,:at],g[:,:at],b)[1]
                        a=k[:,at];res=v[:,at]-(a[:,None]@seen).squeeze(1)
                        refs=q[:,-1].detach().reshape(2,4,-1)[:,prior].repeat_interleave(4,0)
                        overlap=(refs*a[:,None]).sum(-1)
                        reg.append((g[:,at].square()*res.square().sum(-1)*overlap.square().mean(1)).mean())
                return native(k,v,q,g,b)
            altlayer.delta=watch
            try:z=m(s.old.ids([t for t,_ in rows]))[:,-1];loss=F.cross_entropy(z,torch.tensor([v for t,v in rows]))
            finally:altlayer.delta=native
            if reg:loss=loss+torch.stack(reg).mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([*l.address.parameters(),*l.write.parameters()],1);opt.step()
        tag=f'{scope}-{penalty}';torch.save({k:v for k,v in m.state_dict().items() if k.startswith(('parent.core.blocks.0.address.','parent.core.blocks.0.write.'))},ROOT/f'update-{seed}-{tag}.pt')
        with torch.no_grad():ds[tag]=evaluate(m,dev).tolist()
        if h:h.remove()
    (ROOT/f'fitdev-{seed}.json').write_text(json.dumps(ds))
@torch.inference_mode()
def testjob(job):
    seed,best=job;fit,dev,test=panels();out={}
    for tag in dict.fromkeys([best,'0-0','1-0','0-1','1-1']):
        a,b=map(int,tag.split('-'));m=winner_model(seed,'prefix');coef=scope_fit(m,fit);m.load_state_dict(torch.load(ROOT/f'update-{seed}-{tag}.pt',weights_only=True),strict=False)
        h=install(m,coef,a,0)
        out[tag]=evaluate(m,test).tolist()
        if h:h.remove()
    (ROOT/f'fittest-{seed}.json').write_text(json.dumps(out))
if __name__=='__main__':
    import time
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(fitjob,SEEDS));d=agg('fitdev')
        while not all((ROOT/f'dev-{i}.json').exists() for i in SEEDS):time.sleep(1)
        base=agg('dev')['0,0'].sum((0,1))
        def score(k):
            a,b,c=d[k].sum((0,1))-base
            return (int(a>0 and b>=0 and c>0),int(c),int(b),int(a))
        best=max(d,key=score);(ROOT/'fit-choice.json').write_text(json.dumps(dict(best=best,scores={k:score(k) for k in d})))
        list(ex.map(testjob,[(i,best) for i in SEEDS]))
