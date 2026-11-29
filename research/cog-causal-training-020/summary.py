from causal_fit import *
def load(path):return json.loads(path.read_text())
def flags(tag,seed):
    basedir=ROOT/'duration384' if tag.startswith('long_') else ROOT
    tag=tag.removeprefix('long_')
    cases=load(basedir/f'audit-{seed}-{tag}.json')
    f=basedir/f'joint-{tag}'/f'transfer--1-{seed}.json'
    if f.exists():
        for k,a in load(f)['results'].items():
            cases['eight_'+k]=np.array(a).all(1).astype(int)
    return {k:np.array(v,dtype=int) for k,v in cases.items()}
def summary():
    tags=['ordinary-0','paired-0','transplant-0','curriculum-0','full-0','long_ordinary-0','long_paired-0','parent-0']
    scores={t:[flags(t,seed) for seed in s.SEEDS] for t in tags}
    out={'total':{},'delta':{},'by_seed':{}}
    for t,ds in scores.items():
        out['by_seed'][t]={seed:{k:int(v.sum()) for k,v in d.items()} for seed,d in zip(s.SEEDS,ds)}
        out['total'][t]={k:int(sum(d[k].sum() for d in ds)) for k in ds[0]}
    for t,b in [('transplant-0','ordinary-0'),('transplant-0','paired-0'),('curriculum-0','full-0'),('full-0','long_ordinary-0'),('full-0','long_paired-0'),('full-0','parent-0')]:
        result={}
        for k in scores[t][0].keys() & scores[b][0].keys():
            draws=0;rng=np.random.default_rng(2020)
            for seed,a,baseline in zip(s.SEEDS,scores[t],scores[b]):
                diff=a[k]-baseline[k];_,(_,ws)=s.old.split(seed)
                keys=[s.old.key(w) for w in ws for f in range(4) if s.old.parity(w,f)==1]
                v=np.array([diff[[x==key for x in keys]].sum() for key in sorted(set(keys))])
                draws+=v[rng.integers(len(v),size=(4000,len(v)))].sum(1)
            result[k]=np.quantile(draws,[.025,.975]).tolist()
        out['delta'][t+' vs '+b]=result
    (ROOT/'summary.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':summary()
