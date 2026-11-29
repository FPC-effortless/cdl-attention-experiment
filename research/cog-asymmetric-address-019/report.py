"""Paired effects within held world grids, conditional on the three seeds."""
from search19 import *
def bootstrap(per_seed):
    rng=np.random.default_rng(202619)
    draws=0
    for seed,v in zip(s.SEEDS,per_seed):
        _,(_,ws)=s.old.split(seed)
        ks=[s.old.key(w) for w in ws for f in range(4) if s.old.parity(w,f)==1]
        sums=np.array([v[[x==k for x in ks]].sum() for k in sorted(set(ks))])
        draws=draws+sums[rng.integers(len(sums),size=(4000,len(sums)))].sum(1)
    return np.quantile(draws,[.025,.975]).tolist()
def joint(flags):
    a=np.asarray(flags,int)
    return dict(earlier=a[:,:4].all(1),later=a[:,4:].all(1),all_eight=a.all(1))
def compare(ds,bs):
    out={}
    for k in ds[0]:
        dif=[np.asarray(a[k],int)-np.asarray(b[k],int) for a,b in zip(ds,bs)]
        out[k]=dict(treated=int(sum(np.sum(a[k]) for a in ds)),control=int(sum(np.sum(b[k]) for b in bs)),by_seed=[int(v.sum()) for v in dif],interval=bootstrap(dif))
    return out
def get(name):return json.loads((ROOT/name).read_text())
if __name__=="__main__":
    out={}
    for freeze in (0,1):
        arms=[]
        for coef in (0,.2):
            rs=[get(f'audit-{seed}-{coef}-{freeze}.json') for seed in s.SEEDS]
            for d in rs:d.update(joint(d.pop('joint')))
            arms.append(rs)
        out[f'margin-freeze-{freeze}']=compare(arms[1],arms[0])
    occ=[get(f'occupancy-{seed}.json')['flags'] for seed in s.SEEDS]
    for k in occ[0]:
        if k!='native' and not k.endswith('mean'):
            out[k]=compare([joint(d[k]) for d in occ],[joint(d[k+'-mean']) for d in occ])
    out['sensitivity']={seed:np.mean(get(f'sensitivity-{seed}.json'),0).tolist() for seed in s.SEEDS}
    (ROOT/'summary.json').write_text(json.dumps(out,indent=2))
