"""Collect final paired contrasts; cluster the historical revisions by held world grid."""
from collect import *
def hist(tag):return [read(ROOT/f'mix-{seed}-{tag}.json')['standard'] for seed in s.SEEDS]
def grids(ds,bs,k):
    rng=np.random.default_rng(2193);draws=0
    for seed,d,b in zip(s.SEEDS,ds,bs):
        _,(_,ws)=s.old.split(seed);v=np.asarray(d[k])-np.asarray(b[k]);keys=[s.old.key(w) for w in ws for f in range(4) if s.old.parity(w,f)==1]
        sums=np.array([v[[q==key for q in keys]].sum() for key in sorted(set(keys))])
        draws+=sums[rng.integers(len(sums),size=(4000,len(sums)))].sum(1)
    return np.quantile(draws,[.025,.975]).tolist()
def main():
    ds=hist('control');bs=[read(ROOT.parent/'cog-causal-training-020'/f'audit-{seed}-full-0.json') for seed in s.SEEDS]
    d={'revision':{k:dict(before=sum(sum(b[k]) for b in bs),after=sum(sum(a[k]) for a in ds),interval=grids(ds,bs,k)) for k in ds[0]},'preserve':{}}
    r={}
    for mode in ('address','role','role_value'):
        arr=[read(ROOT/f'random-preserve-{seed}-{mode}.json') for seed in s.SEEDS]
        r[mode]=[flags(a['random']) for a in arr]
        d['preserve'][mode]={k:[int(flags(a[k]).sum()) for a in arr] for k in arr[0]}
    d['preserve_intervals']={base:case_interval(r['role_value'],r[base]) for base in ('role','address')}
    (ROOT/'final.json').write_text(json.dumps(d,indent=2))
if __name__=='__main__':main()
