import json,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
def read(stage):
    return [json.loads((root/f'{stage}-{s}.json').read_text()) for s in (9731,9743,9769)]
def table(files):
    def walk(ds):
        if isinstance(ds[0],dict):return {k:walk([d[k] for d in ds]) for k in ds[0]}
        a=np.array(ds)
        return a.sum((0,1)).tolist() if a.ndim==3 else float(a.max())
    return walk(files)
def compare(ds,x,y,tag):
    a=np.array([d[x][tag] for d in ds]);b=np.array([d[y][tag] for d in ds]);n=a.shape[1];diff=(a-b).sum(0)
    ix=np.random.default_rng(32337).integers(n,size=(10000,n))
    return dict(gain=diff.sum(0).tolist(),interval=np.percentile(diff[ix].sum(1),[2.5,97.5],axis=0).T.tolist(),by_seed=(a-b).sum(1).tolist())
def energies(ds):
    res={}
    for tag in ds[0]:
        a=np.array([d[tag] for d in ds])
        def auc(pos,neg):
            # Tie-aware probability for a random revision versus random assertion.
            neg=np.sort(neg.ravel());p=pos.ravel()
            return float(((neg.searchsorted(p,'left')+neg.searchsorted(p,'right'))/(2*len(neg))).mean())
        res[tag]={}
        for j,label in enumerate(('read','write')):
            v=a[...,j];pos=v[...,2];res[tag][label]=dict(median_by_event=np.median(v,axis=(0,1,2)).tolist(),late_auc=[auc(z[...,2],z[...,3:]) for z in v],all_auc=[auc(z[...,2],z[...,[0,1,3,4]]) for z in v],within_episode_late_win=float((pos[...,None]>v[...,3:]).mean()))
    return res
def main():
    c=read('full');s={'marker':table(read('markers')),'energy':energies(read('energy')),'test':table(read('test')),'confirmation':table(c),'worlds':len(c[0]['parent']['Log'])}
    s['paired']={k:compare(c,'trained','parent',k) for k in ('Log','Tag','Note','Memo','bare','freshC')}
    (root/'summary.json').write_text(json.dumps(s,indent=2))
if __name__=='__main__':main()
