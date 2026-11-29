from pathlib import Path
import numpy as np,json
root=Path(__file__).resolve().parent
def load(p):
    ds=[json.loads((root/f'{p}-{s}.json').read_text()) for s in (9731,9743,9769)]
    return {k:np.array([d[k] for d in ds]) for k in ds[0]}
def summarize(base,x):
    diff=(x-base).sum(0);rng=np.random.default_rng(31415)
    ci=np.percentile(diff[rng.integers(0,len(diff),(20000,len(diff)))].sum(1),[2.5,97.5],axis=0).T
    return dict(total=x.sum((0,1)).tolist(),by_seed=x.sum(1).tolist(),paired_delta=(x-base).sum((0,1)).tolist(),interval=ci.tolist())
a=load('test');b=load('fittest');c=load('replicate')
r={'first':{k:summarize(a['0,0'],v) for k,v in (a|b).items()},'replication':{},'pooled':{}}
win=json.loads((root/'fit-choice.json').read_text())['best']
for token in ['Log','Note']:
    r['replication'][token]={k:summarize(c['baseline_'+token],c[k+'_'+token]) for k in ('baseline','frozen',win)}
r['pooled']=summarize(np.concatenate((a['0,0'],c['baseline_Log']),1),np.concatenate((b[win],c[win+'_Log']),1))
(root/'summary.json').write_text(json.dumps(r,indent=2));print(json.dumps(r['pooled']))
