"""Aggregate matched episode flags, retaining seeds and paired world uncertainty."""
import json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
seeds=(9731,9743,9769)
def read(name):
    return json.loads((root/name).read_text())
def flags(arrays):
    a=np.array(arrays,dtype=bool)
    rev=a[:,:,:,:,0].all(3)
    strict=a.all((2,3,4))
    return dict(reversal=int(rev.sum()),strict=int(strict.sum()),by_seed=rev.sum((1,2)).tolist())
def group(files):
    return {key:flags([f[key] for f in files]) for key in files[0]}
def main():
    best=read('all-choice.json')['best']
    results=dict(best=best,training={},frozen={},audit={},transfer={})
    for key,tags,out in [('test',['parent','000','010','110','111','prefix','adaptive','combined'],'training'),('cal',['sharp','prefix','both','adaptive'],'frozen')]:
        for t in tags:results[out][t]=group([read(f'{key}-{s}-{t}.json') for s in seeds])
    for t in set(['parent','000',read('final-choice.json')['best'],best]):
        files=[read(f'confirm-{s}-{t}.json') for s in seeds];detail={}
        for case in files[0]['flags']:
            detail[case]=group([f['flags'][case] for f in files])
            detail[case]['signal_mean']=np.array([f['signals'][case]['normal'] for f in files]).mean((0,1)).round(5).tolist()
        detail['temperature_threshold']=[[f['tau'],f['mu']] for f in files]
        results['audit'][t]=detail
    files=[read(f'transfer-{s}.json') for s in seeds]
    results['transfer']=group(files)
    def by_world(tag):
        a=np.array([f[f'{tag}-{tag}-7-first-far'] for f in files],bool)
        return a[:,:,:,:,0].all(3).mean((0,2)),a.all((2,3,4)).mean(0)
    ix=np.random.default_rng(29531).integers(48,size=(10000,48))
    results['paired_delta_95pct']=dict()
    for label,new,old in zip(['reversal','strict'],by_world(best),by_world('parent')):
        results['paired_delta_95pct'][label]=np.quantile((new-old)[ix].mean(1),[.025,.975]).tolist()
    (root/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
