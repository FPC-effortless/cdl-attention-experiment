"""Summarize per-query intervention transitions, paired world effects and retrieval scores."""
import json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text())

def delta(a,b):
    # Keep all markers and the three fitted seeds together as a single world cluster.
    d=(b-a).sum((0,1))
    rng=np.random.default_rng(388351)
    boot=d[rng.integers(len(d),size=(4096,len(d)))].sum(1)
    return dict(change=d.sum(0).tolist(),ci=np.percentile(boot,[2.5,97.5],axis=0).tolist())

def byte_results():
    summary={}
    for panel in ('primary','repeat'):
        by={}
        for f in (33,35):
            for p in (0,8,32):
                files=sorted(P.glob(f'byte-*-{f}-{p or 8}.json'))
                if len(files)!=3 or (not p and panel!='primary'):continue
                a=np.array([list(read(k)[panel if p else 'frozen'].values()) for k in files]);by[f,p]=a
                summary[f'{panel}-{f}-{p}']=a.sum((0,1,2)).tolist()
            if (f,32) in by and (f,8) in by:summary[f'{panel}-{f}-width']=delta(by[f,8],by[f,32])
            if (f,32) in by and (f,0) in by:summary[f'{panel}-{f}-parent']=delta(by[f,0],by[f,32])
    for p in (0,8,32):
        files=sorted(P.glob(f'bytecheck-*-{p}.json'))
        if len(files)==3:summary[f'additional-{p}']={k:np.array([read(f)[k] for f in files]).sum((0,1)).tolist() for k in read(files[0])}
    return summary

def interventions():
    all={}
    for f in sorted(P.glob('diag*.json')):
        s=read(f);e=np.array(s['energy']);out={};b=np.array(s['pred']['native']);wrong=b[:,2].astype(bool)
        for k,row in s['pred'].items():
            t,z,absent=np.array(row).T
            out[k]=dict(correct=int((t==z).sum()),absent=int(absent.sum()),corrected=int((t[wrong]==z[wrong]).sum()),persistent=int(absent[wrong].sum()),new_absent=int(absent[~wrong].sum()))
        all[f.stem]=dict(arms=out,mean_original_absent=e[wrong].mean(0).tolist(),mean_original_correct=e[b[:,0]==b[:,1]].mean(0).tolist())
    return all

def run():
    d=dict(byte=byte_results(),interventions=interventions(),retrieval={f.stem:read(f) for f in P.glob('eval-*.json')},progress={f.stem:read(f) for f in P.glob('progress-*.json')})
    (P/'summary.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':run()
