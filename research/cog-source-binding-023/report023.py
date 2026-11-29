import hashlib,json,zipfile
from pathlib import Path
import numpy as np
from collections import defaultdict
p=Path(__file__).resolve().parent
scores=json.loads((p/'selection.json').read_text())
best=max(scores,key=scores.get)
arms=list(dict.fromkeys(['parent','0-0-0',best]))
def read(name):return json.loads((p/name).read_text())
def cells(prefix):
    result={}
    for arm in arms:
        by=[read(f'{prefix}-{seed}-{arm}.json') for seed in (9731,9743,9769)]
        result[arm]={}
        for cond in by[0]:
            a=np.array([d[cond] for d in by]).reshape(3,-1,2,4)
            result[arm][cond]=dict(strict=a.all((2,3)).sum(1).tolist(),revised=a[:,:,:,0].all(2).sum(1).tolist(),untouched=a[:,:,:,1:].all((2,3)).sum(1).tolist())
    return result
def effects():
    result={}
    for arm in arms:
        samples=[read(f'margin-{s}-{arm}.json') for s in (9731,9743,9769)]
        def contrasts(d):
            m={k:np.mean(v) for k,v in d.items()}
            return dict(first_F_minus_T=((m['File']-m['Tile'])+(m['Fale']-m['Tale']))/2,
                        second_i_minus_a=((m['File']-m['Fale'])+(m['Tile']-m['Tale']))/2,
                        full=m['File']-m['Tale'],proof=m['Proof']-m['Fable'],truth=m['Truth']-m['Story'],
                        valid=m['Valid']-m['Bogus'],evidence=m['Evidence']-m['Hearsay'])
        result[arm]=[contrasts(d) for d in samples]
    return result
r=dict(dev=scores,selected=best,standard=cells('test'),repeated=cells('ind'),margins=effects())
assert all(sum(d['same_label_1']['strict'])==0 for d in r['repeated'].values())
(p/'summary.json').write_text(json.dumps(r,indent=2))
out=Path('/mnt/data/COG_023_source_binding_evidence.zip')
files=sorted(list(p.glob('*.json'))+list(p.glob('*.py'))+list(p.glob('*.md'))+[p/f'{seed}-{best}.pt' for seed in (9731,9743,9769)])
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for f in files:z.write(f,f.name)
    z.writestr('sha256.json',json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2))
with zipfile.ZipFile(out) as z:assert z.testzip() is None
print('winner',best,scores)
for k in ('standard','repeated'):
    print(k)
    for arm,conds in r[k].items():print(arm,{c:v['strict'] for c,v in conds.items()})
print(r['margins'])
