"""Aggregate held-out cases and package the development-selected continuation."""
import hashlib
import json
import zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())
def aggregate(pattern):
    result=defaultdict(dict)
    for f in sorted(root.glob(pattern)):
        _,seed,arm=f.stem.split('-',2)
        result[arm][seed]={}
        for k,v in read(f).items():
            if k=='parameters':
                result[arm][seed][k]=v
                continue
            a=np.asarray(v,bool)
            result[arm][seed][k]={
                'worlds':len(a),'all16':int(a.all((1,2,3)).sum()),
                'revised_all4':int(a[:,:,:,0].all((1,2)).sum()),
                'same_source_both_rules':int(a[:,:,:,0].all(2).sum()),
                'revised_individual':int(a[:,:,:,0].sum()),
                'other_individual':int(a[:,:,:,1:].sum()),
                'other_all':int(a[:,:,:,1:].all((1,2,3)).sum())}
    return result
dev=aggregate('second-*.json')
def score(arm):
    return tuple(sum(row[k][m] for row in dev[arm].values() for k in ('names','joint'))
                 for m in ('all16','revised_all4','same_source_both_rules'))
best=max(sorted(dev),key=score)
results={'continuation_dev':{k:score(k) for k in dev},'dev_selected':best,'audit':aggregate('audit-*.json'),
         'scratch':aggregate('scratch-*.json'),'decode':{}}
for f in sorted(root.glob('decode-*.json')):
    a=np.array(read(f))
    results['decode'][f.stem]=a.mean((0,1)).tolist()
(root/'summary.json').write_text(json.dumps(results,indent=2))
print('dev',results['continuation_dev'],'winner',best)
for k,rows in results['audit'].items():
    print(k,{c:[sum(v[c][m] for v in rows.values()) for m in ('all16','revised_all4','same_source_both_rules','revised_individual')] for c in ('names','joint','relocated')})
print('scratch',[(arm,[r['names']['all16'] for r in seeds.values()]) for arm,seeds in results['scratch'].items()])
files=sorted(list(root.glob('*.json'))+list(root.glob('*.py'))+list(root.glob('*.md'))+list(root.glob('9*-'+best+'.pt')))
assert len(list(root.glob('second-*.json')))==18 and len(list(root.glob('9*.json')))==24
assert len(list(root.glob('scratch-*.json')))==6 and len(list(root.glob('9*-'+best+'.pt')))==3
assert len(list(root.glob('audit-*standard.json')))==6 and len(list(root.glob('audit-*crossed.json')))==6 and len(list(root.glob('audit-*margin.json')))==6
archive=Path('/mnt/data/COG_024_rule_reversal_evidence.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for f in files:z.write(f,f.name)
    z.writestr('sha256.json',json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
