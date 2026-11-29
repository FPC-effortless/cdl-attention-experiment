from pathlib import Path
import json
import numpy as np
root=Path(__file__).resolve().parent
data=[json.loads((root/f'later-{s}.json').read_text()) for s in (9731,9743,9769)]
flags={k:np.array([d['flags'][k] for d in data],bool) for k in data[0]['flags']}
base=flags['False-None'];selected=base[...,0].all((2,3))&~base.all((2,3,4))
res={}
for k,m in flags.items():
    def score(v):
        return dict(reversals=int(v[...,0].all(2).sum()),strict=int(v.all((1,2,3)).sum()),correct_by_owner=v.sum((0,1,2)).tolist())
    res[k]=dict(all=score(m.reshape(-1,2,2,4)),selected=score(m[selected]))
res['mean_effective_gain_and_intended_overlap']=np.array([d['gain_address'] for d in data]).mean((0,1)).tolist()
(root/'later-summary.json').write_text(json.dumps(res,indent=2))
