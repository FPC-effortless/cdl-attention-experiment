import json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
seeds=(9731,9743,9769)
def read(f):return json.loads((D/f).read_text())
r=[read(f"seed-{s}.json") for s in seeds];summary={}
for p in r[0]:
    a={k:np.concatenate([row[p]['data'][k] for row in r]) for k in r[0][p]['data']}
    y=a.pop('truth');good={k:(v==y).all(1) for k,v in a.items()}
    el=~good['native']&good['kvgr'];sw=(a['native']!=a['kvgr']).any(1)
    summary[p]=dict(eligible=int(el.sum()),changed=int(sw.sum()),conditions={k:dict(strict=int(v.sum()),rescues=int((v&el).sum()),lost=int((good['native']&~v).sum()),exact_switch=int((((a[k]==a['kvgr']).all(1))&sw).sum())) for k,v in good.items()},maxerr=max(row[p]['maxerr'] for row in r))
a=[read(f"read-{seed}.json") for seed in seeds]
summary['read']={k:sum(int((np.array(d[k])==d['truth']).all(1).sum()) for d in a) for k in ('native','protect_query','rotated_control','no_writes')}
summary['read']['median_rank']=float(np.median(np.concatenate([d['projection_rank'] for d in a])))
fits=list(D.glob('fit-*.json'))
if len(fits)==9:
    summary['training']={m:{p:sum(read(f"fit-{seed}-{m}.json")[p]['strict'] for seed in seeds) for p in ('F_trust','T_trust','original','unseen')} for m in ('F_trust','T_trust','crossed')}
(D/'summary.json').write_text(json.dumps(summary,indent=2))
keys=[read(f"key-{seed}.json") for seed in seeds]
summary['address']={k:sum(int((np.asarray(r[k])==r['truth']).all(1).sum()) for r in keys) for k in ('direct','old_keys','rotated')}
summary['address'].update({k:float(np.mean(np.concatenate([r[k] for r in keys]))) for k in ('energy','rot_energy')})
summary['address']['per_seed']={seed:{k:int((np.asarray(r[k])==r['truth']).all(1).sum()) for k in ('direct','old_keys','rotated')} for seed,r in zip(seeds,keys)}
(D/'summary.json').write_text(json.dumps(summary,indent=2))
