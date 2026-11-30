import json, torch
from pathlib import Path
import experiment as e
P=Path(__file__).parent
torch.set_num_threads(1);torch.set_num_interop_threads(1)
report={}
for folder,base in [(P,412000),(P/'extended',414000)]:
 for p in sorted(folder.glob('*_*.json')):
  d=json.load(open(p))
  if 'audit' not in d:continue
  seed=d['seed'];width=d.get('width',128);m=e.Model(d['kind'],width);checkpoint=torch.load(p.with_suffix('.pt'),weights_only=True,map_location='cpu');m.load_state_dict(checkpoint['model']);assert checkpoint['step']==d['steps'];actual=e.evaluate(m,base+seed,n=256);errors=[]
  for model in actual:
   for h in ['24','128','switch24','stationary24']:
    for field in ['nrmse','diverged']:errors.append(abs(actual[model][h][field]-d['audit'][model][h][field]))
   errors.append(abs(actual[model]['query_rmse']-d['audit'][model]['query_rmse']))
  key=str(p.relative_to(P));report[key]={'step':checkpoint['step'],'maximum_absolute_difference':max(errors),'matched':max(errors)<=1e-6};print(key,report[key],flush=True)
(P/'replay.json').write_text(json.dumps(report,indent=2));assert all(x['matched'] for x in report.values())
