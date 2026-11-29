import json,torch
from pathlib import Path
from safetensors.torch import load_file
from probe import Probe,score
from mixed import tensors
from run003 import make,SHA
P=Path(__file__).resolve().parent
if __name__=='__main__':
 torch.set_num_threads(1);torch.set_num_interop_threads(1);panels=json.load((P/'mixed_panels.json').open())['test'];count=0;reloaded=0
 for arm in ['NN','SS','RR','BB']:
  m=make(arm).eval();m.load_state_dict(load_file(str(P/'runs'/arm/'weights.safetensors')),strict=True)
  data={k:(tensors(m,v),tensors(m,v,True) if 'cx' in v[0] else None) for k,v in panels.items()}
  for path in sorted((P/'mixed').glob(arm+'-*')):
   r=json.load((path/'result.json').open());assert SHA(path/'weights.safetensors')==r['checkpoint_sha'];w=load_file(str(path/'weights.safetensors'));mu=w.pop('normalization.mean');sd=w.pop('normalization.scale');p=Probe().eval();p.load_state_dict(w,strict=True);reloaded+=1
   for k,(a,b) in data.items():
    for name,v in [('original',a),('counterfactual',b)]:
     if v is None:continue
     s=score(p,(v[0]-mu)/sd,v[1],v[2]);assert s['pred']==r['panels'][k][name]['pred'];count+=2*s['n']
 (P/'MIX_RELOAD.json').write_text(json.dumps({'reloaded':reloaded,'exact_prediction_replays':count},indent=2));print(reloaded,count)
