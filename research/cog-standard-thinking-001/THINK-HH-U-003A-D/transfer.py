import numpy as np,torch,json
from pathlib import Path
from safetensors.torch import load_file
from torch.nn import functional as F
from run003 import make,flatten_state,SHA
from probe import Probe,score
P=Path(__file__).resolve().parent

def gen(n):
 rng=np.random.default_rng(35000+n//2);rows=[]
 for _ in range(128):
  keys=rng.choice(8,n,replace=False);vals=rng.choice(8,n,replace=False);q=rng.choice(keys,2,replace=False);alt=vals.copy();alt[np.where(keys==q[0])[0][0]]=rng.choice([v for v in range(8) if v not in vals]);
  def render(v):
   h=''.join(f'{k}{chr(65+int(a))};' for k,a in zip(keys,v));return [[*map(ord,h+'?'+str(k)+':')] for k in q],[int(v[np.where(keys==k)[0][0]])+65 for k in q]
  x,y=render(vals);cx,cy=render(alt);rows.append({'x':x,'y':y,'cx':cx,'cy':cy})
 return rows

def get(m,x):
 bank=[];full=[]
 with torch.inference_mode():
  for b in x.split(32):
   _,M=m(b[:,0,:-3],carry=True);v=torch.cat([s[1].reshape(len(b),-1) for s in M[0]],-1);u=torch.cat([t.reshape(len(b),-1) for t in flatten_state(M) if t.is_floating_point()],-1);bank.append(F.pad(v,(0,800-v.shape[-1])));full.append(F.pad(u,(0,800-u.shape[-1])))
 return {'bank':torch.cat(bank),'full':torch.cat(full)}

def main():
 torch.set_num_threads(1); panels={str(n):gen(n) for n in (4,6)};(P/'transfer_panels.json').write_text(json.dumps(panels,separators=(',',':')));out=[]
 for arm in ['NN','SS','RR','BB']:
  m=make(arm).eval();m.load_state_dict(load_file(str(P/'runs'/arm/'weights.safetensors')),strict=True)
  for n,rows in panels.items():
   x=torch.tensor([r['x'] for r in rows]);y=torch.tensor([r['y'] for r in rows]);cx=torch.tensor([r['cx'] for r in rows]);cy=torch.tensor([r['cy'] for r in rows]);assert torch.equal(x[:,:,-3:],cx[:,:,-3:]);
   a=get(m,x);b=get(m,cx)
   for p in sorted((P/'probes').glob(arm+'-*')):
    r=json.loads((p/'result.json').read_text()); assert SHA(p/'weights.safetensors')==r['checkpoint_sha'];w=load_file(str(p/'weights.safetensors'));mean=w.pop('normalization.mean');scale=w.pop('normalization.scale');probe=Probe();probe.load_state_dict(w,strict=True);probe.eval();v=r['view'];s=score(probe,(a[v]-mean)/scale,x[:,:,-3:],y);cs=score(probe,(b[v]-mean)/scale,cx[:,:,-3:],cy);both=int(((torch.tensor(s['pred'])==y).all(-1)&(torch.tensor(cs['pred'])==cy).all(-1)).sum());out.append({'arm':arm,'view':v,'seed':r['seed'],'records':int(n),'original':s,'counterfactual':cs,'paired_both':both})
  print(arm,'complete',flush=True)
 (P/'transfer.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':main()
