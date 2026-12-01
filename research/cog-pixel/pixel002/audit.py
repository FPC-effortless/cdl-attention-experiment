"""Read-back reproducibility, counterfactual caption and coverage audit."""
import json,hashlib,math,sys,glob
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from pixel_model import match_parameters,caption_ids
from procedural import COLORS

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
@torch.inference_mode()
def ce(m,x,y,c):
 total=fg=0.;n=fn=0
 for i in range(0,len(x),8):
  t=y[i:i+8];z=m(x[i:i+8],c[i:i+8]);l=F.cross_entropy(z.flatten(0,1),t.flatten(),reduction='none').reshape_as(t);mask=t!=0;total+=l.sum().item();fg+=l[mask].sum().item();n+=t.numel();fn+=mask.sum().item()
 return {'bpp':total/n/math.log(2),'fg_bpp':fg/fn/math.log(2)}
def main():
 torch.set_num_threads(1);data=np.load('procedural.npz');p=torch.from_numpy(data['pixels'].astype(np.int64));s=data['split'];a=data['attrs'];caps=json.loads(Path('captions.json').read_text());h=json.loads(Path('image_hashes.json').read_text());assert len(set(h))==len(p) and all(hashlib.sha256(y.astype(np.uint8).tobytes()).hexdigest()==z for y,z in zip(p.numpy(),h));assert not set(map(tuple,a[s==0,:2]))&set(map(tuple,a[s==2,:2]));assert max(map(lambda z:len(z.encode()),caps))<=48
 for f in sorted(Path('runs').glob('*/metrics.json')):
  r=json.loads(f.read_text());out=f.parent;cfg=r['config'];dest=out/'caption_audit.json'
  if dest.exists():continue
  assert sha(out/'model.pt')==r['checkpoint_sha256'] and sha('procedural.npz')==cfg['dataset_sha256'] and sha('captions.json')==cfg['caption_sha256'] and sha(out/'order.npy')==cfg['order_sha256'];order=np.load(out/'order.npy');assert order.shape==(96,8) and np.all(s[order]==0)
  expected=np.random.default_rng(cfg['seed']+1234).choice(np.flatnonzero(s==0),(96,8),replace=True);assert np.array_equal(order,expected)
  m,ff,n=match_parameters(cfg['arm'],colors=19);assert n==cfg['params'];m.load_state_dict(torch.load(out/'model.pt',weights_only=True));m.eval();results={'train_unique':int(len(np.unique(order))),'checkpoint_reloaded':True,'splits':{}}
  for k,ids in cfg['panels'].items():
   ids=np.array(ids);assert np.all(s[ids]==int(k));y=p[ids].reshape(-1,256);x=torch.cat((torch.full((len(ids),1),19),y[:,:-1]),1);correct=[caps[i] for i in ids];wrong=[COLORS[(a[i,1]+1)%6]+caps[i][len(COLORS[a[i,1]]):] for i in ids];blank=[' ']*len(ids);res={}
   for name,strings in [('correct',correct),('wrong_hue',wrong),('blank',blank)]:res[name]=ce(m,x,y,torch.tensor([caption_ids(z,48) for z in strings]));
   assert abs(res['correct']['bpp']-r[k]['teacher_forced_bpp'])<1e-6
   results['splits'][k]=res
  dest.write_text(json.dumps(results,indent=2));print('audited',out,flush=True)
if __name__=='__main__':main()
