"""Checkpoint readback, original exposure matching, counterfactual caption sensitivity and independent generated-array scoring."""
import argparse,json,hashlib,math
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from pixel_v2 import match_parameters,caption_ids
from procedural import COLORS,SHAPES

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
@torch.inference_mode()
def ce(m,x,y,c,wrong,blank):
 total=fg=0.;n=fn=0;wc=bc=0.;dt=0.;dv=0.
 for i in range(0,len(x),8):
  t=y[i:i+8];z=m(x[i:i+8],c[i:i+8]);w=m(x[i:i+8],wrong[i:i+8]);b=m(x[i:i+8],blank[i:i+8]);mask=t!=0
  def loss(k):return F.cross_entropy(k.flatten(0,1),t.flatten(),reduction='none').reshape_as(t)
  l=loss(z);total+=l.sum().item();fg+=l[mask].sum().item();wc+=loss(w)[mask].sum().item();bc+=loss(b)[mask].sum().item();n+=t.numel();fn+=mask.sum().item();dv+=((z.softmax(-1)-w.softmax(-1)).abs().sum(-1)[mask]/2).sum().item()
 return {'bpp':total/n/math.log(2),'fg_bpp':fg/fn/math.log(2),'wrong_hue_delta_bpp':(wc-fg)/fn/math.log(2),'blank_delta_bpp':(bc-fg)/fn/math.log(2),'foreground_prediction_tvd':dv/fn}
def metrics(a,y,attrs):
 fg0=y!=0;fg1=a!=0;union=(fg0|fg1).sum((1,2));inter=(fg0&fg1).sum((1,2));hue=(((a.astype(np.int64)-1)//3)==attrs[:,1,None,None])&fg1
 return {'mean_iou':float(np.mean(inter/np.maximum(1,union))),'pixel_accuracy':float(np.mean(a==y)),'foreground_exact':float(np.sum((a==y)&fg0)/fg0.sum()),'predicted_foreground_fraction':float(fg1.mean()),'target_foreground_fraction':float(fg0.mean()),'requested_hue_fraction':float(hue.sum()/max(1,fg1.sum())),'nonempty':int(np.any(fg1,axis=(1,2)).sum()),'exact_images':int(np.all(a==y,axis=(1,2)).sum()),'n':len(y)}
def main():
 a_cli=argparse.ArgumentParser();a_cli.add_argument('--old-root',type=Path,default=Path('../pixel002'));a_cli.add_argument('--only',nargs='*');args=a_cli.parse_args();torch.set_num_threads(1);data=np.load('procedural.npz');p=torch.from_numpy(data['pixels'].astype(np.int64));s=data['split'];a=data['attrs'];caps=json.loads(Path('captions.json').read_text());h=json.loads(Path('image_hashes.json').read_text());assert len(set(h))==len(p) and all(hashlib.sha256(y.astype(np.uint8).tobytes()).hexdigest()==z for y,z in zip(p.numpy(),h));assert not set(map(tuple,a[s==0,:2]))&set(map(tuple,a[s==2,:2]));assert max(map(lambda z:len(z.encode()),caps))<=48
 for f in sorted(Path('runs').glob('*/metrics.json')):
  r=json.loads(f.read_text());out=f.parent
  if args.only and out.name not in args.only:continue
  cfg=r['config'];dest=out/'caption_audit.json';assert sha(out/'model.pt')==r['checkpoint_sha256'] and sha('procedural.npz')==cfg['dataset_sha256'] and sha('captions.json')==cfg['caption_sha256'] and sha(out/'order.npy')==cfg['order_sha256'];order=np.load(out/'order.npy');assert order.shape==(96,8) and np.all(s[order]==0)
  old=args.old_root/'runs'/f"{cfg['arm']}-{cfg['seed']}";assert sha(old/'order.npy')==cfg['order_sha256'] and cfg['panels']==json.loads((old/'config.json').read_text())['panels']
  m,ff,n=match_parameters(cfg['arm'],colors=19,variant=cfg['variant']);assert n==cfg['params'];m.load_state_dict(torch.load(out/'model.pt',weights_only=True));m.eval();results={'train_unique':int(len(np.unique(order))),'checkpoint_reloaded':True,'same_order_and_panel_as_002':True,'splits':{}}
  for k,ids in cfg['panels'].items():
   ids=np.array(ids);assert np.all(s[ids]==int(k));y=p[ids].reshape(-1,256);x=torch.cat((torch.full((len(ids),1),19),y[:,:-1]),1);correct=[caps[i] for i in ids];wrong=[COLORS[(a[i,1]+1)%6]+caps[i][len(COLORS[a[i,1]]):] for i in ids];blank=[' ']*len(ids)
   res=ce(m,x,y,*[torch.tensor([caption_ids(z,48) for z in strings]) for strings in (correct,wrong,blank)]);assert abs(res['bpp']-r[k]['teacher_forced_bpp'])<1e-6
   g=np.load(out/f'{k}_generation.npz');gi=g['ids'];assert gi.tolist()==ids[:12].tolist() and np.array_equal(g['target'],p[gi]);
   for mode in ('sample','greedy'):
    q=metrics(g[mode],g['target'],a[gi]);assert all(abs(q[t]-r[k][mode][t])<1e-6 for t in q)
   results['splits'][k]=res
  dest.write_text(json.dumps(results,indent=2));print(out,results['splits']['2'],flush=True)
if __name__=='__main__':main()
