import argparse,sys,json
from pathlib import Path
import numpy as np,torch
from decode_audit import panels,choose,metrics,sha

def main():
 a=argparse.ArgumentParser();a.add_argument('--source',required=True);a.add_argument('--out',required=True);args=a.parse_args();source=Path(args.source).resolve();sys.path.insert(0,str(source));from procedural import COLORS,SHAPES;torch.set_num_threads(1)
 d=np.load(source/'procedural.npz');p=d['pixels'];attrs=d['attrs'];train=np.flatnonzero(d['split']==0);out=Path(args.out);out.mkdir(exist_ok=False);res=[]
 for seed in (1001,1002):
  order=np.random.default_rng(seed+1234).choice(train,(192,8),replace=True)
  for step in (96,192):
   exposure=order[:step].ravel();pool=np.unique(exposure);counts=np.stack([(p[exposure]==k).sum(0) for k in range(19)],axis=-1);prob=(counts+.5)/(len(exposure)+9.5);z=torch.tensor(np.log(prob).reshape(-1,19),dtype=torch.float32);entry=dict(seed=seed,step=step,unique_exposed=int(len(pool)),splits={})
   for key,ids in panels(d).items():
    scores={};raw=dict(ids=ids,target=p[ids]);flat=z.repeat(len(ids),1)
    for mode in ('joint','occupancy','hue','sample'):
     gen=torch.Generator().manual_seed(seed+404);pred=choose(flat,mode,gen).reshape(-1,16,16).numpy();raw[mode]=pred;scores[mode]=metrics(pred,p[ids],attrs,ids)
    pred=[]
    for i in ids:
     dist=(attrs[pool][:,[0,2,3,4,5]]!=attrs[i,[0,2,3,4,5]])@np.array([10,1,1,1,1]);j=pool[dist.argmin()];im=p[j].astype(np.int64);pred.append(np.where(im==0,0,1+3*attrs[i,1]+(im-1)%3))
    pred=np.array(pred);raw['structured']=pred;scores['structured']=metrics(pred,p[ids],attrs,ids);np.savez_compressed(out/f'{seed}-{step}-{key}.npz',**raw);entry['splits'][key]=scores
   res.append(entry)
 (out/'metrics.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()
