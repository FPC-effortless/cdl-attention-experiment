import torch,numpy as np,json,time
from torch import nn
import sys
sys.path.insert(0,str(__import__("pathlib").Path(__file__).parent.parent/"cog_lr_006"))
from geometry006 import *
OUT=__import__("pathlib").Path(__file__).parent
@torch.no_grad()
def run():
 torch.set_num_threads(2);torch.set_num_interop_threads(1);a=np.load(ROOT/'episodes.npz');rows=[r for r in json.loads((ROOT/'extension_predictions.json').read_text()) if r['size']==8];N=len(rows);bits=torch.tensor(BITS,dtype=torch.bool);res=[];allpred=[]
 for policy in ['targeted']:
  h=np.array([r[policy]['selected'] for r in rows]);ref=np.zeros_like(a['target'])
  for i,(g,r,d) in enumerate(h):
   s=int(a['size'][i]);ref[i,:s,:s]=evolve(a['q'][i,:s,:s],g,r,d)
  for kind in ['HH','U']:
   bank=torch.load(ROOT.parent/'cog_lr_005'/f'{kind}_rule_slots.pt',weights_only=True)['slots'];
   for seed in [3101,3102,3103]:
    sd=torch.load(ROOT.parent/'cog_lr_003'/f'{kind}_structured_end_{seed}.pt',weights_only=True);dec=nn.Sequential(nn.Linear(8,192),nn.GELU(),nn.Linear(192,8));dec.load_state_dict({k[len('decoder.'):]:v for k,v in sd.items() if k.startswith('decoder.')});dec.eval();pred=np.zeros_like(ref);st=time.monotonic()
    for s in [6,8,12]:
     for g in range(28):
      o1,o2=OFF[PAIRS[g]];o1=tuple(o1);o2=tuple(o2)
      ids=np.flatnonzero((a['size']==s)&(h[:,0]==g))
      for ix in np.array_split(ids,max(1,(len(ids)+31)//32)):
       if not len(ix):continue
       p=torch.tensor(a['q'][ix,:s,:s],dtype=torch.float32);b=bank[h[ix,1]];ds=h[ix,2];final=p.clone()
       for d in range(1,int(ds.max())+1):
        z=torch.stack([torch.roll(p,o1,(-2,-1)),p,torch.roll(p,o2,(-2,-1))],-1);probs=torch.where(bits[None,None,None],z[...,None,:],1-z[...,None,:]).prod(-1);v=torch.einsum('bhwk,bkv->bhwv',probs,b);p=dec(v)[...,:2].softmax(-1)[...,1];final[ds==d]=p[ds==d]
       pred[ix,:s,:s]=(final>=.5).numpy().astype(np.uint8)
    agree=(pred==ref).all((1,2));correct=(pred==a['target']).all((1,2));record=dict(policy=policy,kind=kind,seed=seed,n=N,agreement=int(agree.sum()),correct=int(correct.sum()),seconds=time.monotonic()-st);print(record,flush=True);res.append(record);allpred.append(pred)
 np.savez_compressed(OUT/'larger_replay_predictions.npz',pred=np.stack(allpred));(OUT/'larger_replay_summary.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':run()
