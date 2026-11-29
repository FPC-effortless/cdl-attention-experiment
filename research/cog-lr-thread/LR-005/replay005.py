import torch,numpy as np,json,time
from torch import nn
from pathlib import Path
from grid005 import AXES,RULES,evolve
ROOT=Path(__file__).parent;LR3=ROOT.parent/'cog_lr_003'
@torch.no_grad()
def run():
 torch.set_num_threads(2);torch.set_num_interop_threads(1);a=np.load(ROOT/'episodes.npz');records=json.loads((ROOT/'results.json').read_text());meta=a['hidden'];N=len(meta);outs=[];summary=[];bits=torch.tensor(((np.arange(8)[:,None]>>np.array([2,1,0]))&1),dtype=torch.float32)
 for kind in ['HH','U']:
  cache=torch.load(ROOT/f'{kind}_rule_slots.pt',weights_only=True)['slots'];hyp=np.array([r['methods'][kind].get('policies',{}).get('targeted',{}).get('predicted_hypothesis',-1) for r in records]);valid=hyp>=0
  refs=np.zeros((N,12,12),np.uint8)
  for i in np.flatnonzero(valid):
   s=int(meta[i,3]);refs[i,:s,:s]=evolve(a['q'][i,:s,:s],hyp[i]//256,RULES[hyp[i]%256],int(meta[i,2]))
  for seed in [3101,3102,3103]:
   sd=torch.load(LR3/f'{kind}_structured_end_{seed}.pt',weights_only=True);dec=nn.Sequential(nn.Linear(8,192),nn.GELU(),nn.Linear(192,8));dec.load_state_dict({k[len('decoder.'):]:v for k,v in sd.items() if k.startswith('decoder.')});dec.eval();row=dec(cache);row_acc=int((row.argmax(-1)==torch.from_numpy(RULES)).sum());other=float(row.softmax(-1)[...,2:].sum(-1).mean());pred=np.zeros_like(refs);confidence=np.zeros(N);t0=time.monotonic()
   for s in [6,8,12]:
    for d in [1,2,4,8]:
     for axis,(u,v) in enumerate(AXES):
      ids=np.flatnonzero(valid&(meta[:,3]==s)&(meta[:,2]==d)&(hyp//256==axis))
      for ix in np.array_split(ids,max(1,(len(ids)+31)//32)):
       if len(ix)==0:continue
       p=torch.tensor(a['q'][ix,:s,:s],dtype=torch.float32);bank=cache[hyp[ix]%256]
       for _ in range(d):
        z=torch.stack([torch.roll(p,(u,v),(-2,-1)),p,torch.roll(p,(-u,-v),(-2,-1))],-1);probs=torch.where(bits.bool()[None,None,None],z[...,None,:],1-z[...,None,:]).prod(-1);slot=torch.einsum('bhwk,bkv->bhwv',probs,bank);p=dec(slot)[...,:2].softmax(-1)[...,1]
       pred[ix,:s,:s]=(p>=.5).numpy().astype(np.uint8);confidence[ix]=torch.maximum(p,1-p).mean((1,2)).numpy()
   agree=(pred==refs).all((1,2))&valid;truth=(pred==a['target']).all((1,2))&valid
   res={'kind':kind,'seed':seed,'row_correct':row_acc,'row_total':2048,'mean_outside_binary_probability':other,'agreement':int(agree.sum()),'correct':int(truth.sum()),'n':N,'valid':int(valid.sum()),'seconds':time.monotonic()-t0,'by_depth':{str(d):{'n':int((meta[:,2]==d).sum()),'agreement':int((agree&(meta[:,2]==d)).sum()),'correct':int((truth&(meta[:,2]==d)).sum())} for d in [1,2,4,8]},'mean_cell_confidence':float(confidence[valid].mean())};summary.append(res);outs.append(pred);print(res,flush=True)
 np.savez_compressed(ROOT/'continuous_predictions.npz',pred=np.stack(outs));(ROOT/'continuous_summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':run()
