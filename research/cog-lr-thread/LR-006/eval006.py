import sys,time,json
from pathlib import Path
import numpy as np,torch
from geometry006 import *
from rank006 import SEEDS
sys.path.append(str(ROOT.parent/'cog_lr_005'))
from acquisition005 import Assoc as OldAssoc
from torch.nn import functional as F
@torch.no_grad()
def run():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a=np.load(ROOT/'episodes.npz');cs=np.load(ROOT/'candidate_sets.npz');ranks=np.load(ROOT/'rank_scores.npz');labels=(a['table']!=3).all(-1);N=len(labels);rawx=torch.tensor(np.stack([raw(x,y) for x,y in zip(a['x'],a['y'])]).reshape(-1,32,4));scores={k:ranks[k] for k in ranks.files};auxstats={};tablespred={}
 for seed in [5101,5102,5103]:
  m=OldAssoc();m.load_state_dict(torch.load(ROOT.parent/'cog_lr_005'/f'acq_assoc_aux_{seed}.pt',weights_only=True));m.eval();pred=torch.cat([m(x,hard=True).argmax(-1) for x in rawx.split(128)]).numpy().reshape(N,28,8);tag=f'frozen_aux_{seed}';tablespred[tag]=pred;scores[tag]=100*(pred!=3).all(-1)-(pred==2).sum(-1);auxstats[tag]={'exact_tables':int((pred==a['table']).all(-1).sum()),'table_n':N*28,'consistent_correct':int(((pred!=3).all(-1)==labels).sum()),'candidate_sets_exact':int((pred==a['table']).all((1,2)).sum())};print(tag,auxstats[tag],flush=True)
 scores['exact_consistency']=100*labels-(a['table']==2).sum(-1);scores['random']=np.random.default_rng(60604).random(labels.shape);scores['majority']=np.zeros(labels.shape)
 names=list(scores);P=np.stack([np.argsort(-scores[k],axis=-1,kind='stable') for k in names]);rank=np.argsort(P,axis=-1);ks=[1,2,4,8,28];K=len(ks);M=len(names);out=np.zeros((M,K,N,7),np.int32);sel=np.full((M,K,N,3),-1,np.int16);t0=time.monotonic()
 # columns: true geometry retained, true hypothesis retained, nonempty, exact, apparent unique, false unique, all candidate hypotheses retained
 for i in range(N):
  h=cs['h'][cs['offset'][i]:cs['offset'][i+1]];h=h[np.lexsort((h[:,2],h[:,1],h[:,0]))];s=int(a['size'][i]);q=a['q'][i,:s,:s];t=a['target'][i,:s,:s];truth=a['truth'][i];z=output(h,q);g,c=groups(z);correct=(z==t).all((1,2));truthmask=(h==truth).all(1);masks=rank[:,i,h[:,0]][:,None,:]<np.array(ks)[None,:,None];out[:,:,i,0]=rank[:,i,truth[0]][:,None]<np.array(ks)[None,:];out[:,:,i,1]=(masks&truthmask).any(-1);out[:,:,i,2]=masks.any(-1);out[:,:,i,6]=masks.all(-1)
  # memoize results across identical masks to minimize repeated work
  memo={}
  for j in range(M):
   for k in range(K):
    mask=masks[j,k];key=np.packbits(mask).tobytes()
    if key not in memo:
     idx=np.flatnonzero(mask)
     if not len(idx):memo[key]=(0,0,0,[-1,-1,-1])
     else:
      cc=np.bincount(g[idx],minlength=len(c));p=idx[np.flatnonzero(cc[g[idx]]==cc.max())[0]];unique=int((cc>0).sum()==1);memo[key]=(int(correct[p]),unique,int(unique and not correct[p]),h[p])
    exact,unique,false,p=memo[key];out[j,k,i,3:6]=[exact,unique,false];sel[j,k,i]=p
  if (i+1)%512==0:print('rank eval',i+1,round(time.monotonic()-t0,1),flush=True)
 metrics=['geometry_recall','truth_retained','nonempty','correct','apparent_unique','false_unique','full_set_preserved'];summary={k:{str(w):dict(zip(metrics,out[j,l].sum(0).tolist())) for l,w in enumerate(ks)} for j,k in enumerate(names)};summary['n']=N;summary['frozen_table_transfer']=auxstats;summary['elapsed']=time.monotonic()-t0
 np.savez_compressed(ROOT/'ranking_evaluation.npz',names=np.array(names),ks=ks,metrics=np.array(metrics),counts=out,selected=sel,ranks=P,**tablespred);(ROOT/'ranking_summary.json').write_text(json.dumps(summary,indent=2));print({k:v['4'] for k,v in summary.items() if isinstance(v,dict) and '4' in v},flush=True)
if __name__=='__main__':run()
