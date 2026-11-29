import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np,torch,json,time
from torch import nn
from torch.nn import functional as F
from geometry006 import *
SEEDS=[6101,6102,6103];STEPS=320;BATCH=128

def batch(rng,n):
 g=rng.choice(TRAIN_G,n);r=rng.choice(TRAIN_R,n);cg=np.where(rng.random(n)<.5,g,rng.choice(TRAIN_G,n));p=rng.choice([.1,.25,.5],n);x=(rng.random((n,4,4))<p[:,None,None]).astype(np.uint8);neighbors=np.stack([np.roll(x,tuple(a),(-2,-1)) for a in OFF],1);idx=np.arange(n);a,b=PAIRS[g].T;k=4*neighbors[idx,a]+2*x+neighbors[idx,b];y=RULES[r[:,None,None],k];a,b=PAIRS[cg].T;kk=(4*neighbors[idx,a]+2*x+neighbors[idx,b]).reshape(n,-1);v=y.reshape(n,-1);presence=((2*kk+v)[...,None]==np.arange(16)).any(1).reshape(n,8,2);label=~presence.all(-1).any(-1);inp=np.concatenate([BITS[kk],v[...,None]],-1).astype(np.float32);return torch.from_numpy(inp),torch.from_numpy(label.astype(np.float32))
class Assoc(nn.Module):
 def __init__(self):
  super().__init__();self.enc=nn.Sequential(nn.Linear(4,64),nn.GELU(),nn.Linear(64,10));self.out=nn.Sequential(nn.Linear(16,64),nn.GELU(),nn.Linear(64,1))
 def forward(self,x):
  z=self.enc(x);a=z[...,:8].softmax(-1);v=z[...,8:].softmax(-1);mem=(a[...,None]*v[...,None,:]).amax(1);return self.out(mem.flatten(1)).squeeze(-1)
class GRU(nn.Module):
 def __init__(self):
  super().__init__();self.gru=nn.GRU(4,22,batch_first=True);self.out=nn.Linear(22,1)
 def forward(self,x):return self.out(self.gru(x)[1][-1]).squeeze(-1)
class Attn(nn.Module):
 def __init__(self):
  super().__init__();d=20;self.enc=nn.Sequential(nn.Linear(4,d),nn.GELU(),nn.Linear(d,d));self.q=nn.Parameter(torch.randn(4,d)*.1);self.attn=nn.MultiheadAttention(d,4,batch_first=True);self.out=nn.Sequential(nn.Linear(80,16),nn.GELU(),nn.Linear(16,1))
 def forward(self,x):
  h=self.enc(x);q=self.q[None].expand(len(x),-1,-1);o=self.attn(q,h,h,need_weights=False)[0];return self.out(o.flatten(1)).squeeze(-1)
class DeepSets(nn.Module):
 def __init__(self):
  super().__init__();self.enc=nn.Sequential(nn.Linear(4,32),nn.GELU(),nn.Linear(32,24));self.out=nn.Sequential(nn.Linear(48,24),nn.GELU(),nn.Linear(24,1))
 def forward(self,x):
  h=self.enc(x);return self.out(torch.cat([h.mean(1),h.amax(1)],-1)).squeeze(-1)
@torch.no_grad()
def predict(m,x):
 m.eval();return torch.cat([m(xx).sigmoid() for xx in x.split(256)]).numpy()
def run():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a=np.load(ROOT/'episodes.npz');test=torch.tensor(np.stack([raw(x,y) for x,y in zip(a['x'],a['y'])]).reshape(-1,32,4));labels=(a['table']!=3).all(-1);res=[];scores={};start=time.monotonic()
 for seed in SEEDS:
  for kind,cls in [('assoc',Assoc),('gru',GRU),('attention',Attn),('deepsets',DeepSets)]:
   torch.manual_seed(seed);rng=np.random.default_rng(seed);m=cls();o=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.0001);hist=[];t=time.monotonic()
   for i in range(STEPS):
    x,y=batch(rng,BATCH);o.zero_grad(set_to_none=True);z=m(x);loss=F.binary_cross_entropy_with_logits(z,y);loss.backward();o.step()
    if i%40==39:hist.append({'step':i+1,'loss':float(loss.detach()),'batch_accuracy':float(((z.detach()>0)==y.bool()).float().mean())})
   tag=f'{kind}_{seed}';p=predict(m,test).reshape(labels.shape);scores[tag]=p;torch.save(m.state_dict(),ROOT/f'{tag}.pt');record={'kind':kind,'seed':seed,'params':sum(q.numel() for q in m.parameters()),'train_episodes':STEPS*BATCH,'test_correct':int(((p>=.5)==labels).sum()),'test_n':labels.size,'test_true_positive':int(((p>=.5)&labels).sum()),'test_positive':int(labels.sum()),'training_log':hist,'seconds':time.monotonic()-t};res.append(record);print(tag,record['test_correct']/record['test_n'],record['seconds'],flush=True);np.savez_compressed(ROOT/'rank_scores.npz',**scores);(ROOT/'train_summary.json').write_text(json.dumps(res,indent=2))
 print('total',time.monotonic()-start,flush=True)
if __name__=='__main__':run()
