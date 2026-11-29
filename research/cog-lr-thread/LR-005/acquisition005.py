import numpy as np, torch,json,time
from torch import nn
from torch.nn import functional as F
from pathlib import Path
from grid005 import RULES,AXES,candidates,patches
ROOT=Path(__file__).parent
SPLIT=np.random.default_rng(50530).permutation(256);TRAIN=SPLIT[:192];TEST=SPLIT[192:];SEEDS=[5101,5102,5103]
# Each episode has a true and candidate axis. Produce raw patch/output observations and exact per-key evidence labels.
def data(rng,n,size,rulepool,all_axes=False):
 true=rng.integers(4,size=n);rid=rng.choice(rulepool,size=n);p=rng.choice([.1,.25,.5],size=n);x=(rng.random((n,size,size))<p[:,None,None]).astype(np.uint8);k=np.stack([patches(x,a) for a in range(4)],1);y=RULES[rid[:,None,None],k[np.arange(n),true]];axes=np.tile(np.arange(4),n) if all_axes else rng.integers(4,size=n);ix=np.repeat(np.arange(n),4) if all_axes else np.arange(n);k=k[ix,axes].reshape(len(ix),-1);y=y[ix].reshape(len(ix),-1);bits=((k[...,None]>>np.array([2,1,0]))&1);inp=np.concatenate([bits,y[...,None]],-1).astype('float32');labels=np.full((len(ix),8),2,np.int64)
 for j in range(8):
  zero=((k==j)&(y==0)).any(-1);one=((k==j)&(y==1)).any(-1);labels[:,j]=np.where(zero&one,3,np.where(zero,0,np.where(one,1,2)))
 return tuple(map(torch.from_numpy,(inp,labels,k.astype('int64'),y.astype('int64')))),(true,rid,x)
class Assoc(nn.Module):
 def __init__(self):
  super().__init__();self.enc=nn.Sequential(nn.Linear(4,128),nn.GELU(),nn.Linear(128,10));self.dec=nn.Sequential(nn.Linear(2,64),nn.GELU(),nn.Linear(64,4))
 def forward(self,x,hard=False,extra=False):
  z=self.enc(x);a=z[...,:8];v=z[...,8:];A=a.softmax(-1);V=v.softmax(-1)
  if hard:A=F.one_hot(A.argmax(-1),8).float();V=F.one_hot(V.argmax(-1),2).float()
  evidence=(A[...,None]*V[...,None,:]).amax(1);logits=self.dec(evidence);return (logits,a,v) if extra else logits
class GRU(nn.Module):
 def __init__(self):
  super().__init__();self.cell=nn.GRU(4,22,batch_first=True);self.out=nn.Linear(22,32)
 def forward(self,x):return self.out(self.cell(x)[1][-1]).reshape(-1,8,4)
class Attn(nn.Module):
 def __init__(self):
  super().__init__();d=20;self.emb=nn.Sequential(nn.Linear(4,d),nn.GELU(),nn.Linear(d,d));self.query=nn.Parameter(torch.randn(8,d)*.1);self.attn=nn.MultiheadAttention(d,4,batch_first=True);self.out=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,24),nn.GELU(),nn.Linear(24,4))
 def forward(self,x):
  h=self.emb(x);q=self.query[None].expand(len(x),-1,-1);o=self.attn(q,h,h,need_weights=False)[0];return self.out(q+o)
@torch.no_grad()
def evalmodel(m,kind,sets):
 m.eval();result={};preds={}
 for size,(data,meta) in sets.items():
  x,y,k,v=data;truth,rid,_=meta
  for mode in (['soft','hard'] if isinstance(m,Assoc) else ['default']):
   pr=[];t=time.monotonic()
   for xx in x.split(128):pr.append((m(xx,hard=mode=='hard') if isinstance(m,Assoc) else m(xx)).argmax(-1))
   pr=torch.cat(pr).numpy();exact=(pr==y.numpy()).all(1);setsame=0;retained=0;empty=0
   for i,(a,r) in enumerate(zip(truth,rid)):
    h=candidates(pr[i*4:i*4+4]);ref=candidates(y.numpy()[i*4:i*4+4]);setsame+=int(np.array_equal(h,ref));retained+=int(a*256+r in h);empty+=int(len(h)==0)
   result[f'{size}_{mode}']={'table_correct':int(exact.sum()),'table_n':len(pr),'cell_correct':int((pr==y.numpy()).sum()),'cell_n':pr.size,'candidate_sets_exact':setsame,'truth_retained':retained,'empty_sets':empty,'episode_n':len(truth),'inference_seconds':time.monotonic()-t};preds[f'{size}_{mode}']=pr
 return result,preds

def run():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);sets={s:data(np.random.default_rng(65001+s),1024,s,TEST,True) for s in [4,8,12]};np.savez_compressed(ROOT/'acq_test.npz',train_rules=TRAIN,test_rules=TEST,**{f'{s}_{k}':v for s,(d,meta) in sets.items() for k,v in zip(['observations','labels','keys','outputs','axis','rules','grids'],[*(x.numpy() for x in d),*meta])});allres=[]
 for seed in SEEDS:
  for kind in ['assoc','gru','attention','assoc_aux']:
   torch.manual_seed(seed);rng=np.random.default_rng(seed);m=Assoc() if 'assoc' in kind else GRU() if kind=='gru' else Attn();opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.0001);logs=[];t=time.monotonic();tag=f'{kind}_{seed}'
   for i in range(400):
    (x,y,k,v),_=data(rng,128,4,TRAIN);m.train();opt.zero_grad(set_to_none=True)
    if kind=='assoc_aux':
     z,a,b=m(x,extra=True);loss=F.cross_entropy(z.flatten(0,1),y.flatten())+F.cross_entropy(a.flatten(0,1),k.flatten())+F.cross_entropy(b.flatten(0,1),v.flatten())
    else:z=m(x);loss=F.cross_entropy(z.flatten(0,1),y.flatten())
    loss.backward();opt.step()
    if (i+1)%100==0:logs.append({'step':i+1,'loss':float(loss.detach()),'train_table_exact':float((z.argmax(-1)==y).all(1).float().mean())});print(tag,logs[-1],flush=True)
   train_seconds=time.monotonic()-t;torch.save(m.state_dict(),ROOT/f'acq_{tag}.pt');res,preds=evalmodel(m,kind,sets);np.savez_compressed(ROOT/f'acq_{tag}_pred.npz',**preds);entry=dict(arch=kind,seed=seed,parameters=sum(p.numel() for p in m.parameters()),updates=400,episodes=51200,training_seconds=train_seconds,train=logs,test=res);allres.append(entry);(ROOT/'acq_summary.json').write_text(json.dumps(allres,indent=2));print(tag,'done',res,flush=True)
if __name__=='__main__':run()
