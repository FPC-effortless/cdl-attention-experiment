import sys,json,time,hashlib,os
from pathlib import Path
import torch, numpy as np
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).parent;torch.set_num_threads(1);torch.set_num_interop_threads(1)
cache=torch.load(ROOT/'bank_cache.pt',weights_only=True);maps=cache['maps'];N=6144;MAX=8
assert len(set(map(tuple,maps.tolist())))==len(maps)
# Training programs length 1-3; test lengths 1-8. Two independent function banks.
def batch(g,n,kind,train=True,depth=None):
 a,b=torch.randint(0 if train else N,N if train else len(maps),(2,n),generator=g);b=torch.where(a==b, (b+1-(0 if train else N))%(N if train else len(maps)-N)+(0 if train else N),b)
 q=torch.randint(8,(n,),generator=g);d=torch.randint(1,4,(n,),generator=g) if depth is None else torch.full((n,),depth);p=torch.randint(2,(n,MAX+1),generator=g);p=torch.where(torch.arange(MAX+1)[None,:]<d[:,None],p,2);ids=torch.stack([a,b],1);mp=maps[ids];bank=cache[kind]['slots'][ids];z=q;targets=[q];ix=torch.arange(n)
 for i in range(MAX):z=torch.where(p[:,i]<2,mp[ix,p[:,i].clamp(max=1),z],z);targets.append(z)
 return bank,mp,q,p,d,torch.stack(targets,1),ids
class Reasoner(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind
  if kind=='structured':
   self.selector=nn.Linear(3,2);self.decoder=nn.Sequential(nn.Linear(8,192),nn.GELU(),nn.Linear(192,8));self.halt=nn.Linear(11,1)
  elif kind=='gru':
   self.cell=nn.GRUCell(131,8);self.out=nn.Linear(8,8);self.halt=nn.Linear(11,1)
  else:
   self.flat=nn.Sequential(nn.Linear(128+8+3*(MAX+1),20),nn.GELU(),nn.Linear(20,8))
 def forward(self,bank,q,program,steps):
  h=F.one_hot(q,8).float();pred=[];halts=[];ix=torch.arange(len(q));one=F.one_hot(program,3).float()
  if self.kind=='flat':
   # Direct, non-recurrent control receives all explicit program tokens including EOS.
   logits=self.flat(torch.cat([bank.flatten(1),h,one.flatten(1)],1));return logits,None
  pred.append(h*20.)
  for r in range(steps+1):
   op=one[:,r];halts.append(self.halt(torch.cat([h,op],-1)).squeeze(-1))
   if r==steps:break
   if self.kind=='structured':
    # Learned instruction routing, soft address distribution, learned slot-to-state decoder.
    s=self.selector(op).softmax(-1);v=torch.einsum('bo,bonv,bn->bv',s,bank,h);z=self.decoder(v);h=z.softmax(-1)
   else:
    h=self.cell(torch.cat([bank.flatten(1),op],-1),h);z=self.out(h)
   pred.append(z)
  return torch.stack(pred,1),torch.stack(halts,1)
def loss_fn(m,data,aux,steps):
 bank,mp,q,p,d,y,_=data;pred,halt=m(bank,q,p,steps);i=torch.arange(len(q));target=y[i,d]
 if halt is None:return F.cross_entropy(pred,target)
 ans=F.cross_entropy(pred[i,d],target);r=torch.arange(steps+1)[None,:];valid=r<=d[:,None];st=F.binary_cross_entropy_with_logits(halt[valid],(r==d[:,None])[valid].float());valid=(r>0)&valid
 mid=F.cross_entropy(pred[valid],y[:,:steps+1][valid]);return ans+st+(mid if aux else 0.)
@torch.no_grad()
def predict(m,bank,q,p,d):
 z,h=m(bank,q,p,MAX);i=torch.arange(len(q))
 if h is None:return z.argmax(-1),torch.full_like(d,-1),z.argmax(-1)
 stop=h>0;r=torch.arange(MAX+1)[None,:].expand_as(h);s=torch.where(stop,r,MAX+1).min(-1).values;pred=z[i,s.clamp(max=MAX)].argmax(-1);return pred,s,z[i,d].argmax(-1)
@torch.no_grad()
def evaluate(m,kind,seed,tag):
 rows=[];g=torch.Generator().manual_seed(739291);m.eval();t=time.monotonic()
 for d in range(1,MAX+1):
  for b in range(4):
   bank,mp,q,p,dep,y,ids=batch(g,128,kind,False,d);original=bank.clone();target=y[:,-1];pr,s,oracle=predict(m,bank,q,p,dep);zero,_,_=predict(m,torch.zeros_like(bank),q,p,dep);cf,_,_=predict(m,bank.flip(1),q,p,dep);ct=q.clone();ix=torch.arange(len(q));
   for r in range(d):ct=mp[ix,1-p[:,r],ct]
   assert torch.equal(original,bank)
   for j in range(len(q)):
    rows.append([d,int(ids[j,0]),int(ids[j,1]),int(q[j]),''.join('FG'[i] for i in p[j,:d]),int(target[j]),int(pr[j]),int(s[j]),int(oracle[j]),int(zero[j]),int(ct[j]),int(cf[j])])
 ar=np.asarray([r[:4]+r[5:] for r in rows]);summary=[]
 for d in range(1,MAX+1):
  a=ar[ar[:,0]==d];change=a[:,4]!=a[:,9];summary.append(dict(depth=d,n=len(a),correct=int((a[:,4]==a[:,5]).sum()),stop_exact=int((a[:,6]==d).sum()),joint=int(((a[:,4]==a[:,5])&(a[:,6]==d)).sum()),oracle_depth=int((a[:,4]==a[:,7]).sum()),erased=int((a[:,4]==a[:,8]).sum()),cf_n=int(change.sum()),cf_pair=int(((a[:,4]==a[:,5])&(a[:,9]==a[:,10])&change).sum())))
 (ROOT/f'{tag}_predictions.json').write_text(json.dumps({'columns':['depth','mapF','mapG','query','program','target','answer','stop','oracle_stop_answer','erased_answer','counterfactual_target','counterfactual_answer'],'rows':rows}));return summary,time.monotonic()-t

def train(kind,arch,aux,seed,steps=450):
 torch.manual_seed(seed);g=torch.Generator().manual_seed(seed);m=Reasoner(arch);o=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.001);t=time.monotonic();log=[];tag=f'{kind}_{arch}_{"aux" if aux else "end"}_{seed}';m.train()
 for step in range(steps):
  data=batch(g,128,kind);o.zero_grad(set_to_none=True);loss=loss_fn(m,data,aux,3);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);o.step()
  if (step+1)%150==0:log.append({'step':step+1,'loss':float(loss.detach())});print(tag,log[-1],flush=True)
 duration=time.monotonic()-t;torch.save(m.state_dict(),ROOT/f'{tag}.pt');s,ev=evaluate(m,kind,seed,tag);record=dict(kind=kind,arch=arch,aux=aux,seed=seed,steps=steps,train_episodes=steps*128,parameters=sum(p.numel() for p in m.parameters()),training_seconds=duration,evaluation_seconds=ev,log=log,summary=s);(ROOT/f'{tag}.json').write_text(json.dumps(record,indent=2));print(tag,'complete',[(x['depth'],x['correct'],x['joint']) for x in s],flush=True)
if __name__=='__main__':
 kind=sys.argv[1];seed=int(sys.argv[2]);
 for a,aux in [('structured',True),('structured',False),('gru',True),('flat',False)]:train(kind,a,aux,seed)
