"""Native COG training-only evidence pairing. No new weights, reader or inference path."""
import hashlib,math,random
import torch
from torch.nn import functional as F
import grounded_train as base

MARGIN=0.20  # nats/answer byte
WEIGHT=1.0

def paired_batch(rows,contrast,indices,dev):
 pos=[];neg=[];targets=[];content=[]
 for i in indices:
  r,c=rows[i],contrast[i]
  assert r['id']==c['id'] and r['prompt']==c['prompt']['good']
  assert len(c['prompt']['good'])==len(c['prompt']['wrong'])
  x,t=base.item(r)
  y=base.padded(c['prompt']['wrong'],base.W)+x[base.W:]
  a=r['answers'][0].encode()
  mask=[False]*base.W+[True]*len(a)+[False]*(len(t)-base.W-len(a))
  assert len(x)==len(y)==len(t)==len(mask) and sum(mask)==len(a)>0
  pos.append(x);neg.append(y);targets.append(t);content.append(mask)
 x=base.enc(pos+neg,dev)
 return x,torch.tensor(targets,device=dev),torch.tensor(content,device=dev)

def loss(logits,targets,mask,arm):
 """Same concatenated positive/negative forward and loss tensors in both arms."""
 if arm not in ('matched_ce','evidence_margin'):raise ValueError(arm)
 b=targets.size(0)
 assert logits.size(0)==2*b and logits.shape[1]==targets.shape[1]
 nll=F.cross_entropy(logits.float().transpose(1,2),targets.repeat(2,1),reduction='none')
 good,bad=nll.chunk(2,dim=0)
 positive=good.sum()/(targets!=-100).sum()
 gp=(good*mask).sum(1)/mask.sum(1);bp=(bad*mask).sum(1)/mask.sum(1)
 separation=bp-gp
 gap=F.softplus(4*(MARGIN-separation)).mean()/4
 return positive+(WEIGHT if arm=='evidence_margin' else 0.)*gap,positive,separation.mean()

def fit(model,opt,rows,contrast,draw,device,arm,trace):
 """One arm. Shared draw/init/schedule/architecture are the caller's responsibility."""
 model.train()
 for i,indices in enumerate(draw,1):
  opt.param_groups[0]['lr']=2e-4*min(i/20,1)*(.2+.8*(1+math.cos(math.pi*max(0,i-20)/(len(draw)-20)))/2)
  x,t,m=paired_batch(rows,contrast,indices,device)
  opt.zero_grad(set_to_none=True)
  v,ce,sep=loss(model(x),t,m,arm)
  v.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
  opt.step()
  if i==1 or i%30==0 or i==len(draw):
   trace(i,float(v),float(ce),float(sep),float(grad))
 return model
