"""Continue exact native COG checkpoint with matched ordinary byte prediction."""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from slot_read import add_slot_reader

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('previous',type=Path);ap.add_argument('prefix_run',type=Path)
 ap.add_argument('out',type=Path);ap.add_argument('sources',type=Path)
 a=ap.parse_args()
 sys.path.insert(0,str(a.sources.resolve()))
 import train as paired
 import tri_parent as parent
 import prefix
 assert torch.cuda.is_available() and 'RTX PRO 6000' in torch.cuda.get_device_name()
 torch.set_float32_matmul_precision('high')
 device='cuda';seed=9481;steps=320;batch=4;length=1024
 tr=a.previous/'packed/train.jsonl';dv=a.previous/'packed/dev.jsonl'
 manifest=json.loads((a.sources/'WIKITEXT_MANIFEST.json').read_text())
 assert paired.digest(tr)==manifest['train']['sha256'] and paired.digest(dv)==manifest['dev']['sha256']
 ck=a.previous/'native/weights.pt'
 assert paired.digest(ck)=='fe1b3995d2a064f3c4076bc989049ae05718abeaf80b515e7d6a0254bdc9e8b2'
 original=torch.load(ck,map_location='cpu',weights_only=True)['model']
 train=paired.read_docs(tr);dev=paired.read_docs(dv)
 pool=[v for v in train.values() if len(v)>length]
 rng=np.random.default_rng(seed);w=np.asarray([len(v)-length for v in pool],dtype=np.float64);w/=w.sum()
 idx=rng.choice(len(pool),size=(steps,batch),p=w)
 starts=np.asarray([[rng.integers(len(pool[j])-length) for j in rr] for rr in idx])
 draw=hashlib.sha256(np.stack([idx,starts]).astype('<i8').tobytes()).hexdigest()
 path=a.prefix_run/'lambada_dev.txt'
 assert paired.digest(path)=='f5b0f1e38fcdad6a1cd3a17bee4b6932a28cd9c5f463ada970c61de0f8679f2f'
 # Use exactly the prior frozen panel order, never the official test.
 old=json.loads((a.prefix_run/'RESULTS.json').read_text())
 wanted=[v['id'] for v in old['rows']['native']]
 assert len(wanted)==len(set(wanted))==256
 chosen,panel=prefix.panel(path,tr)
 assert [x[0] for x in chosen]==wanted
 a.out.mkdir(exist_ok=True)
 for arm in ('native','local','history'):
  base=a.out/arm;base.mkdir(exist_ok=True)
  if (base/'COMPLETE.json').exists():
   raise FileExistsError('This guarded run does not overwrite a fit')
  torch.manual_seed(seed)
  m=parent.build('17m','H'*12,9301)
  m.load_state_dict(original)
  if arm!='native':add_slot_reader(parent,m,source=arm)
  m=m.to(device).train()
  opt=torch.optim.AdamW(m.parameters(),lr=2e-4,betas=(.9,.95),weight_decay=.01,fused=True)
  print('SLOT_READ_START',arm,parent.count(m),draw,flush=True)
  with (base/'TRACE.jsonl').open('x') as trace:
   start=time.monotonic()
   for i in range(steps):
    x=paired.byte_batch(pool,idx[i],starts[i],length,device)
    lr=2e-4*min(1,(i+1)/30)*(.1+.9*(1+math.cos(math.pi*max(0,i-29)/(steps-30)))/2)
    opt.param_groups[0]['lr']=lr
    opt.zero_grad(set_to_none=True)
    loss=F.cross_entropy(m(x[:,:-1]).flatten(0,1),x[:,1:].reshape(-1))
    loss.backward()
    g=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    if i==0 or (i+1)%40==0:
      data=dict(arm=arm,step=i+1,loss=loss.item(),gradient=g.item(),seconds=time.monotonic()-start)
      trace.write(json.dumps(data)+'\n');trace.flush();print('SLOT_READ_STEP',json.dumps(data),flush=True)
  model_file=base/'weights.pt'
  torch.save(dict(model=m.state_dict(),arm=arm,steps=steps,seed=seed),model_file)
  m.eval()
  prefix_scores=[dict(id=h,target_bytes=len(y),**prefix.score(m,p,y,device)) for h,p,y,_ in chosen]
  dev_rows=paired.evaluate(m,dev,device)
  def bpb(k):return sum(x[k] for x in prefix_scores)/sum(x['target_bytes'] for x in prefix_scores)/math.log(2)
  metric=dict(full=bpb('full'),reset=bpb('reset'),carry=bpb('carry'),wiki=sum(x['nll'] for x in dev_rows)/len(dev_rows)/math.log(2))
  result=dict(arm=arm,seed=seed,steps=steps,targets=steps*batch*length,draw_sha256=draw,params=parent.count(m),checkpoint_sha256=paired.digest(model_file),
       initial_checkpoint_sha256=paired.digest(ck),panel_sha256=panel['indices_sha256'],metric=metric,prefix=prefix_scores,wiki=dev_rows)
  paired.dump(base/'COMPLETE.json',result)
  print('SLOT_READ_COMPLETE',arm,json.dumps(metric),flush=True)
 print('SLOT_READ_PAIRED_COMPLETE',flush=True)
if __name__=='__main__':main()
