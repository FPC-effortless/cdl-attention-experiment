import json,sys,collections
import numpy as np,torch
from torch.nn import functional as F
import run as a,confirm005 as co,audit005 as au,invariance as inv
P=a.P
PANELS=['held-s0-2','held-s0-8','held-s0-16','held-s1-8','held-s2-8','familiar-s0-24']
MODES=['all','own','last','drop_stale','non_target']
ARMS=[('d_runs','ce'),('c_runs','ridge'),('d_control_runs','attn_recency')]

def masks(x,q):
 result=[]
 for raw,queries in zip(x,q):
  s=bytes(raw).decode();rs=list(au.record.finditer(s));ids=[m.group(1) or m.group(3) or m.group(5) for m in rs];r=[]
  for query in queries:
   owner=au.query.fullmatch(bytes(query).decode()).group(1);own=[i for i,k in enumerate(ids) if k==owner];assert own;ms=np.zeros((len(MODES),len(raw)),dtype=np.uint8);ms[0]=1;ms[3]=1;ms[4]=1
   for j in own:
    lo,hi=rs[j].span();ms[1,lo:hi]=1;ms[4,lo:hi]=0
    if j!=own[-1]:ms[3,lo:hi]=0
   lo,hi=rs[own[-1]].span();ms[2,lo:hi]=1;r.append(ms)
  result.append(r)
 return np.array(result)

@torch.inference_mode()
def score(model,x,q,gmask,arm):
 k,v,g=model.write(model.local(x)).split([64,16,1],-1);k=F.normalize(k,dim=-1);v=v.tanh();g=g.sigmoid()*gmask[...,None]
 if arm=='ridge':
  age=torch.arange(k.size(1),device=k.device,dtype=k.dtype)-(k.size(1)-1);w=g*torch.exp(F.softplus(model.age_logit)*age)[None,:,None];M=(k.transpose(-1,-2)@(k*w),k.transpose(-1,-2)@(v*w))
 elif arm=='attn_recency':M=(k,v,g)
 else:M=inv.mem(k,v,g)
 return model.answer(M,q).argmax(-1).flatten()

@torch.inference_mode()
def task(job):
 folder,arm,seed=job;torch.set_num_threads(1);m,r,evalarm=co.load_endpoint(folder,arm,seed);dest=P/'isolate_runs'/f'{folder}-{arm}-{seed}';dest.mkdir(parents=True,exist_ok=False);rows={};preds={};saved=np.load(P/'confirm_runs'/f'{folder}-{arm}-{seed}'/'predictions.npz')
 for k in PANELS:
  z=np.load(P/'confirm_tapes'/f'{k}.npz');x,q,y,rev=[z[n] for n in ['x','q','y','rev']];ms=masks(x,q);n=len(x);xs=torch.tensor(x,dtype=torch.long).repeat_interleave(2,0);qs=torch.tensor(q,dtype=torch.long).reshape(n*2,1,-1);mask=torch.tensor(ms.reshape(n*2,len(MODES),-1),dtype=torch.float32);p=[]
  for i in range(len(MODES)):
   vals=[]
   for start in range(0,len(xs),64):
    sl=slice(start,start+64);vals.append(score(m,xs[sl],qs[sl],mask[sl,i],arm))
   p.append(torch.cat(vals).numpy().reshape(n,2))
  p=np.stack(p,1);assert np.array_equal(p[:,0],saved[k][:,0]),(folder,arm,seed,k);preds[k]=p;orig=p[:,0]==y;data={}
  for i,mode in enumerate(MODES):
   g=p[:,i]==y;pair=g.all(-1);data[mode]={'answers':int(g.sum()),'pairs':int(pair.sum()),'rescue_answers':int((~orig&g).sum()),'orig_wrong_answers':int((~orig).sum()),'break_answers':int((orig&~g).sum()),'revision_pairs':int((pair&rev).sum()),'revision_n':int(rev.sum())}
  rows[k]=data
 np.savez_compressed(dest/'predictions.npz',**preds);(dest/'result.json').write_text(json.dumps({'folder':folder,'arm':arm,'seed':seed,'source_checkpoint':r['sha'],'metrics':rows},indent=2));print('ISOLATE',arm,seed,flush=True)
if __name__=='__main__':
 torch.set_num_threads(1)
 from concurrent.futures import ProcessPoolExecutor
 out=P/'isolate_runs';out.mkdir(exist_ok=False)
 maskdir=P/'isolate_masks';maskdir.mkdir(exist_ok=False)
 for k in PANELS:
  z=np.load(P/'confirm_tapes'/f'{k}.npz');np.savez_compressed(maskdir/f'{k}.npz',mask=masks(z['x'],z['q']))
 files=[P/'isolate005.py',P/'WRITE_ISOLATION_PROTOCOL.md',P/'CONFIRM_PREFIT.json',*sorted(maskdir.glob('*'))];(P/'ISOLATE_PREFIT.json').write_text(json.dumps({str(p.relative_to(P)):a.SHA(p) for p in files},indent=2))
 with ProcessPoolExecutor(4) as e:list(e.map(task,[(f,arm,s) for f,arm in ARMS for s in a.SEEDS]))
