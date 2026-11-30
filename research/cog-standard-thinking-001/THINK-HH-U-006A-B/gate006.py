import json,time,itertools,sys
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
import bank006 as a
P=a.P;SHA=a.SHA;STEPS=200;B=16;ARMS=list(itertools.product((0,1),(0,1)))
def prep():
 t=P/'gate_tapes';t.mkdir();seen,_=a.prior()
 for f in (P/'tapes').glob('*.npz'):
  with np.load(f) as z:
   for key in ('x','cx','ax'):
    if key in z:seen.update(a.canonical(v) for v in z[key])
 prior=set(seen);rng=np.random.default_rng(662027);ne=0
 for dom in ('familiar','held'):
  for s in (0,1,2):
   for n in ((2,8,16,24) if dom=='familiar' else (4,8,16)) if s!=2 else (8,):
    d=a.b.gen(rng,n,128,held=dom=='held',syntax=s,seen=seen,add=True)
    for xx,yy in ((d['x'],d['y']),(d['cx'],d['cy'])):
     for x,q,y in zip(xx,d['q'],yy):
      assert np.array_equal(a.au.labels(a.au.parse(x),q)[0],y);k=a.canonical(x);assert k not in prior;prior.add(k);ne+=1
    np.savez_compressed(t/f'{dom}-s{s}-{n}.npz',**{k:v for k,v in d.items() if k!='worlds'})
 files=[P/'gate006.py',P/'GATE_PROTOCOL.md',P/'PREFIT.json',*sorted(t.glob('*')),*[P/'runs'/f'b4-{s}'/'weights.safetensors' for s in a.SEEDS],*sorted((P/'tapes').glob('train*.npz'))];(P/'GATE_PREFIT.json').write_text(json.dumps({str(f.relative_to(P)):SHA(f) for f in files},indent=2));(P/'GATE_SPLIT.json').write_text(json.dumps({'new_unique_eval_tables':ne,'prior_unique':len(prior)-ne,'overlap':0}));print('PREPARED GATE',ne,flush=True)
class Gate(a.Bank):
 def __init__(self,inv,gate):
  super().__init__('b4');self.inv=inv;self.gate=gate
  if gate:self.res_weight=nn.Parameter(torch.zeros(()));self.res_bias=nn.Parameter(torch.zeros(()))
 def acquire(self,x,aux=False):
  k,v,g,r=self.factors(x);M=x.new_zeros((len(x),self.nb*self.dim,16),dtype=v.dtype)
  for kk,vv,gg in zip(k.unbind(1),v.unbind(1),g.unbind(1)):
   err=vv-(kk[:,None,:]@M)[:,0]
   if self.gate:gg=(torch.logit(gg.clamp(1e-6,1-1e-6))+self.res_weight*err.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt().tanh()+self.res_bias).sigmoid()
   M=M+kk[:,:,None]*(err*gg)[:,None,:]
  if aux:return M,k,v,g,r
  return M
 def probs(self,x):
  k=self.write(self.local(x))[...,:64];return (self.router(F.normalize(k,dim=-1))*8).softmax(-1)
def make(inv,gate,seed):
 torch.manual_seed(seed);m=Gate(inv,gate);p=P/'runs'/f'b4-{seed}';r=json.loads((p/'result.json').read_text());assert SHA(p/'weights.safetensors')==r['sha'];s=load_file(str(p/'weights.safetensors'));res=m.load_state_dict(s,strict=False);assert not res.unexpected_keys and set(res.missing_keys)==({'res_weight','res_bias'} if gate else set());return m,r['sha']
def fit(job):
 inv,gate,seed=job;torch.set_num_threads(1);m,parent=make(inv,gate,seed);out=P/'gate_runs'/f'i{inv}-g{gate}-{seed}';out.mkdir(parents=True,exist_ok=False);ps=[p for n,p in m.named_parameters() if not n.startswith('res_')];groups=[{'params':ps,'lr':.001}];
 if gate:groups.append({'params':[m.res_weight,m.res_bias],'lr':.01})
 opt=torch.optim.AdamW(groups,weight_decay=.01);tapes={k:a.a.load(P/'tapes'/f'train-{seed}-{k[0]}-{k[1]}.npz') for k in a.SCHEDULE};log=[];st=time.perf_counter()
 for step in range(STEPS):
  d=tapes[a.SCHEDULE[step%10]];i=step//10*a.B;sl=slice(i,i+B);x=torch.cat([d['x'][sl],d['ax'][sl]]);q=torch.cat([d['q'][sl],d['q'][sl]]);y=torch.cat([d['y'][sl],d['ay'][sl]]);opt.zero_grad(set_to_none=True);M,k,v,g,r=m.acquire(x,True);z=m.answer(M,q);ce=F.cross_entropy(z.flatten(0,1),y.flatten());loss=ce;pl=ce.new_zeros(())
  if inv:
   p=m.probs(x);w=(g[:B]+g[B:]).detach()/2;pl=((p[:B]-p[B:]).square().sum(-1,keepdim=True)*w).sum()/w.sum().clamp_min(1e-6);loss=ce+.5*pl
  loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1);assert torch.isfinite(gn);opt.step()
  if (step+1)%50==0:log.append([step+1,float(ce.detach()),float(pl.detach()),float(gn)]);print(job,log[-1],flush=True)
 sec=time.perf_counter()-st;save_file({k:v.detach().contiguous() for k,v in m.state_dict().items()},str(out/'weights.safetensors'));torch.save({'opt':opt.state_dict(),'rng':torch.get_rng_state(),'step':STEPS},out/'resume.pt');m.load_state_dict(load_file(str(out/'weights.safetensors')),strict=True);m.eval();r={};p={};di={}
 for f in sorted((P/'gate_tapes').glob('*.npz')):r[f.stem],p[f.stem],di[f.stem]=a.evalpanel(m,f,'b4')
 np.savez_compressed(out/'predictions.npz',**p);np.savez_compressed(out/'routing.npz',**di);(out/'result.json').write_text(json.dumps(dict(inv=inv,gate=gate,seed=seed,steps=STEPS,targets=STEPS*B*4,parent_sha=parent,params=sum(p.numel() for p in m.parameters()),sha=SHA(out/'weights.safetensors'),resume_sha=SHA(out/'resume.pt'),prefit_sha=SHA(P/'GATE_PREFIT.json'),sec=sec,log=log,scalars={n:float(p.detach()) for n,p in m.named_parameters() if n.startswith('res_')},metrics=r),indent=2));print('DONE',job,{k:v['pairs'] for k,v in r.items() if k in ['held-s0-2','held-s0-8','held-s1-8','held-s0-16','familiar-s0-24','familiar-s1-24']},flush=True)
if __name__=='__main__':
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 if sys.argv[1]=='prep':prep()
 else:
  from concurrent.futures import ProcessPoolExecutor
  assert all(SHA(P/k)==v for k,v in json.loads((P/'GATE_PREFIT.json').read_text()).items());jobs=[(i,g,s) for i,g in ARMS for s in a.SEEDS]
  with ProcessPoolExecutor(4) as ex:list(ex.map(fit,jobs))
