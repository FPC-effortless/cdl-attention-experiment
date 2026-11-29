import argparse,json,time
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
import run as a
import extend as b
P=a.P;SHA=a.SHA;SEEDS=a.SEEDS;ARMS=['delta','factor_delta','ridge','factor_ridge'];STEPS=800;B=32;loads=(2,4,6,8,12)

def prepare():
 t=P/'refine_tapes';t.mkdir(exist_ok=False);seen=set()
 for folder in ('tapes','extend_tapes'):
  for f in (P/folder).glob('*.npz'):
   z=np.load(f)
   for k in ['x','cx']:
    if k in z:seen.update(b.parse(x) for x in z[k])
 for seed in SEEDS:
  r=np.random.default_rng(seed+25000)
  for syntax in (0,1):
   for n in loads:
    d=b.gen(r,n,STEPS//10*B,syntax=syntax)
    for w in d['worlds']:
     seen.add(tuple(sorted(dict(w['records']).items())));seen.add(tuple(sorted(dict(w['cf']).items())))
    np.savez_compressed(t/f'train-{seed}-{syntax}-{n}.npz',x=d['x'],q=d['q'],y=d['y'],rev=d['rev'])
 r=np.random.default_rng(532026)
 for domain in ('familiar','held'):
  for syntax in (0,1,2):
   for n in (2,4,6,8,12,16) if syntax!=2 else (2,8):
    d=b.gen(r,n,256,held=domain=='held',syntax=syntax,seen=seen,add=True);name=f'{domain}-s{syntax}-{n}';np.savez_compressed(t/f'{name}.npz',**{k:v for k,v in d.items() if k!='worlds'})
 d=b.gen(r,24,256,syntax=0,seen=seen,add=True);np.savez_compressed(t/'familiar-s0-24.npz',**{k:v for k,v in d.items() if k!='worlds'})
 files=[P/'run.py',P/'extend.py',P/'refine.py',P/'C_PROTOCOL.md',*sorted(t.glob('*'))]
 for seed in SEEDS:
  files.append(P/'ext_runs'/f'delta64-{seed}'/'weights.safetensors')
 (P/'C_PREFIT.json').write_text(json.dumps({str(p.relative_to(P)):SHA(p) for p in files},indent=2));print('prepared',len(files),flush=True)

class Refine(a.Mem):
 def __init__(self,arm):
  super().__init__('delta64');self.arm=arm;self.fact='factor' in arm;self.ridge='ridge' in arm
  if self.fact:self.wmix=nn.Parameter(torch.zeros(()));self.rmix=nn.Parameter(torch.zeros(()))
  if self.ridge:self.age_logit=nn.Parameter(torch.tensor(np.log(np.expm1(.01)),dtype=torch.float32))
 def key(self,k,write):
  base=F.normalize(k,dim=-1)
  if not self.fact:return base
  z=F.normalize(k[...,:8],dim=-1);v=F.normalize(k[...,8:16],dim=-1);prod=(z.unsqueeze(-1)*v.unsqueeze(-2)).flatten(-2);mix=(self.wmix if write else self.rmix).tanh();return F.normalize(base+mix*prod,dim=-1)
 def acquire(self,x):
  k,v,g=self.write(self.local(x)).split([64,16,1],-1);k=self.key(k,True);v=v.tanh();g=g.sigmoid()
  if self.ridge:
   age=torch.arange(k.size(1),device=k.device,dtype=k.dtype)-(k.size(1)-1);w=g*torch.exp(F.softplus(self.age_logit)*age)[None,:,None];return (k.transpose(-1,-2)@(k*w),k.transpose(-1,-2)@(v*w))
  M=x.new_zeros((len(x),64,16),dtype=v.dtype)
  for kk,vv,gg in zip(k.split(32,1),v.split(32,1),g.split(32,1)):
   system=(gg*(kk@kk.transpose(-1,-2))).tril(-1);rhs=gg*(vv-kk@M);u=torch.linalg.solve_triangular(system,rhs,upper=False,unitriangular=True);M=M+kk.transpose(-1,-2)@u
  return M
 def answer(self,M,q):
  z=self.key(self.read(self.local(q.flatten(0,1))[:,-1]).reshape(len(q),q.shape[1],64),False)
  if self.ridge:
   G,C=M;M=torch.linalg.solve(G+.05*torch.eye(64,dtype=G.dtype,device=G.device),C)
  return self.dec(z@M)

def make(arm,seed):
 path=P/'ext_runs'/f'delta64-{seed}'/'weights.safetensors';r=json.loads((path.parent/'result.json').read_text());assert SHA(path)==r['sha'];m=Refine(arm);w=load_file(str(path));m.load_state_dict(w,strict=False);missing=set(m.state_dict())-set(w);assert missing==({'wmix','rmix'} if m.fact else set())|({'age_logit'} if m.ridge else set());return m,SHA(path)

def evaluate(m):
 r={};p={}
 for f in sorted((P/'refine_tapes').glob('*.npz')):
  if f.name.startswith('train'):continue
  r[f.stem],p[f.stem]=a.evalset(m,a.load(f),'delta64')
 return r,p

def train(arm,seed):
 torch.manual_seed(seed);m,parent=make(arm,seed);out=P/'c_runs'/f'{arm}-{seed}';out.mkdir(parents=True,exist_ok=False);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);tapes={(s,n):a.load(P/'refine_tapes'/f'train-{seed}-{s}-{n}.npz') for s in (0,1) for n in loads};schedule=[(s,n) for n in loads for s in (0,1)];log=[];start=time.perf_counter();m.train()
 for step in range(STEPS):
  s,n=schedule[step%10];d=tapes[s,n];i=(step//10)*B;sl=slice(i,i+B);z=m(d['x'][sl],d['q'][sl]);loss=F.cross_entropy(z.flatten(0,1),d['y'][sl].flatten());opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1);assert torch.isfinite(gn);opt.step()
  if (step+1)%200==0:log.append([step+1,float(loss.detach()),float(gn)]);print(arm,seed,log[-1],flush=True)
 trainsec=time.perf_counter()-start;save_file({k:v.detach().contiguous() for k,v in m.state_dict().items()},str(out/'weights.safetensors'));torch.save({'optimizer':opt.state_dict(),'rng':torch.get_rng_state(),'step':STEPS},out/'resume.pt');m2,_=make(arm,seed);m2.load_state_dict(load_file(str(out/'weights.safetensors')),strict=True);r,p=evaluate(m2);np.savez_compressed(out/'predictions.npz',**p);res={'arm':arm,'seed':seed,'params':sum(p.numel() for p in m.parameters()),'steps':STEPS,'answer_targets':STEPS*B*2,'train_seconds':trainsec,'log':log,'sha':SHA(out/'weights.safetensors'),'resume_sha':SHA(out/'resume.pt'),'parent_sha':parent,'prefit_sha':SHA(P/'C_PREFIT.json'),'metrics':r,'scalars':{n:float(v.detach()) for n,v in m.named_parameters() if v.ndim==0}};(out/'result.json').write_text(json.dumps(res,indent=2));print('DONE',arm,seed,{k:v['pairs'] for k,v in r.items()},flush=True)

if __name__=='__main__':
 torch.set_num_threads(1);torch.set_num_interop_threads(1);p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--arm',choices=ARMS);p.add_argument('--seed',type=int);x=p.parse_args();prepare() if x.prepare else train(x.arm,x.seed)
