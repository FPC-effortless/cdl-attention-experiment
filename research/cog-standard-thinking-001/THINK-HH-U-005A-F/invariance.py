import argparse,json,time
import numpy as np,torch
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import run as a
import extend as b
import refine as c
P=a.P;SHA=a.SHA;SEEDS=a.SEEDS;ARMS=['ce','key','key_gate','key_gate_orth'];STEPS=600;B=32;loads=(2,4,6,8,12)
def prepare():
 t=P/'invariance_tapes';t.mkdir(exist_ok=False);seen=set()
 for folder in ('tapes','extend_tapes','refine_tapes'):
  for f in (P/folder).glob('*.npz'):
   with np.load(f) as z:
    for k in ('x','cx'):
     if k in z:seen.update(b.parse(x) for x in z[k])
 for seed in SEEDS:
  r=np.random.default_rng(seed+35000)
  for syntax in (0,1):
   for n in loads:
    d=b.gen(r,n,STEPS//10*B,syntax=syntax);perms=np.stack([r.permutation(8)+65 for _ in range(len(d['x']))]);x=d['x'];y=d['y'];mask=(x>=65)&(x<=72);ax=x.copy();ii,jj=np.where(mask);ax[ii,jj]=perms[ii,x[ii,jj]-65];ay=perms[np.arange(len(x))[:,None],y-65].astype(np.uint8)
    for row in (x,ax,d['cx']):seen.update(b.parse(q) for q in row)
    np.savez_compressed(t/f'train-{seed}-{syntax}-{n}.npz',x=x,q=d['q'],y=y,rev=d['rev'],ax=ax,ay=ay)
 r=np.random.default_rng(542026)
 for domain in ('familiar','held'):
  for syntax in (0,1,2):
   for n in (2,4,6,8,12,16) if syntax!=2 else (2,8):
    d=b.gen(r,n,256,held=domain=='held',syntax=syntax,seen=seen,add=True);np.savez_compressed(t/f'{domain}-s{syntax}-{n}.npz',**{k:v for k,v in d.items() if k!='worlds'})
 d=b.gen(r,24,256,syntax=0,seen=seen,add=True);np.savez_compressed(t/'familiar-s0-24.npz',**{k:v for k,v in d.items() if k!='worlds'})
 files=[P/'run.py',P/'extend.py',P/'refine.py',P/'invariance.py',P/'D_PROTOCOL.md',*sorted(t.glob('*'))]
 for seed in SEEDS:files.append(P/'ext_runs'/f'delta64-{seed}'/'weights.safetensors')
 (P/'D_PREFIT.json').write_text(json.dumps({str(p.relative_to(P)):SHA(p) for p in files},indent=2));print('prepared',len(files),flush=True)
def mem(k,v,g):
 M=k.new_zeros((len(k),64,16))
 for kk,vv,gg in zip(k.split(32,1),v.split(32,1),g.split(32,1)):
  system=(gg*(kk@kk.transpose(-1,-2))).tril(-1);rhs=gg*(vv-kk@M);u=torch.linalg.solve_triangular(system,rhs,upper=False,unitriangular=True);M=M+kk.transpose(-1,-2)@u
 return M
def train(arm,seed):
 torch.manual_seed(seed);m,parent=c.make('delta',seed);out=P/'d_runs'/f'{arm}-{seed}';out.mkdir(parents=True,exist_ok=False);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);tapes={(s,n):a.load(P/'invariance_tapes'/f'train-{seed}-{s}-{n}.npz') for s in (0,1) for n in loads};schedule=[(s,n) for n in loads for s in (0,1)];log=[];start=time.perf_counter();m.train()
 for step in range(STEPS):
  s,n=schedule[step%10];d=tapes[s,n];i=(step//10)*B;sl=slice(i,i+B);x=torch.cat((d['x'][sl],d['ax'][sl]));q=d['q'][sl];q=torch.cat((q,q));y=torch.cat((d['y'][sl],d['ay'][sl]));k,v,g=m.write(m.local(x)).split([64,16,1],-1);k=F.normalize(k,dim=-1);v=v.tanh();g=g.sigmoid();z=m.answer(mem(k,v,g),q);ce=F.cross_entropy(z.flatten(0,1),y.flatten());kl=(1-(k[:B]*k[B:]).sum(-1)).mean();gl=(g[:B]-g[B:]).square().mean();qr=F.normalize(m.read(m.local(q[:B].flatten(0,1))[:,-1]).reshape(B,2,64),dim=-1);ort=(qr[:,0]*qr[:,1]).sum(-1).square().mean();loss=ce
  if arm!='ce':loss=loss+.5*kl
  if arm in ('key_gate','key_gate_orth'):loss=loss+.25*gl
  if arm=='key_gate_orth':loss=loss+.1*ort
  opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1);assert torch.isfinite(gn);opt.step()
  if (step+1)%200==0:log.append([step+1,float(ce.detach()),float(kl.detach()),float(gl.detach()),float(ort.detach()),float(gn)]);print(arm,seed,log[-1],flush=True)
 trainsec=time.perf_counter()-start;save_file({k:v.detach().contiguous() for k,v in m.state_dict().items()},str(out/'weights.safetensors'));torch.save({'optimizer':opt.state_dict(),'rng':torch.get_rng_state(),'step':STEPS},out/'resume.pt');m2,_=c.make('delta',seed);m2.load_state_dict(load_file(str(out/'weights.safetensors')),strict=True);r={};p={}
 for f in sorted((P/'invariance_tapes').glob('*.npz')):
  if f.name.startswith('train'):continue
  r[f.stem],p[f.stem]=a.evalset(m2,a.load(f),'delta64')
 np.savez_compressed(out/'predictions.npz',**p);res={'arm':arm,'seed':seed,'params':sum(p.numel() for p in m.parameters()),'steps':STEPS,'answer_targets':STEPS*B*4,'train_seconds':trainsec,'log':log,'sha':SHA(out/'weights.safetensors'),'resume_sha':SHA(out/'resume.pt'),'parent_sha':parent,'prefit_sha':SHA(P/'D_PREFIT.json'),'metrics':r};(out/'result.json').write_text(json.dumps(res,indent=2));print('DONE',arm,seed,{k:v['pairs'] for k,v in r.items()},flush=True)
if __name__=='__main__':
 torch.set_num_threads(1);torch.set_num_interop_threads(1);p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--arm',choices=ARMS);p.add_argument('--seed',type=int);x=p.parse_args();prepare() if x.prepare else train(x.arm,x.seed)
