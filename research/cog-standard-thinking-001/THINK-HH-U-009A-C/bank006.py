import argparse,json,time,os
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
import run as a,extend as b,audit005 as au
P=Path(__file__).resolve().parent; OLD=Path('/mnt/data/think005/work');SHA=a.SHA
SEEDS=a.SEEDS; STEPS=500; B=32; LOADS=(2,4,8,12,16); SCHEDULE=[(s,n) for n in LOADS for s in (0,1)]
ARMS={'delta':(1,64,0,False),'b4':(4,16,0,False),'b4bal':(4,16,.05,False),'b8':(8,8,0,False),'b8bal':(8,8,.05,False),'b8wide':(8,16,.05,False),'b8fixed':(8,8,.05,True),'attention':(0,0,0,False)}
def canonical(raw):return tuple(sorted((8*(ord(k[0])-97)+ord(k[1])-97,v-65) for k,v in dict(au.parse(raw)).items()))
def prior():
 seen=set();n=0
 for folder in ('tapes','extend_tapes','refine_tapes','invariance_tapes','confirm_tapes'):
  for f in (OLD/folder).glob('*.npz'):
   with np.load(f) as z:
    for k in ('x','cx','ax'):
     if k in z:
      seen.update(canonical(x) for x in z[k]);n+=len(z[k])
 return seen,n

def prepare():
 t=P/'tapes';t.mkdir(exist_ok=False);seen,nprior=prior();nunique=len(seen);train_labels=0
 for seed in SEEDS:
  rng=np.random.default_rng(660000+seed)
  for s,n in SCHEDULE:
   d=b.gen(rng,n,STEPS//10*B,syntax=s);x=d['x'];y=d['y'];perms=np.stack([rng.permutation(8)+65 for _ in x]);ax=x.copy();mask=(x>=65)&(x<=72)
   for i in range(len(x)):ax[i,mask[i]]=perms[i,x[i,mask[i]]-65]
   ay=np.take_along_axis(perms,y-65,axis=1).astype(np.uint8)
   for xx,yy in ((x,y),(ax,ay)):
    for u,q,v in zip(xx,d['q'],yy):
     assert np.array_equal(au.labels(au.parse(u),q)[0],v);seen.add(canonical(u));train_labels+=2
   np.savez_compressed(t/f'train-{seed}-{s}-{n}.npz',x=x,q=d['q'],y=y,ax=ax,ay=ay,rev=d['rev'])
 rng=np.random.default_rng(661026);before=len(seen);eval_seen=set();labels=0
 for domain in ('familiar','held'):
  for s in (0,1,2):
   for n in ((2,4,8,12,16,24) if domain=='familiar' else (2,4,8,12,16)) if s!=2 else (8,):
    d=b.gen(rng,n,256,held=domain=='held',syntax=s,seen=seen,add=True)
    for xx,yy in ((d['x'],d['y']),(d['cx'],d['cy'])):
     for u,q,v in zip(xx,d['q'],yy):
      assert np.array_equal(au.labels(au.parse(u),q)[0],v);k=canonical(u);assert k not in eval_seen;eval_seen.add(k);labels+=2
    np.savez_compressed(t/f'{domain}-s{s}-{n}.npz',**{k:v for k,v in d.items() if k!='worlds'})
 assert len(seen)-before==len(eval_seen)
 parents=P/'parents';parents.mkdir()
 import shutil
 for seed in SEEDS:
  for arm,fold,par in [('delta','d_runs','ce'),('attention','d_control_runs','attn_recency')]:
   src=OLD/fold/f'{par}-{seed}';r=json.loads((src/'result.json').read_text());assert SHA(src/'weights.safetensors')==r['sha'];shutil.copyfile(src/'weights.safetensors',parents/f'{arm}-{seed}.safetensors');shutil.copyfile(src/'result.json',parents/f'{arm}-{seed}.json')
 files=[P/'bank006.py',P/'PROTOCOL.md',P/'run.py',P/'extend.py',P/'audit005.py',*sorted(t.glob('*')),*sorted(parents.glob('*'))]
 (P/'PREFIT.json').write_text(json.dumps({str(f.relative_to(P)):SHA(f) for f in files},indent=2));(P/'SPLIT.json').write_text(json.dumps(dict(prior_actual_inputs=nprior,prior_unique=nunique,prior_and_new_train_unique=before,train_labels=train_labels,new_eval_tables=len(eval_seen),eval_labels=labels,overlap=0),indent=2));print('PREPARED', (P/'SPLIT.json').read_text(),flush=True)

class Bank(a.Mem):
 def __init__(self,arm):
  super().__init__('delta64');self.arm=arm;self.nb,self.dim,self.bal,self.fixed=ARMS[arm]
  if self.nb>1:
   self.router=nn.Linear(64,self.nb,bias=False);self.project=nn.Linear(64,self.dim,bias=False);nn.init.orthogonal_(self.router.weight);nn.init.orthogonal_(self.project.weight)
   if self.fixed:self.router.weight.requires_grad_(False)
 def keys(self,raw):
  k=F.normalize(raw,dim=-1)
  if self.nb==1:return k,None
  p=(self.router(k)*8).softmax(-1);r=F.one_hot(p.argmax(-1),self.nb).to(p.dtype)+(p-p.detach());z=F.normalize(self.project(k),dim=-1)
  return (r[...,None]*z[...,None,:]).flatten(-2),r
 def factors(self,x):
  k,v,g=self.write(self.local(x)).split([64,16,1],-1);k,r=self.keys(k);return k,v.tanh(),g.sigmoid(),r
 def acquire(self,x,aux=False):
  k,v,g,r=self.factors(x);M=x.new_zeros((len(x),self.nb*self.dim,16),dtype=v.dtype)
  for kk,vv,gg in zip(k.split(32,1),v.split(32,1),g.split(32,1)):
   system=(gg*(kk@kk.transpose(-1,-2))).tril(-1);rhs=gg*(vv-kk@M);u=torch.linalg.solve_triangular(system,rhs,upper=False,unitriangular=True);M=M+kk.transpose(-1,-2)@u
  if aux:
   bal=M.new_zeros(()) if r is None else ((self.nb*(r*g.detach()).sum(1)/g.detach().sum(1).clamp_min(1e-6)-1)**2).mean()
   return M,bal
  return M
 def query(self,q):
  z=self.read(self.local(q.flatten(0,1))[:,-1]).reshape(len(q),q.shape[1],64);return self.keys(z)
 def answer(self,M,q):return self.dec(self.query(q)[0]@M)
 def forward(self,x,q):return self.answer(self.acquire(x),q)
def make(arm,seed):
 torch.manual_seed(seed);parent='attention' if arm=='attention' else 'delta';p=P/'parents'/f'{parent}-{seed}.safetensors';r=json.loads(p.with_suffix('.json').read_text());assert SHA(p)==r['sha'];m=b.Recency() if arm=='attention' else Bank(arm);w=load_file(str(p));missing=m.load_state_dict(w,strict=False);assert not missing.unexpected_keys and set(missing.missing_keys)==({'router.weight','project.weight'} if arm!='attention' and ARMS[arm][0]>1 else set());return m,SHA(p)

@torch.inference_mode()
def evalpanel(m,f,arm):
 z=np.load(f);x,q,y,cx,cy,rev=[torch.tensor(z[k],dtype=torch.long) for k in ('x','q','y','cx','cy','rev')];ps=[];diagn=[]
 for i in range(0,len(x),64):
  sl=slice(i,i+64);xs,qs=x[sl],q[sl];M=m.acquire(xs);p=m.answer(M,qs).argmax(-1);cf=m(cx[sl],qs).argmax(-1);er=m.answer(a.erase(M,arm),qs).argmax(-1);sh=m.answer(a.shuffle(M,arm),qs).argmax(-1);ps.append(torch.stack([p,cf,er,sh],1))
  if isinstance(m,Bank) and m.nb>1:
   k,v,g,r=m.factors(xs);qr=m.query(qs)[1];r=r.argmax(-1).numpy();qr=qr.argmax(-1).numpy();g=g.squeeze(-1).numpy()
   for xx,qq,rs,gs,qr0 in zip(xs.numpy(),qs.numpy(),r,g,qr):
    recs=list(au.record.finditer(bytes(xx.astype(np.uint8)).decode().strip()));records={}
    for rec in recs:
     name=rec.group(1) or rec.group(3) or rec.group(5);lo,hi=rec.span();mass=np.bincount(rs[lo:hi],weights=gs[lo:hi],minlength=m.nb);bn=int(mass.argmax());records.setdefault(name,[]).append(bn)
    owners={k:v[-1] for k,v in records.items()};loads=np.bincount(list(owners.values()),minlength=m.nb);names=[au.query.fullmatch(bytes(z.astype(np.uint8)).decode()).group(1) for z in qq]
    diagnostic=[sum(owners[n]==r for n,r in zip(names,qr0)),int(loads.max()),int((loads>0).sum()),sum(len(set(v))==1 for v in records.values() if len(v)>1),sum(len(v)>1 for v in records.values()),int(qr0[0]!=qr0[1]),sum(loads[owners[n]]-1 for n in names)];diagn.append(diagnostic)
 p=torch.cat(ps);good=p[:,0]==y;cg=p[:,1]==cy;pair=good.all(-1);cp=cg.all(-1);metrics=dict(n=len(x),answers=int(good.sum()),pairs=int(pair.sum()),cf_pairs=int(cp.sum()),both_pairs=int((pair&cp).sum()),revision_pairs=int((pair&rev.bool()).sum()),n_revision=int(rev.sum()),unchanged_both=int((good[:,1]&cg[:,1]).sum()),erased_pairs=int((p[:,2]==y).all(-1).sum()),shuffled_pairs=int((p[:,3]==y).all(-1).sum()))
 if diagn:metrics['routing_sum']=np.array(diagn).sum(0).tolist()
 return metrics,p.numpy(),np.array(diagn,dtype=np.int32)

def train(job):
 arm,seed=job;torch.set_num_threads(1);torch.manual_seed(seed);m,parent=make(arm,seed);out=P/'runs'/f'{arm}-{seed}';out.mkdir(parents=True,exist_ok=False);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);tapes={k:a.load(P/'tapes'/f'train-{seed}-{k[0]}-{k[1]}.npz') for k in SCHEDULE};m.train();log=[];start=time.perf_counter()
 for step in range(STEPS):
  d=tapes[SCHEDULE[step%10]];i=step//10*B;sl=slice(i,i+B);x=torch.cat((d['x'][sl],d['ax'][sl]));q=torch.cat((d['q'][sl],d['q'][sl]));y=torch.cat((d['y'][sl],d['ay'][sl]));opt.zero_grad(set_to_none=True)
  if arm=='attention':z=m(x,q);bal=z.new_zeros(())
  else:M,bal=m.acquire(x,aux=True);z=m.answer(M,q)
  ce=F.cross_entropy(z.flatten(0,1),y.flatten());loss=ce+ARMS[arm][2]*bal;loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1);assert torch.isfinite(gn);opt.step()
  if (step+1)%100==0:log.append([step+1,float(ce.detach()),float(bal.detach()),float(gn)]);print(arm,seed,log[-1],flush=True)
 sec=time.perf_counter()-start;save_file({k:v.detach().contiguous() for k,v in m.state_dict().items()},str(out/'weights.safetensors'));torch.save({'optimizer':opt.state_dict(),'rng':torch.get_rng_state(),'step':STEPS},out/'resume.pt');m2,_=make(arm,seed);m2.load_state_dict(load_file(str(out/'weights.safetensors')),strict=True);m2.eval();r={};p={};diag={}
 for f in sorted((P/'tapes').glob('*.npz')):
  if f.name.startswith('train'):continue
  r[f.stem],p[f.stem],diag[f.stem]=evalpanel(m2,f,arm)
 np.savez_compressed(out/'predictions.npz',**p);np.savez_compressed(out/'routing.npz',**diag);(out/'result.json').write_text(json.dumps(dict(arm=arm,seed=seed,params=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),steps=STEPS,answer_targets=STEPS*B*4,train_seconds=sec,log=log,sha=SHA(out/'weights.safetensors'),resume_sha=SHA(out/'resume.pt'),parent_sha=parent,prefit_sha=SHA(P/'PREFIT.json'),metrics=r),indent=2));print('DONE',arm,seed,{k:v['pairs'] for k,v in r.items() if k in ['held-s0-2','held-s0-8','held-s1-8','held-s0-16','familiar-s0-24','familiar-s1-24']},flush=True)
if __name__=='__main__':
 torch.set_num_threads(1);torch.set_num_interop_threads(1);arg=argparse.ArgumentParser();arg.add_argument('--prepare',action='store_true');arg.add_argument('--train',action='store_true');opts=arg.parse_args()
 if opts.prepare:prepare()
 elif opts.train:
  from concurrent.futures import ProcessPoolExecutor
  assert all(SHA(P/k)==v for k,v in json.loads((P/'PREFIT.json').read_text()).items());jobs=[(arm,seed) for arm in ARMS for seed in SEEDS]
  with ProcessPoolExecutor(4) as pool:list(pool.map(train,jobs))
