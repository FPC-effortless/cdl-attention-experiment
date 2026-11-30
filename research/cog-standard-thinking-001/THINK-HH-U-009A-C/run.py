import argparse, hashlib, json, math, time, os
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
P=Path(__file__).resolve().parent
ARMS=['delta64','delta24','add64','slot64','attention','gru']; SEEDS=[5101,5107,5113]; STEPS=1024; B=32
SHA=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
TRAIN=np.array([i for i in range(64) if (i//8+i%8)%4!=0]); HELD=np.array([i for i in range(64) if (i//8+i%8)%4==0])
def makebatch(r,n,b,held=False,revision=None,alt_syntax=False,seen=None,add=False):
 xs=[]; qs=[]; ys=[]; cxs=[]; cys=[]; rev=[]; worlds=[]
 while len(xs)<b:
  owners=r.choice(HELD if held else TRAIN,n,replace=False); vals=r.integers(8,size=n); rr=bool(r.integers(2)) if revision is None else revision
  rec=list(zip(owners.tolist(),vals.tolist())); j=int(r.integers(n)); v=int((vals[j]+r.integers(1,8))%8)
  if rr:rec.append((int(owners[j]),v)); vals[j]=v
  a=int(owners[j] if rr else r.choice(owners)); other=owners[(owners!=a)&(vals!=vals[np.where(owners==a)[0][0]])]
  if not len(other):continue
  c=int(r.choice(other)); y=[int(vals[np.where(owners==q)[0][0]]) for q in (a,c)]
  # Counterfactual changes only last occurrence of queried owner, to a different value (may equal second owner).
  cf=list(rec); ix=max(i for i,(k,vv) in enumerate(cf) if k==a); new=int((y[0]+r.integers(1,8))%8); cf[ix]=(a,new)
  key=lambda records:tuple(records)
  if seen is not None and (key(rec) in seen or key(cf) in seen):continue
  if add:seen.add(key(rec));seen.add(key(cf))
  name=lambda k:chr(97+k//8)+chr(97+k%8)
  fmt=lambda rs: ''.join((name(k)+chr(65+vv)+';') if not alt_syntax else (name(k)+'='+chr(65+vv)+'!') for k,vv in rs)
  qstr=lambda k:('?'+name(k)+':') if not alt_syntax else ('#'+name(k)+'=')
  # no-revision worlds receive 4 non-informative padding bytes, not a mask or label.
  pad='' if rr else '    ' if not alt_syntax else '     '
  xs.append(list(map(ord,fmt(rec)+pad)));cxs.append(list(map(ord,fmt(cf)+pad)));qs.append([list(map(ord,qstr(k))) for k in (a,c)]);ys.append([65+i for i in y]);cys.append([65+new,65+y[1]]);rev.append(rr);worlds.append({'records':rec,'cf':cf,'queries':[a,c]})
 return dict(x=np.array(xs,np.uint8),q=np.array(qs,np.uint8),y=np.array(ys,np.uint8),cx=np.array(cxs,np.uint8),cy=np.array(cys,np.uint8),rev=np.array(rev),worlds=worlds)
def prepare():
 seen=set(); manifest={}; tdir=P/'tapes';tdir.mkdir(exist_ok=True)
 for seed in SEEDS:
  rng=np.random.default_rng(seed+10000)
  for load in (2,4,6,8):
   d=makebatch(rng,load,STEPS//4*B,seen=None);seen.update(tuple(tuple(t) for t in w['records']) for w in d['worlds']);seen.update(tuple(tuple(t) for t in w['cf']) for w in d['worlds']);
   np.savez_compressed(tdir/f'train-{seed}-{load}.npz',x=d['x'],q=d['q'],y=d['y'],rev=d['rev']);
 rng=np.random.default_rng(512026)
 for domain in ('familiar','held','syntax'):
  for load in (2,4,6,8,12,16) if domain!='syntax' else (2,8):
   d=makebatch(rng,load,256,held=domain=='held',alt_syntax=domain=='syntax',seen=seen,add=True);name=f'{domain}-{load}';np.savez_compressed(tdir/f'{name}.npz',**{k:v for k,v in d.items() if k!='worlds'});(tdir/f'{name}.json').write_text(json.dumps(d['worlds'],separators=(',',':')))
 # note: ordered training worlds can repeat, all eval originals and CF disjoint from training and each other.
 files=[P/'run.py',P/'PROTOCOL.md',*sorted(tdir.glob('*'))];(P/'PREFIT.json').write_text(json.dumps({str(p.relative_to(P)):SHA(p) for p in files},indent=2));print('prepared',len(files),flush=True)
class Mem(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode;self.d=24 if mode=='delta24' else 64;self.emb=nn.Embedding(256,16);self.enc=nn.Sequential(nn.Linear(80,96),nn.GELU(),nn.LayerNorm(96));self.write=nn.Linear(96,81);self.read=nn.Linear(96,64);self.dec=nn.Sequential(nn.Linear(16,64),nn.GELU(),nn.Linear(64,256))
 def local(self,x):
  e=self.emb(F.pad(x,(4,0)));return self.enc(torch.cat([e[:,i:i+x.shape[1]] for i in range(5)],-1))
 def acquire(self,x):
  w=self.write(self.local(x));k,v,g=w.split([64,16,1],-1);g=g.sigmoid();v=v.tanh();k=k[...,:self.d]
  if self.mode=='slot64':
   a=k.softmax(-1)*g;M=x.new_zeros((len(x),self.d,16),dtype=v.dtype)
   # exact parallel affine scan final state (no supplied event boundaries)
   ret=(1-a).flip(1).cumprod(1).flip(1);after=torch.cat([ret[:,1:],torch.ones_like(ret[:,:1])],1)
   return (a*after).transpose(-1,-2)@v
  k=F.normalize(k,dim=-1)
  if self.mode=='attention':return k,v,g
  if self.mode=='add64':return k.transpose(-1,-2)@(v*g)
  # same gated delta recurrence as Native COG; solve lower triangular for updates.
  M=x.new_zeros((len(x),self.d,16),dtype=v.dtype)
  for kk,vv,gg in zip(k.split(32,1),v.split(32,1),g.split(32,1)):
   system=(gg*(kk@kk.transpose(-1,-2))).tril(-1);rhs=gg*(vv-kk@M);u=torch.linalg.solve_triangular(system,rhs,upper=False,unitriangular=True);M=M+kk.transpose(-1,-2)@u
  return M
 def answer(self,M,q):
  b,n,t=q.shape;z=self.read(self.local(q.flatten(0,1))[:,-1]).reshape(b,n,64)[...,:self.d]
  if self.mode=='slot64':h=z.softmax(-1)@M
  elif self.mode=='attention':
   k,v,g=M;s=(F.normalize(z,dim=-1)@k.transpose(-1,-2))*12+g.squeeze(-1).clamp_min(1e-8).log()[:,None];h=s.softmax(-1)@v
  else:h=F.normalize(z,dim=-1)@M
  return self.dec(h)
 def forward(self,x,q):return self.answer(self.acquire(x),q)
class GRU(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(256,16);self.gru=nn.GRU(16,80,batch_first=True);self.dec=nn.Sequential(nn.Linear(80,64),nn.GELU(),nn.Linear(64,256))
 def acquire(self,x):return self.gru(self.emb(x))[1]
 def answer(self,M,q):
  b,n,t=q.shape;s=M[:,:,None,:].expand(-1,-1,n,-1).reshape(1,b*n,80).contiguous();z,_=self.gru(self.emb(q.flatten(0,1)),s);return self.dec(z[:,-1]).reshape(b,n,256)
 def forward(self,x,q):return self.answer(self.acquire(x),q)
def make(arm):return GRU() if arm=='gru' else Mem(arm)
def load(p):
 d=np.load(p);return {k:torch.tensor(d[k],dtype=torch.long if k!='rev' else torch.bool) for k in d.files}
def erase(M,arm):return tuple(torch.zeros_like(x) for x in M) if isinstance(M,tuple) else torch.zeros_like(M)
def shuffle(M,arm):return tuple(x.roll(1,0) for x in M) if isinstance(M,tuple) else M.roll(1,1 if arm=='gru' else 0)
@torch.inference_mode()
def evalset(m,d,arm):
 m.eval();rows=[]
 for i in range(0,len(d['x']),64):
  x,q,y,cx=[d[k][i:i+64] for k in ['x','q','y','cx']];M=m.acquire(x);orig=m.answer(M,q).argmax(-1);cf=m(cx,q).argmax(-1);sh=m.answer(shuffle(M,arm),q).argmax(-1);er=m.answer(erase(M,arm),q).argmax(-1);sw=m.answer(M,q.flip(1)).argmax(-1);fixed=m.answer(M,q[:,:1].expand_as(q)).argmax(-1);rows.append(torch.stack([orig,cf,sh,er,sw,fixed],1))
 p=torch.cat(rows);y=d['y'];cy=d['cy'];good=p[:,0]==y;cg=p[:,1]==cy;pair=good.all(-1);result={'n':len(y),'answers':int(good.sum()),'pairs':int(pair.sum()),'cf_pairs':int(cg.all(-1).sum()),'both_pairs':int((pair&cg.all(-1)).sum()),'revision_pairs':int((pair&d['rev']).sum()),'n_revision':int(d['rev'].sum()),'shuffle_pairs':int((p[:,2]==y).all(-1).sum()),'erased_pairs':int((p[:,3]==y).all(-1).sum()),'query_swap_pairs':int((p[:,4]==y.flip(1)).all(-1).sum()),'fixed_pairs':int((p[:,5]==y).all(-1).sum())};return result,p.numpy()
def train(arm,seed):
 torch.manual_seed(seed);m=make(arm);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01);tapes={n:load(P/'tapes'/f'train-{seed}-{n}.npz') for n in (2,4,6,8)};out=P/'runs'/f'{arm}-{seed}';out.mkdir(parents=True,exist_ok=False);log=[];start=time.perf_counter();m.train()
 for step in range(STEPS):
  n=(2,4,6,8)[step%4];d=tapes[n];i=(step//4)*B;sl=slice(i,i+B);z=m(d['x'][sl],d['q'][sl]);loss=F.cross_entropy(z.flatten(0,1),d['y'][sl].flatten());opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  if (step+1)%256==0:log.append([step+1,float(loss.detach()),float(gn)]);print(arm,seed,log[-1],flush=True)
 trainsec=time.perf_counter()-start;save_file({k:v.detach().contiguous() for k,v in m.state_dict().items()},str(out/'weights.safetensors'));torch.save({'optimizer':opt.state_dict(),'rng':torch.get_rng_state(),'step':STEPS},out/'resume.pt');r={};p={};m2=make(arm);m2.load_state_dict(load_file(str(out/'weights.safetensors')),strict=True)
 for f in sorted((P/'tapes').glob('*.npz')):
  if f.name.startswith('train'):continue
  r[f.stem],p[f.stem]=evalset(m2,load(f),arm)
 np.savez_compressed(out/'predictions.npz',**p);res={'arm':arm,'seed':seed,'params':sum(p.numel() for p in m.parameters()),'steps':STEPS,'answer_targets':STEPS*B*2,'train_seconds':trainsec,'log':log,'sha':SHA(out/'weights.safetensors'),'resume_sha':SHA(out/'resume.pt'),'prefit_sha':SHA(P/'PREFIT.json'),'metrics':r};(out/'result.json').write_text(json.dumps(res,indent=2));print('DONE',arm,seed, {k:v['pairs'] for k,v in r.items()},flush=True)
if __name__=='__main__':
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a=argparse.ArgumentParser();a.add_argument('--prepare',action='store_true');a.add_argument('--arm',choices=ARMS);a.add_argument('--seed',type=int);r=a.parse_args();prepare() if r.prepare else train(r.arm,r.seed)
