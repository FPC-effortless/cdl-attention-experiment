import argparse,hashlib,json,time,sys
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
import run as a
P=a.P;SEEDS=a.SEEDS;ARMS=['delta24','delta64','attention','attn_recency'];B=32;STEPS=1530
SHA=a.SHA;loads=(2,4,6,8,12)
# only for data partition and independent labels; never called by models.
def parse(raw):
 s=bytes(raw).decode().strip();sep=';' if ';' in s else '!';d={}
 for rec in s.split(sep):
  if not rec:continue
  k=8*(ord(rec[0])-97)+ord(rec[1])-97;d[k]=ord(rec[-1])-65
 return tuple(sorted(d.items()))
def gen(r,n,b,held=False,syntax=0,seen=None,add=False):
 xs=[];qs=[];ys=[];cxs=[];cys=[];rev=[];worlds=[]
 while len(xs)<b:
  owners=r.choice(a.HELD if held else a.TRAIN,n,replace=False);vals=r.integers(8,size=n);rr=bool(r.integers(2));rec=list(zip(owners.tolist(),vals.tolist()));j=int(r.integers(n));v=int((vals[j]+r.integers(1,8))%8)
  if rr:rec.append((int(owners[j]),v));vals[j]=v
  own=int(owners[j] if rr else r.choice(owners));other=owners[(owners!=own)&(vals!=vals[np.where(owners==own)[0][0]])]
  if not len(other):continue
  c=int(r.choice(other));y=[int(vals[np.where(owners==q)[0][0]]) for q in (own,c)];cf=list(rec);ix=max(i for i,(k,vv) in enumerate(cf) if k==own);new=int((y[0]+r.integers(1,8))%8);cf[ix]=(own,new)
  k=lambda records:tuple(sorted(dict(records).items()))
  if seen is not None and (k(rec) in seen or k(cf) in seen):continue
  if add:seen.add(k(rec));seen.add(k(cf))
  name=lambda k:chr(97+k//8)+chr(97+k%8)
  fmt=lambda rs:''.join((name(k)+chr(65+vv)+';') if syntax==0 else (name(k)+'='+chr(65+vv)+'!') if syntax==1 else (name(k)+'/'+chr(65+vv)+'.') for k,vv in rs)
  qstr=lambda k:('?'+name(k)+':') if syntax==0 else ('#'+name(k)+'=') if syntax==1 else ('['+name(k)+']')
  pad='' if rr else '    ' if syntax==0 else '     '
  xs.append(list(map(ord,fmt(rec)+pad)));cxs.append(list(map(ord,fmt(cf)+pad)));qs.append([list(map(ord,qstr(k))) for k in (own,c)]);ys.append([65+i for i in y]);cys.append([65+new,65+y[1]]);rev.append(rr);worlds.append({'records':rec,'cf':cf,'queries':[own,c]})
 return dict(x=np.array(xs,np.uint8),q=np.array(qs,np.uint8),y=np.array(ys,np.uint8),cx=np.array(cxs,np.uint8),cy=np.array(cys,np.uint8),rev=np.array(rev),worlds=worlds)
def prepare():
 t=P/'extend_tapes';t.mkdir(exist_ok=True);seen=set()
 for f in (P/'tapes').glob('*.npz'):
  z=np.load(f)
  for k in ['x','cx']:
   if k in z:seen.update(parse(x) for x in z[k])
 for seed in SEEDS:
  r=np.random.default_rng(seed+15000)
  for syntax in (0,1):
   for n in loads:
    d=gen(r,n,STEPS//10*B,syntax=syntax)
    for w in d['worlds']:
     seen.add(tuple(sorted(dict(w['records']).items())));seen.add(tuple(sorted(dict(w['cf']).items())))
    np.savez_compressed(t/f'train-{seed}-{syntax}-{n}.npz',x=d['x'],q=d['q'],y=d['y'],rev=d['rev'])
 r=np.random.default_rng(522026)
 for domain in ('familiar','held'):
  for syntax in (0,1,2):
   for n in (2,4,6,8,12,16) if syntax!=2 else (2,8):
    d=gen(r,n,256,held=domain=='held',syntax=syntax,seen=seen,add=True);name=f'{domain}-s{syntax}-{n}';np.savez_compressed(t/f'{name}.npz',**{k:v for k,v in d.items() if k!='worlds'});(t/f'{name}.json').write_text(json.dumps(d['worlds'],separators=(',',':')))
 d=gen(r,24,256,syntax=0,seen=seen,add=True);np.savez_compressed(t/'familiar-s0-24.npz',**{k:v for k,v in d.items() if k!='worlds'});(t/'familiar-s0-24.json').write_text(json.dumps(d['worlds'],separators=(',',':')))
 files=[P/'run.py',P/'extend.py',P/'EXT_PROTOCOL.md',*sorted(t.glob('*'))];(P/'EXT_PREFIT.json').write_text(json.dumps({str(p.relative_to(P)):SHA(p) for p in files},indent=2));print('prepared',len(files),flush=True)
class Recency(a.Mem):
 def __init__(self):super().__init__('attention');self.age=nn.Parameter(torch.zeros(()))
 def answer(self,M,q):
  b,n,t=q.shape;z=self.read(self.local(q.flatten(0,1))[:,-1]).reshape(b,n,64);k,v,g=M;s=(F.normalize(z,dim=-1)@k.transpose(-1,-2))*12+g.squeeze(-1).clamp_min(1e-8).log()[:,None];age=torch.arange(k.size(1),device=k.device,dtype=k.dtype)-(k.size(1)-1);h=(s+self.age*age).softmax(-1)@v;return self.dec(h)
def make(arm,seed):
 parent='attention' if arm=='attn_recency' else arm;path=P/'runs'/f'{parent}-{seed}'/'weights.safetensors';r=json.loads((path.parent/'result.json').read_text());assert SHA(path)==r['sha'];m=Recency() if arm=='attn_recency' else a.make(arm);state=load_file(str(path));
 if arm=='attn_recency':state['age']=torch.zeros(())
 m.load_state_dict(state,strict=True);return m,SHA(path)
def eval_all(m,arm):
 r={};p={}
 for f in sorted((P/'extend_tapes').glob('*.npz')):
  if f.name.startswith('train'):continue
  r[f.stem],p[f.stem]=a.evalset(m,a.load(f),arm)
 return r,p
def train(arm,seed):
 torch.manual_seed(seed);m,parent=make(arm,seed);out=P/'ext_runs'/f'{arm}-{seed}';out.mkdir(parents=True,exist_ok=False);before,p0=eval_all(m,arm);np.savez_compressed(out/'parent_predictions.npz',**p0);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);tapes={(s,n):a.load(P/'extend_tapes'/f'train-{seed}-{s}-{n}.npz') for s in (0,1) for n in loads};schedule=[(s,n) for n in loads for s in (0,1)];log=[];start=time.perf_counter();m.train()
 for step in range(STEPS):
  s,n=schedule[step%10];d=tapes[s,n];i=(step//10)*B;sl=slice(i,i+B);z=m(d['x'][sl],d['q'][sl]);loss=F.cross_entropy(z.flatten(0,1),d['y'][sl].flatten());opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  if (step+1)%510==0:log.append([step+1,float(loss.detach()),float(gn)]);print(arm,seed,log[-1],flush=True)
 trainsec=time.perf_counter()-start;save_file({k:v.detach().contiguous() for k,v in m.state_dict().items()},str(out/'weights.safetensors'));torch.save({'optimizer':opt.state_dict(),'rng':torch.get_rng_state(),'step':STEPS},out/'resume.pt');m2,_=make(arm,seed);m2.load_state_dict(load_file(str(out/'weights.safetensors')),strict=True);r,p=eval_all(m2,arm);np.savez_compressed(out/'predictions.npz',**p);res={'arm':arm,'seed':seed,'params':sum(p.numel() for p in m.parameters()),'steps':STEPS,'answer_targets':STEPS*B*2,'train_seconds':trainsec,'log':log,'sha':SHA(out/'weights.safetensors'),'resume_sha':SHA(out/'resume.pt'),'parent_sha':parent,'prefit_sha':SHA(P/'EXT_PREFIT.json'),'before':before,'metrics':r};(out/'result.json').write_text(json.dumps(res,indent=2));print('DONE',arm,seed,{k:v['pairs'] for k,v in r.items()},flush=True)
if __name__=='__main__':
 torch.set_num_threads(1);torch.set_num_interop_threads(1);p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--arm',choices=ARMS);p.add_argument('--seed',type=int);x=p.parse_args();prepare() if x.prepare else train(x.arm,x.seed)
