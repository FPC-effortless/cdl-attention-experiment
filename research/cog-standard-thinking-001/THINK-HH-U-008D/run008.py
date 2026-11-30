import os,sys,json,hashlib,itertools,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
P=Path(__file__).resolve().parent;OLD=Path(os.getenv('COG007_DIR','/mnt/data/think007_intake/work'))
sys.path.insert(0,str(OLD));import bank006 as b,exp007 as a
SEEDS=(5101,5107,5113);ARMS=('b4','b8bal');MODES=('confidence','read','full','ce');STEPS=192;BATCH=128
SHA=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare():
 t=P/'tapes';t.mkdir(exist_ok=False);manifest=json.loads((OLD.parent/'SHA256SUMS.json').read_text());assert all(SHA(OLD.parent/k)==v for k,v in manifest.items());seen=set()
 for folder in ('tapes','joint_tapes'):
  for f in (OLD/folder).glob('*.npz'):
   with np.load(f) as z:
    for k in ('x','cx'):seen.update(b.canonical(x) for x in z[k])
 prior=len(seen);rng=np.random.default_rng(880026);audit=0
 specs=[('train',False,s,n,512) for n in (4,8,16) for s in (0,1)]+[(d,h,s,n,256) for d,h,s,n in [('held',True,0,8),('held',True,0,16),('held',True,1,8),('held',True,2,8),('familiar',False,0,8),('familiar',False,0,24)]]
 for d,h,s,n,k in specs:
  z=b.b.gen(rng,n,k,held=h,syntax=s,seen=seen,add=True);st=[]
  for x,q,y,cx,cy,rev in zip(z['x'],z['q'],z['y'],z['cx'],z['cy'],z['rev']):
   rec=b.au.parse(x);crec=b.au.parse(cx);yy,names=b.au.labels(rec,q);cc,cn=b.au.labels(crec,q);assert np.array_equal(y,yy) and np.array_equal(cy,cc) and names==cn and y[0]!=cy[0] and y[1]==cy[1];audit+=4;assert all(((ord(k[0])-97+ord(k[1])-97)%4==0)==h for k,v in rec);vs=[v for k,v in rec if k==names[0]];st.append(vs[-2] if len(vs)>1 else -1)
  np.savez_compressed(t/f'{d}-s{s}-{n}.npz',**{k:v for k,v in z.items() if k!='worlds'},stale=np.array(st,dtype=np.int16))
 assert len(seen)-prior==sum(2*k for d,h,s,n,k in specs)
 lock={'files':{f.name:SHA(f) for f in [P/'run008.py',P/'PROTOCOL.md']},'tapes':{f.name:SHA(f) for f in t.glob('*.npz')},'parents':{f'{arm}-{seed}':SHA(OLD/'joint_runs'/f'{arm}-{seed}-s0-c0'/'weights.safetensors') for arm,seed in itertools.product(ARMS,SEEDS)},'archive_entries':len(manifest),'excluded_007_tables':prior,'new_tables':len(seen)-prior,'target_values_checked':audit};(P/'LOCK.json').write_text(json.dumps(lock,indent=2));print('prepared',lock['new_tables'],'tables',audit,'targets',flush=True)
def load_parent(arm,seed):
 rdir=OLD/'joint_runs'/f'{arm}-{seed}-s0-c0';r=json.loads((rdir/'result.json').read_text());f=rdir/'weights.safetensors';assert SHA(f)==r['sha']==json.loads((P/'LOCK.json').read_text())['parents'][f'{arm}-{seed}'];m=b.Bank(arm);m.load_state_dict(load_file(str(f)),strict=True);m.eval().requires_grad_(False);return m
@torch.no_grad()
def cache(m,x,q):
 fs=[];ls=[];aa=[]
 for i in range(0,len(x),64):
  sl=slice(i,i+64);xt=torch.as_tensor(x[sl],dtype=torch.long);qt=torch.as_tensor(q[sl],dtype=torch.long);f,l,aff,_=a.features(m,m.acquire(xt),qt);pr=l.softmax(-1);top=pr.topk(2,dim=-1).values;entropy=-(pr*pr.clamp_min(1e-12).log()).sum(-1);f=torch.cat([f,top[...,0,None],(top[...,0]-top[...,1])[...,None],entropy[...,None]],dim=-1);fs.append(f);ls.append(l.log_softmax(-1));aa.append(aff)
 return torch.cat(fs),torch.cat(ls),torch.cat(aa)
def mask(f,mode):
 if mode=='confidence':f=f.clone();f[...,:80]=0;f[...,81:83]=0
 elif mode=='read':f=f.clone();f[...,:64]=0
 return f
class Score(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(86,64),nn.GELU(),nn.Linear(64,1));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,f):return self.net(f).squeeze(-1)
def mixture(l,aff):return torch.logsumexp(l+aff.log_softmax(-1)[...,None],-2)
def pred_select(l,s):return l.argmax(-1).gather(-1,s.argmax(-1,keepdim=True)).squeeze(-1)
def adaptive(l,aff,s=None,tau=.95):
 shape=l.shape[:-2];N=l.shape[-2];done=torch.zeros(shape,dtype=torch.bool);p=torch.zeros(shape,dtype=torch.long);cnt=torch.zeros(shape,dtype=torch.long);early=torch.zeros_like(done)
 for n in [i for i in (1,2,4,8) if i<=N]:
  if s is None:v,pn=mixture(l[...,:n,:],aff[...,:n]).exp().max(-1)
  else:v,ind=s[...,:n].sigmoid().max(-1);pn=l[...,:n,:].argmax(-1).gather(-1,ind[...,None]).squeeze(-1)
  take=(~done)&((v>=tau)|(n==N));p[take]=pn[take];cnt[take]=n;early[take]=(n<N);done|=take
 assert done.all();return p,cnt,early
def evalpred(l,f,aff,models):
 out={};select={};ada={};maxp=l.exp().amax(-1);out['top1']=l[...,0,:].argmax(-1);out['fixed_top2']=mixture(l[...,:2,:],aff[...,:2]).argmax(-1);out['fixed_all']=mixture(l,aff).argmax(-1);out['max_conf']=pred_select(l,maxp);select['max_conf']=(out['max_conf'],maxp.amax(-1));ada['fixed_all']=adaptive(l,aff)
 for mode,m in models.items():
  s=m(mask(f,mode))
  if mode=='ce':out['ce_all']=mixture(l,s+aff).argmax(-1);out['ce_top2']=mixture(l[...,:2,:],(s+aff)[...,:2]).argmax(-1)
  else:out[mode+'_all']=pred_select(l,s);out[mode+'_top2']=pred_select(l[...,:2,:],s[...,:2]);select[mode]=(out[mode+'_all'],s.sigmoid().amax(-1));ada[mode]=adaptive(l,aff,s)
 return out,select,ada

def job(job):
 arm,seed=job;torch.set_num_threads(1);torch.manual_seed(seed);m=load_parent(arm,seed);out=P/'runs'/f'{arm}-{seed}';out.mkdir(parents=True,exist_ok=False)
 with np.load(OLD/'joint_tapes/held-s0-8.npz') as z,np.load(OLD/'joint_runs'/f'{arm}-{seed}-s0-c0'/'predictions.npz') as pred:
  n=0
  for i,k in enumerate(('x','cx')):
   f,l,aff=cache(m,z[k],z['q']);p=l[...,0,:].argmax(-1).numpy();q=mixture(l,aff).argmax(-1).numpy();assert np.array_equal(p,pred['held-s0-8__top1'][:,i]);assert np.array_equal(q,pred['held-s0-8__all'][:,i]);n+=p.size+q.size
 print('baseline replay',arm,seed,n,flush=True);ts=[]
 for file in sorted((P/'tapes').glob('train*.npz')):
  with np.load(file) as z:
   for x,y in (('x','y'),('cx','cy')):
    f,l,aff=cache(m,z[x],z['q']);ts.append((f.flatten(0,1),l.flatten(0,1),aff.flatten(0,1),torch.as_tensor(z[y],dtype=torch.long).flatten()))
 f,l,aff,y=map(torch.cat,zip(*ts));del ts;models={};train={};target=l.argmax(-1).eq(y[:,None]).float()
 for mode in MODES:
  torch.manual_seed(seed+8800);mod=Score();opt=torch.optim.AdamW(mod.parameters(),lr=.002,weight_decay=.01);rng=torch.Generator().manual_seed(seed+8811);start=time.perf_counter();logs=[]
  for step in range(STEPS):
   j=torch.randint(len(y),(BATCH,),generator=rng);s=mod(mask(f[j],mode));loss=F.nll_loss(mixture(l[j],s+aff[j]),y[j]) if mode=='ce' else F.binary_cross_entropy_with_logits(s,target[j]);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(mod.parameters(),1);opt.step()
   if (step+1)%64==0:logs.append(float(loss.detach()))
  weight=out/f'{mode}.safetensors';save_file(mod.state_dict(),str(weight));mod2=Score();mod2.load_state_dict(load_file(str(weight)),strict=True);mod2.eval();assert torch.equal(mod(f[:8]),mod2(f[:8]));models[mode]=mod2;train[mode]={'sha':SHA(weight),'params':sum(p.numel() for p in mod.parameters()),'targets':STEPS*BATCH,'losses':logs,'seconds':time.perf_counter()-start}
 print('fit done',arm,seed,flush=True);del f,l,aff,y,target;results={};raw={}
 with torch.no_grad():
  for file in sorted((P/'tapes').glob('*.npz')):
   if file.name.startswith('train'):continue
   name=file.stem
   with np.load(file) as z:
    ys=[torch.as_tensor(z[k],dtype=torch.long) for k in ('y','cy')];outs=[];sels=[];adas=[];oracle=[];stale=torch.as_tensor(z['stale']);rev=torch.as_tensor(z['rev'])
    for j,k in enumerate(('x','cx')):
     f,l,aff=cache(m,z[k],z['q']);o,s,ad=evalpred(l,f,aff,models);outs.append(o);sels.append(s);adas.append(ad);oracle.append(l.argmax(-1).eq(ys[j][...,None]).any(-1));raw[name+'__candidate'+str(j)]=l.argmax(-1).numpy().astype(np.uint8)
    rr={}
    for k,p in outs[0].items():
     q=outs[1][k];ok=p.eq(ys[0]);cf=q.eq(ys[1]);rr[k]={'pairs':int(ok.all(-1).sum()),'cf_pairs':int(cf.all(-1).sum()),'both_pairs':int((ok.all(-1)&cf.all(-1)).sum()),'answers':int(ok.sum()),'stale_errors':int(((p[:,0]==stale)&rev).sum()),'revision_n':int(rev.sum())};raw[name+'__'+k]=torch.stack([p,q],1).numpy().astype(np.uint8)
    rr['oracle']={'pairs':int(oracle[0].all(-1).sum()),'both_pairs':int((oracle[0].all(-1)&oracle[1].all(-1)).sum())}
    for k,(p,c) in sels[0].items():
     keep=c>=.95;rr[k+'_select']={'accepted':int(keep.sum()),'wrong':int((keep&p.ne(ys[0])).sum()),'total':p.numel()};raw[name+'__'+k+'_select']=torch.stack([p,c],-1).numpy()
    for k,(p,c,e) in adas[0].items():
     rr[k+'_adaptive']={'pairs':int(p.eq(ys[0]).all(-1).sum()),'reads':int(c.sum()),'total':p.numel(),'early':int(e.sum()),'wrong_early':int((e&p.ne(ys[0])).sum())};raw[name+'__'+k+'_adaptive']=torch.stack([p,c,e.long()],-1).numpy().astype(np.uint8)
    results[name]=rr
 np.savez_compressed(out/'predictions.npz',**raw);(out/'result.json').write_text(json.dumps({'arm':arm,'seed':seed,'replayed':n,'train':train,'panels':results,'raw_sha':SHA(out/'predictions.npz')},indent=2));print('DONE',arm,seed,{k:v['pairs'] for k,v in results['held-s0-8'].items() if 'pairs' in v},flush=True)
if __name__=='__main__':
 torch.set_num_threads(1)
 if sys.argv[1]=='prep':prepare()
 else:
  from concurrent.futures import ProcessPoolExecutor
  lock=json.loads((P/'LOCK.json').read_text());assert all(SHA(P/k)==v for k,v in lock['files'].items());assert all(SHA(P/'tapes'/k)==v for k,v in lock['tapes'].items());
  with ProcessPoolExecutor(3) as ex:list(ex.map(job,[(sys.argv[1],s) for s in SEEDS]))
