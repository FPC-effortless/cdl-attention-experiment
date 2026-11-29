import numpy as np, torch, json, sys, hashlib
from pathlib import Path
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from run003 import make,make_worlds,render,SHA
from probe import Probe,score,count
from transfer import get
P=Path(__file__).resolve().parent
SEEDS=[3601,3607,3613]
def key(x):return tuple(sorted((x[i]-48,x[i+1]-65) for i in range(0,len(x)-3,3)))
def rend(keys,vals,qs):
 h=''.join(f'{a}{chr(65+int(b))};' for a,b in zip(keys,vals));tab=dict(zip(keys,vals));return [[*map(ord,h+'?'+str(int(q))+':')] for q in qs],[int(tab[q])+65 for q in qs]
def gen(n,N,rng,seen,paired=True):
 rows=[]
 while len(rows)<N:
  a=rng.choice(8,n,replace=False);b=rng.choice(8,n,replace=False);q=rng.choice(a,2,replace=False);x,y=rend(a,b,q);k=key(x[0]);
  if k in seen:continue
  alt=b.copy();ii=int(np.where(a==q[0])[0][0]);
  if n<8:alt[ii]=rng.choice([v for v in range(8) if v not in b])
  else:
   j=int(rng.choice([i for i in range(n) if a[i] not in q]));alt[ii],alt[j]=alt[j],alt[ii]
  cx,cy=rend(a,alt,q);ck=key(cx[0]);
  if paired and ck in seen:continue
  seen.add(k)
  if paired:seen.add(ck)
  rows.append({'x':x,'y':y,'cx':cx,'cy':cy})
 return rows

def prepare():
 rng=np.random.default_rng(36001);tr,dev=make_worlds();old=json.load((P/'transfer_panels.json').open());seen={key(r[k][0]) for rs in old.values() for r in rs for k in ('x','cx')};train={};test={'old4':old['4'],'old6':old['6']}
 for n in (4,6):train[str(n)]=gen(n,2048,rng,seen,False)
 train['2']=[{'x':x,'y':y} for x,y in [render(w,bool(rng.integers(2))) for w in tr]]
 test['old2']=[{'x':x,'y':y} for x,y in [render(w,bool(rng.integers(2))) for w in dev]]
 for n in (4,6,8):test['fresh'+str(n)]=gen(n,256,rng,seen,True)
 (P/'mixed_panels.json').write_text(json.dumps({'train':train,'test':test},separators=(',',':')));print('prepared',[(k,len(v)) for k,v in train.items()],[(k,len(v)) for k,v in test.items()])

def tensors(m,rows,c=False):
 x=torch.tensor([r['cx' if c else 'x'] for r in rows]);y=torch.tensor([r['cy' if c else 'y'] for r in rows]);return get(m,x)['bank'],x[:,:,-3:],y

def run(arm):
 panels=json.load((P/'mixed_panels.json').open());m=make(arm).eval();pa=P/'runs'/arm/'weights.safetensors';assert SHA(pa)==json.load((pa.parent/'receipt.json').open())['weights_sha'];m.load_state_dict(load_file(str(pa)),strict=True);features={k:tensors(m,v) for k,v in panels['train'].items()};allmem=torch.cat([f[0] for f in features.values()]);mean=allmem.mean(0);scale=allmem.std(0).clamp(min=.01);norm=lambda v:(v-mean)/scale;features={k:(norm(v[0]),v[1],v[2]) for k,v in features.items()};tests={k:(tensors(m,v),tensors(m,v,True) if 'cx' in v[0] else None) for k,v in panels['test'].items()}
 for seed in SEEDS:
  torch.manual_seed(seed);p=Probe();opt=torch.optim.AdamW(p.parameters(),lr=.002,weight_decay=.01);rng=np.random.default_rng(seed);log=[]
  for i in range(1024):
   key=['2','4','6'][i%3];a,q,y=features[key];ix=torch.tensor(rng.integers(len(a),size=32));z=p(a[ix,None].expand(-1,2,-1).reshape(-1,800),q[ix].flatten(0,1));loss=F.cross_entropy(z,y[ix].flatten());opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(p.parameters(),1);opt.step()
   if (i+1)%256==0:log.append([i+1,float(loss.detach())])
  p.eval();res={}
  for name,(data,cf) in tests.items():
   a,q,y=data;s=score(p,norm(a),q,y);res[name]={'original':s}
   if cf:
    a,q,cy=cf;cs=score(p,norm(a),q,cy);both=int(((torch.tensor(s['pred'])==y).all(-1)&(torch.tensor(cs['pred'])==cy).all(-1)).sum());res[name].update(counterfactual=cs,paired_both=both)
  d=P/'mixed'/f'{arm}-{seed}';d.mkdir(parents=True,exist_ok=False);save_file({**{k:v.detach().contiguous() for k,v in p.state_dict().items()},'normalization.mean':mean.contiguous(),'normalization.scale':scale.contiguous()},str(d/'weights.safetensors'));row={'arm':arm,'seed':seed,'parameters':count(p),'steps':1024,'targets':1024*64,'parent_sha':SHA(pa),'checkpoint_sha':SHA(d/'weights.safetensors'),'loss_log':log,'panels':res};(d/'result.json').write_text(json.dumps(row,separators=(',',':')));print(arm,seed,{k:v['original']['pairs'] for k,v in res.items()},flush=True)
if __name__=='__main__':
 torch.set_num_threads(1);torch.set_num_interop_threads(1);prepare() if sys.argv[1]=='prepare' else run(sys.argv[1])
