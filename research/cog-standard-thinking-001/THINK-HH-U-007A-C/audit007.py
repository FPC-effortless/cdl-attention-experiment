import json,sys,collections
from pathlib import Path
import numpy as np,torch
from safetensors.torch import load_file
import exp007 as a,joint007 as j,adapt007 as c
P=a.P;SHA=a.SHA

def recount(p,d):
 y,cy,rev=d['y'],d['cy'],d['rev'].astype(bool);g=p[:,0]==y;h=p[:,1]==cy;o=g.all(1);cf=h.all(1)
 return dict(n=len(y),answers=int(g.sum()),pairs=int(o.sum()),cf_pairs=int(cf.sum()),both_pairs=int((o&cf).sum()),revision_pairs=int((o&rev).sum()),n_revision=int(rev.sum()),unchanged_both=int((g[:,1]&h[:,1]).sum()),erased_pairs=int((p[:,2]==y).all(1).sum()),shuffled_pairs=int((p[:,3]==y).all(1).sum()))

def control(m,d,arm):
 d={k:torch.tensor(v,dtype=torch.long) for k,v in d.items()};parts=[]
 with torch.inference_mode():
  for i in range(0,len(d['y']),64):
   sl=slice(i,i+64);x,q,cx=d['x'][sl],d['q'][sl],d['cx'][sl];M=m.acquire(x);C=m.acquire(cx);parts.append(torch.stack([m.answer(z,q).argmax(-1) for z in (M,C,a.b.a.erase(M,arm),a.b.a.shuffle(M,arm))],1))
 return torch.cat(parts).numpy().astype(np.uint8)

def dataaudit():
 seen,n=a.b.prior();groups={'005':n}
 for folder in (a.OLD/'tapes',a.OLD/'gate_tapes',P/'tapes',P/'joint_tapes'):
  count=0
  for f in sorted(folder.glob('*.npz')):
   with np.load(f) as d:
    for key,yk in [('x','y'),('cx','cy'),('ax','ay')]:
     if key not in d:continue
     for x,q,y in zip(d[key],d['q'],d[yk]):
      # independent record parsing through original verified audit parser.
      rec=a.b.au.parse(x);assert np.array_equal(a.b.au.labels(rec,q)[0],y);k=a.b.canonical(x)
      if folder.parent==P:assert k not in seen,(folder,f.name,k)
      seen.add(k);count+=1
  groups[str(folder)]=count
 return groups

def audit_a(path):
 r=json.loads((path/'result.json').read_text());arm,seed=r['arm'],r['seed'];m=a.parent(arm,seed);arbs={};models=0;n=0
 for mode in a.MODES if arm in a.ARMS else ():
  v=r['train'][mode];f=path/f'{mode}.safetensors';assert SHA(f)==v['sha'] and SHA(path/f'{mode}-resume.pt')==v['resume_sha'];net=a.Arb();net.load_state_dict(load_file(str(f)),strict=True);arbs[mode]=net.eval();models+=1
 with np.load(path/'predictions.npz') as z:
  for f in sorted((P/'tapes').glob('*.npz')):
   with np.load(f) as d:
    prs=a.score(m,arbs,a.b.a.load(f)) if arm in a.ARMS else {'direct':control(m,d,arm)}
    for k,p in prs.items():
     assert np.array_equal(p,z[f.stem+'__'+k]),(path,f,k)
     if k!='oracle_sham':assert recount(p,d)==r['metrics'][f.stem][k]
     n+=p.size
 return models,n

def audit_b(path,trained):
 r=json.loads((path/'result.json').read_text());arm,seed=r['arm'],r['seed'];m=a.parent(arm,seed);models=0;n=0
 if trained:
  assert SHA(path/'weights.safetensors')==r['sha'] and SHA(path/'resume.pt')==r['resume_sha'];m.load_state_dict(load_file(str(path/'weights.safetensors')),strict=True);models=1
 prs={}
 if arm in j.ARMS:
  v,prs,route=j.evaluate(m);assert v==r['metrics'];
  with np.load(path/'routing.npz') as z:
   for k,p in route.items():assert np.array_equal(p,z[k])
 with np.load(path/'predictions.npz') as z:
  for f in sorted((P/'joint_tapes').glob('*.npz')):
   with np.load(f) as d:
    for k in r['metrics'][f.stem]:
     if k=='routing_sum':continue
     p=prs[f.stem+'__'+k] if arm in j.ARMS else control(m,d,arm);assert np.array_equal(p,z[f.stem+'__'+k]);assert recount(p,d)==r['metrics'][f.stem][k];n+=p.size
 return models,n

def audit_c(path):
 name=path.stem;arm,seed=name.rsplit('-',1);m=a.parent(arm,int(seed));r,raw,e=c.evaluate(m);ref=json.loads((P/'ADAPTIVE.json').read_text())[name];assert r==ref['metrics'] and e==ref['zero_banks'];n=0
 with np.load(path) as z:
  for k,p in raw.items():assert np.array_equal(p,z[k]);n+=p.size
 return 0,n

if __name__=='__main__':
 torch.set_num_threads(1);torch.set_num_interop_threads(1);from concurrent.futures import ProcessPoolExecutor
 lock=json.loads((P/'PREFIT.json').read_text());assert all(SHA(P/k)==v for k,v in lock['source'].items());assert all(SHA(P/'tapes'/k)==v for k,v in lock['evaluation'].items());assert all(SHA(a.OLD/'tapes'/k)==v for k,v in lock['training'].items());l=json.loads((P/'JOINT_PREFIT.json').read_text());assert all(SHA(P/k)==v for k,v in l['source'].items());assert all(SHA(P/'joint_tapes'/k)==v for k,v in l['evaluation'].items())
 out={'split_audit':dataaudit()};
 with ProcessPoolExecutor(4) as ex:
  for label,func,args in [('A',audit_a,sorted((P/'runs').iterdir())),('B',audit_b,sorted((P/'joint_runs').iterdir())),('B_controls',audit_b,sorted((P/'joint_controls').iterdir())),('C',audit_c,sorted((P/'adaptive_runs').glob('*.npz')))]:
   if label in ('B','B_controls'):res=list(ex.map(func,args,[label=='B']*len(args)))
   else:res=list(ex.map(func,args))
   out[label]={'endpoints':len(res),'trained_checkpoints_verified':sum(x[0] for x in res),'replayed_values':sum(x[1] for x in res)};print(label,out[label],flush=True)
 (P/'AUDIT.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
