import json,time,glob,itertools,statistics,hashlib
from pathlib import Path
import numpy as np,torch
R=Path(__file__).parent;O=R.parent/'cog_lr_003';maps=torch.load(O/'bank_cache.pt',weights_only=True)['maps'].numpy();files=sorted(R.glob('*_predictions.npz'));base=np.load(files[0]);x=base['x'];g=base['goal'];ids=base['ids'];y=base['y'];truth=base['truth'];n=len(x);data=[(maps[ii].tolist(),tuple(s),tuple(t)) for ii,s,t in zip(ids,x,g)]
assert len(set(map(tuple,maps.tolist())))==len(maps) and ids.min()>=6144 and ids.max()<8192
assert len(set((tuple(i),tuple(s),int(t)) for i,s,t in zip(ids,x,truth)))==n
# Independent reference, enumerate actual strings and directly compose maps from scratch. Vectorized, never uses previous search implementation.
ref=np.full(n,-1);rp=np.zeros(n,int);bits=np.zeros(n,int);ix=np.arange(n)[:,None];mp=maps[ids]
for depth in range(1,9):
 for j,ops in enumerate(itertools.product([0,1],repeat=depth)):
  z=x.copy()
  for op in ops:z=mp[ix,op,z]
  ok=(z[:,:4]==g).all(1);new=ok&(rp==0);rp[new]=2**depth+j;ref[new]=z[new,4];bits|=np.where(ok,1<<z[:,4],0)
assert np.array_equal(ref,base['ref']) and np.array_equal(bits,base['bits']) and np.array_equal(rp,base['ref_pid'])
# Confirm ground truth, distinct demonstrations and query.
for i,(m,s,t) in enumerate(data):
 assert len(set(s))==5;z=s
 for op in bin(int(truth[i]))[3:]:z=tuple(m[int(op)][k] for k in z)
 assert z[:4]==t and z[4]==y[i]
ident=(bits&(bits-1))==0
# Check all per-seed raw rows independently; every selected program is replayed on true maps (learned tables verified equal during execution).
metrics={};total_verified=0
for path in files:
 f=np.load(path);rec=json.loads((R/path.name.replace('_predictions.npz','_eval.json')).read_text());
 for k in ('ids','x','goal','y','truth','depth','bits','ref','ref_pid'):assert np.array_equal(f[k],base[k])
 for tag,m in rec['methods'].items():
  a,p,e,sc=f[tag].T;good=p>0
  for i in np.flatnonzero(good):
   mm,s,t=data[i];z=s
   for op in bin(int(p[i]))[3:]:z=tuple(mm[int(op)][k] for k in z)
   assert z[:4]==t and z[4]==a[i];total_verified+=1
  assert (a[~good]==-1).all() and int((a==y).sum())==m['correct'] and int(good.sum())==m['solved'] and int(((a==y)&ident).sum())==m['ident_correct'] and int(e.sum())==m['edges']
  mm=metrics.setdefault(tag,dict(correct=0,solved=0,ident_correct=0,edges=0,scores=0,seconds=0))
  for k in mm:mm[k]+=m[k] or 0
 assert np.array_equal(f['replay_hybrid'],f['hybrid'][:,0]) and np.array_equal(f['replay_merge'],ref)
# Exact first solution and complete support-consistent query answer set. Shared scalar implementation for comparable timing.
def search(item,mode,full=False):
 m,root,t=item;front=[(root,1)];seen=set();p=0;a=-1;bits=0;edges=0;first=0;pruned=0;merged=0
 pairs=[(i,j) for i in range(4) for j in range(i+1,4) if t[i]!=t[j]] if mode=='collision' else []
 for depth in range(1,9):
  nxt=[]
  for s,pr in front:
   for op in (0,1):
    z=tuple(m[op][k] for k in s);edges+=1
    if mode=='collision' and any(z[i]==z[j] for i,j in pairs):pruned+=1;continue
    if mode!='plain':
     if z in seen:merged+=1;continue
     seen.add(z)
    pp=pr*2+op
    if z[:4]==t:
     bits|=1<<z[4]
     if not p:
      p=pp;a=z[4];first=edges
      if not full:return p,a,bits,first,edges,pruned,merged
    nxt.append((z,pp))
  front=nxt
  if not front:break
 return p,a,bits,first,edges,pruned,merged
result={};out={}
for mode in ('plain','merge','collision'):
 f=np.array([search(item,mode,True) for item in data]);assert np.array_equal(f[:,:3],np.column_stack([rp,ref,bits]));out[mode]=f
 times=[]
 for _ in range(5):
  t=time.perf_counter();z=np.array([search(item,mode) for item in data]);times.append(time.perf_counter()-t);assert np.array_equal(z[:,:2],np.column_stack([rp,ref]));assert np.array_equal(z[:,3],f[:,3])
 result[mode]=dict(first_edges=int(f[:,3].sum()),full_edges=int(f[:,4].sum()),pruned=int(f[:,5].sum()),merged=int(f[:,6].sum()),first_seconds=times,median_seconds=statistics.median(times));print(mode,result[mode],flush=True)
np.savez_compressed(R/'exact_pruning_predictions.npz',**out);overlap=0
prev=json.loads((O/'policy_HH_3101_predictions.json').read_text());old=set((tuple(r['maps']),tuple(r['demo_x'])+(r['q'],),int('1'+''.join('0' if a=='F' else '1' for a in r['rule']),2)) for r in prev);overlap=sum((tuple(i),tuple(s),int(t)) in old for i,s,t in zip(ids,x,truth));res=dict(n=n,evaluations=n*len(files),unique_episode_overlap_lr003=overlap,verified_returned_programs=total_verified,reference_correct=int((ref==y).sum()),ident_n=int(ident.sum()),methods=metrics,exact=result,by_depth=[dict(depth=i,n=int((base['depth']==i).sum()),correct=int(((ref==y)&(base['depth']==i)).sum()),ident=int((ident&(base['depth']==i)).sum())) for i in range(1,9)]);(R/'audit.json').write_text(json.dumps(res,indent=2));print('PASS',n,total_verified,overlap,flush=True)
