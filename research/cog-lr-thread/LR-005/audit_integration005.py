import json,numpy as np,time
from pathlib import Path
ROOT=Path(__file__).parent;A=[(0,1),(1,0),(1,1),(1,-1)];R=((np.arange(256)[:,None]>>np.arange(8))&1).astype(np.uint8);H=np.arange(1024);T=np.tile(R,(4,1))
def patches(x,a):
 i,j=np.indices(x.shape[-2:]);n,m=x.shape[-2:];u,v=A[a];return 4*x[..., (i-u)%n,(j-v)%m]+2*x+x[...,(i+u)%n,(j+v)%m]
def apply(h,x,d):
 z=np.broadcast_to(x,(len(h),*x.shape)).copy()
 for a in range(4):
  ids=np.flatnonzero(h//256==a);w=z[ids];rows=np.arange(len(ids))[:,None,None];t=R[h[ids]%256]
  for _ in range(d):w=t[rows,patches(w,a)]
  z[ids]=w
 return z
def cand(t):return H[((t[H//256]==2)|(t[H//256]==T)).all(-1)]
def match(h,x,y):return h[(apply(h,x,1)==y).all((1,2))]
E=np.load(ROOT/'integration_episodes.npz');S=json.loads((ROOT/'integration_summary.json').read_text());test=set(np.load(ROOT/'acq_test.npz')['test_rules']);n=len(E['hidden']);assert all(r in test for r in E['hidden'][:,1]);refs=[];t0=time.monotonic()
for i,(a,r,d,s,_) in enumerate(E['hidden']):
 h=H[(apply(H,E['x'][i],1)==E['y'][i]).all((1,2))];assert a*256+r in h;assert np.array_equal(apply(np.array([a*256+r]),E['q'][i,:s,:s],d)[0],E['target'][i,:s,:s]);refs.append(h)
res=[]
for rec in S:
 k,seed=rec['arch'],rec['seed'];p=np.load(ROOT/f'int_{k}_{seed}.npz');stats={}
 for stage in ['initial','active']:
  sums={x:0 for x in ['correct','certified','false_certainty','false_certainty_selected_still_verified','selected_verified','selected_nonempty','truth_retained','exact_candidate_set','candidate_set_subset']}
  for i,(a,r,d,s,_) in enumerate(E['hidden']):
   h=cand(p[stage][i]);ref=refs[i];probe=p['probe'][i]
   if stage=='active' and probe>=0:
    x=E['probes'][i,probe];y=apply(np.array([a*256+r]),x,1)[0];ref=match(ref,x,y)
   sel=int(p[f'{stage}_selected'][i]);truth=a*256+r;assert truth in ref;exact=False;cert=False;verified=False
   sums['truth_retained']+=int(truth in h);sums['exact_candidate_set']+=int(np.array_equal(h,ref));sums['candidate_set_subset']+=int(np.isin(h,ref).all())
   if len(h):
    z=apply(h,E['q'][i,:s,:s],d);keys=[w.tobytes() for w in z];ct={}
    for x in keys:ct[x]=ct.get(x,0)+1
    best=next(j for j,x in enumerate(keys) if ct[x]==max(ct.values()));assert sel==h[best];exact=bool(np.array_equal(z[best],E['target'][i,:s,:s]));cert=len(ct)==1;verified=sel in ref;sums['selected_nonempty']+=1;sums['selected_verified']+=int(verified)
   else:assert sel==-1
   assert bool(p[f'{stage}_exact'][i])==exact
   sums['correct']+=int(exact);sums['certified']+=int(cert);sums['false_certainty']+=int(cert and not exact);sums['false_certainty_selected_still_verified']+=int(cert and not exact and verified)
  for x,y in [('correct','exact'),('certified','certified'),('false_certainty','false_certainty'),('truth_retained','truth_retained'),('exact_candidate_set','candidate_set_correct')]:assert sums[x]==rec[stage][y],(k,seed,stage,x,sums[x],rec[stage][y])
  stats[stage]=sums
 res.append(dict(arch=k,seed=seed,stats=stats));print(k,seed,stats['active'],flush=True)
(ROOT/'integration_audit.json').write_text(json.dumps({'n':n,'runs':len(res),'episode_evaluations':2*n*len(res),'seconds':time.monotonic()-t0,'records':res},indent=2))
