import json,hashlib,platform,glob,collections,itertools
from pathlib import Path
import torch,numpy as np
R=Path(__file__).parent;D=torch.load(R/'bank_cache.pt',weights_only=True);mp=D['maps'].tolist();N=6144
assert len(mp)==8192==len(set(map(tuple,mp))) and not set(map(tuple,mp[:N]))&set(map(tuple,mp[N:]))
assert all(len(set(m))<8 for m in mp)
for k in ['HH','U']:assert (D[k]['logits'].argmax(-1)==D['maps']).all()
programs=[''.join(p) for n in range(1,6) for p in itertools.product('FG',repeat=n)]
def oracle(a,b,q,p):
 for c in p:q=mp[b if c=='G' else a][q]
 return q
primary=[];primary_keys=None
for path in sorted(R.glob('*_31??.json')):
 if path.name.startswith(('hidden_','policy_')):continue
 s=json.loads(path.read_text());rr=json.loads((R/(path.stem+'_predictions.json')).read_text())['rows'];assert len(rr)==4096
 assert all(a>=N and b>=N and a!=b and oracle(a,b,q,p)==y and oracle(b,a,q,p)==cy for d,a,b,q,p,y,pr,st,op,er,cy,cf in rr)
 keys=[(d,a,b,q,p,y,cy) for d,a,b,q,p,y,pr,st,op,er,cy,cf in rr]
 if primary_keys is None:primary_keys=keys
 else:assert keys==primary_keys
 assert len(set(keys))==len(keys)
 for g in s['summary']:
  z=[r for r in rr if r[0]==g['depth']];d=g['depth'];r={"n":len(z),"correct":sum(a[5]==a[6] for a in z),"stop_exact":sum(a[7]==d for a in z),"joint":sum(a[5]==a[6] and a[7]==d for a in z),"oracle_depth":sum(a[5]==a[8] for a in z),"erased":sum(a[5]==a[9] for a in z),"cf_n":sum(a[5]!=a[10] for a in z),"cf_pair":sum(a[5]!=a[10] and a[5]==a[6] and a[10]==a[11] for a in z)};assert all(g[k]==v for k,v in r.items()),(path,g,r)
 primary.append(s)
assert len(primary)==24
hidden=[];policy=[];paired=None
# Verify targets and identifiability by brute force for each unique hidden episode; same episodes across all arms.
truth_cache={}
for phase in ['hidden','policy']:
 for path in sorted(R.glob(phase+'_*_31??.json')):
  s=json.loads(path.read_text());rr=json.loads((R/(path.stem+'_predictions.json')).read_text());assert len(rr)==5120
  keys=[]
  for r in rr:
   a,b=r['maps'];dx=tuple(r['demo_x']);dy=tuple(r['demo_y']);q=r['q'];rule=programs[r['rule']] if phase=='hidden' else r['rule'];y=r['target'];assert a>=N and b>=N and a!=b and q not in dx and len(set(dx))==4
   assert oracle(a,b,q,rule)==y and [oracle(a,b,x,rule) for x in dx]==list(dy)
   key=(a,b,dx,dy,q);c=14 if phase=='hidden' and r['depth']<=3 else 62;ck=(key,c)
   if ck not in truth_cache:
    match=[p for p in programs[:c] if tuple(oracle(a,b,x,p) for x in dx)==dy];ys=[oracle(a,b,q,p) for p in match];truth_cache[ck]=(len(match),len(set(ys))==1,ys[0])
   n,idn,oa=truth_cache[ck];assert idn==r['identifiable'] and oa==(r['oracle_answer'] if phase=='hidden' else r['oracle']);assert n>0
   if phase=='hidden':assert n==r['matching_programs']
   keys.append((r['depth'],key,y,rule))
  if paired is None:paired=keys
  else:assert keys==paired
  assert len(set(keys))==len(keys)
  for g in s['summary']:
   z=[r for r in rr if r['depth']==g['depth']];i=[r for r in z if r['identifiable']];assert g['n']==len(z) and g['identifiable']==len(i)
   if phase=='hidden':
    a={'search_correct':sum(r['search_answer']==r['target'] for r in z),'oracle_correct':sum(r['oracle_answer']==r['target'] for r in z),'search_ident_correct':sum(r['search_answer']==r['target'] for r in i),'direct_correct':sum(r['direct_answer']==r['target'] for r in z),'search_coverage':sum(r['learned_matches']>0 for r in z),'map_exact':sum(r['learned_maps_exact'] for r in z)}
   else:
    a={'policy_correct':sum(r['policy']==r['target'] and r['stop']<=8 for r in z),'policy_ident_correct':sum(r['policy']==r['target'] and r['stop']<=8 for r in i),'support_consistent':sum(r['support_consistent'] and r['stop']<=8 for r in z),'stopped':sum(r['stop']<=8 for r in z),'search_correct':sum(r['search']==r['target'] for r in z),'search_ident_correct':sum(r['search']==r['target'] for r in i),'oracle_correct':sum(r['oracle']==r['target'] for r in z)}
   assert all(g[k]==v for k,v in a.items()),(path,g,a)
  (hidden if phase=='hidden' else policy).append(s)
assert len(hidden)==len(policy)==6
result={'verified':True,'primary_runs':len(primary),'hidden_classifier_runs':len(hidden),'hidden_policy_runs':len(policy),'train_maps':N,'test_maps':len(mp)-N,'unique_primary_test_episodes':len(primary_keys),'unique_hidden_test_episodes':len(paired),'primary':primary,'hidden':hidden,'policy':policy,'runtime':{'torch':torch.__version__,'python':platform.python_version(),'cuda':torch.cuda.is_available()}}
(R/'validation.json').write_text(json.dumps(result,indent=2));print('PASS: 36 fits; all primary and hidden raw scores, targets, oracle answer and split checks verified',flush=True)
