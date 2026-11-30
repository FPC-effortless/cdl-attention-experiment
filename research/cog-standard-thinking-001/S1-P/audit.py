"""Independently recount results, identities, and rule controls; no training or tuning."""
from pathlib import Path
import json,hashlib,re,math,numpy as np
P=Path(__file__).parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
lock=json.loads((P/'LOCK.json').read_text());assert all(sha(P/k)==v for k,v in lock['files'].items())
facts=json.loads((P/'facts.json').read_text());names=json.loads((P/'identity_splits.json').read_text());assert not (set(names['train'])&set(names['dev']) or set(names['train'])&set(names['shift']) or set(names['dev'])&set(names['shift']))
seen=set();oracle=0;rows=0
for k,panel in facts.items():
 for r in panel:
  for p,y in zip(r['prompts'],r['targets']):
   assert p not in seen or k=='train' # equal queries across different histories are not expected; train duplicates allowed but count below
   seen.add(p);hist,query=p.split('?');d={a:int(b) for a,b in re.findall(r'([A-Z]{2})[=:]([1-8])',hist)};oracle+=ord(str(d[query[:2]]))==y;rows+=1
assert oracle==rows
out={'lock_verified':len(lock['files']),'oracle_correct':oracle,'oracle_total':rows,'arm_results':{},'simple_baselines':{}}
for k,panel in facts.items():
 if k=='train':continue
 ys=np.array([r['targets'] for r in panel]);a=[];b=[];c=[]
 for r in panel:
  v,w,u,t=[ord(x) for x in r['values']];a.append([t,t,u,u]);f=w if r['order'] else v;s=v if r['order'] else w;b.append([f]*4);c.append([s]*4)
 out['simple_baselines'][k]={n:{'correct':int((np.array(v)==ys).sum()),'total':ys.size,'strict':int((np.array(v)==ys).all(1).sum())} for n,v in [('latest',a),('first',b),('second',c)]}
for f in sorted((P/'runs').glob('*/*/final.json')):
 d=json.loads(f.read_text());i=json.loads((f.parent/'initial.json').read_text());r=json.loads((f.parent/'receipt.json').read_text());assert sha(f.parent/'model.safetensors')==r['checkpoint_sha256'];assert sha(f.parent/'restart.pt')==r['restart_sha256'];assert r['lock_sha256']==sha(P/'LOCK.json');assert r['parent_sha256']==lock['arms'][r['arm']];m=d['metrics'];audited=0;queries={}
 for k,panel in facts.items():
  if k=='train':continue
  y=np.array([a['targets'] for a in panel]);p=np.array(d['predictions'][k]['prediction']);assert np.array_equal(y,np.array(d['predictions'][k]['target']));good=p==y;assert int(good.sum())==m[k]['correct'] and int(good.all(1).sum())==m[k]['strict'];audited+=y.size
  queries[k]={'pre_owner_switch':int((p[:,0]!=p[:,1]).sum()),'post_owner_switch':int((p[:,2]!=p[:,3]).sum()),'prediction_revision_change':int((p[:,0]!=p[:,2]).sum()),'strict':int(good.all(1).sum())}
 bpb=float(np.mean(d['predictions']['language_window_nll'])/math.log(2));assert abs(bpb-m['language_bpb'])<1e-12
 out['arm_results'][r['arm']]={'receipt':r,'initial_metrics':i['metrics'],'final_metrics':m,'causal_decision_diagnostics':queries,'audited_predictions':audited,'language_delta_bpb':bpb-i['metrics']['language_bpb']}
(P/'AUDIT.json').write_text(json.dumps(out,indent=2)+'\n');print('oracle',oracle,'/',rows,'verified arms',len(out['arm_results']),'audited terminal factual predictions',sum(v['audited_predictions'] for v in out['arm_results'].values()));print('simple baseline',out['simple_baselines']['dev']);
for k,v in out['arm_results'].items():
 m=v['final_metrics'];print(k, m['dev']['correct'],m['dev']['strict'],m['long']['correct'],m['syntax']['correct'],round(m['language_bpb'],4),round(v['language_delta_bpb'],4),v['causal_decision_diagnostics']['dev'])
