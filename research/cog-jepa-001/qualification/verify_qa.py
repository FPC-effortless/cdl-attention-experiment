"""Check locked COG-JEPA QA dataset alignment and paired raw score arithmetic."""
import hashlib,json,statistics,sys,zipfile
from pathlib import Path
p=Path(sys.argv[1]); expect=sys.argv[2]; raw=p.read_bytes(); assert hashlib.sha256(raw).hexdigest()==expect
expected={f'{s}-{a}' for s in (17,29,43) for a in ('main','future_tokens','future_latent')}
with zipfile.ZipFile(p) as z:
 assert z.testzip() is None
 assert set(z.namelist())=={f'{k}.jsonl' for k in expected}|{f'head-{k}.pt' for k in expected}|{'QUALIFICATION.json'}
 q=json.loads(z.read('QUALIFICATION.json'))
 assert set(q['score'])==expected and q['mode']=='top1-only'
 group={}; base=None; details={}
 for k,fit in q['score'].items():
  r=list(map(json.loads,z.read(k+'.jsonl').splitlines())); keys=[tuple(x[n] for n in ('q','cut','kind','before')) for x in r]
  assert len(r)==1518 and (base is None or base==keys); base=keys
  assert all((x["before"] is None) or (0<=x["before"]<i and r[x["before"]]["q"]==x["q"] and r[x["before"]]["cut"]<x["cut"]) for i,x in enumerate(r))
  v=fit['metrics']; metrics={}
  for sl in ('stable','changed','first','all'):
   ids=[i for i,x in enumerate(r) if x['kind']==sl or sl=='all']; pp=[i for i in ids if r[i]['before'] is not None]
   em=sum(r[i]['exact'] for i in ids); both=sum(r[i]['exact'] and r[r[i]['before']]['exact'] for i in pp)
   assert (len(ids),len(pp),em,both)==tuple(v[sl][n] for n in ('n','paired_n','em','both'))
   metrics[sl]={n:v[sl][n] for n in ('n','paired_n','em','both','before_correct','stale')}
  assert metrics['changed']['n']==metrics['changed']['paired_n']==492 and metrics['stable']['n']==529
  details[k]=metrics
 for s in (17,29,43):
  j=details[f'{s}-future_latent']
  for a,c in q['compare'].items():
   b=details[f'{s}-{a}']
   assert abs(c['per_seed'][str(s)]['pair_delta_pp']-100*(j['changed']['both']-b['changed']['both'])/492)<1e-9
   assert abs(c['per_seed'][str(s)]['stable_delta_pp']-100*(j['stable']['em']-b['stable']['em'])/529)<1e-9
 out={'archive_sha256':expect,'archive_bytes':len(raw),'frozen_cores':9,'head_fits_scored':9,'scored_snapshots_per_fit':1518,'score':details,'compare':q['compare'],'passes_quality_gate':q['passes_quality_gate'],'deployment_cost_verified':q['deployment_cost_verified'],'persistent_writes_qualified':q['persistent_writes_qualified']}
 Path('VERIFIED_QA.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(out,indent=1))
