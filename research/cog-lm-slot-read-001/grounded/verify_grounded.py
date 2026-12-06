"""Verify exact parent, sample alignment, final checkpoint, and development decision."""
import hashlib,json,math,statistics,sys,zipfile
from pathlib import Path
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
r=Path(sys.argv[1]);p=Path(sys.argv[2])
with zipfile.ZipFile(r) as z:
 assert z.testzip() is None and z.read('EXIT').strip()==b'0'
 out=json.loads(z.read('COMPLETE.json'))
 assert out['baseline']==json.loads(z.read('BASELINE.json'))
 gate=json.loads(z.read('LOCKED_PROTOCOL.json'))
 assert (gate['dev_questions'],gate['gate_min_exact'],gate['gate_gap_over_each_control'])==(192,48,39)
 m=out['meta']
 assert m['parent_sha256']=='cb56547b116ef3e0cb5500d7b2001716f55982d5c034d278ea8b37fc78a154ed'
 assert (m['eligible_train'],m['eligible_dev'],m['steps'],m['seed'],m['batch'])==(10091,1054,360,9483,8)
 assert m['dev_panel_sha256']=='22a1b18be359eb36c0bb26397ebf6a5f02530ded6e765ac7cb42844df3c5d64b'
 assert m['draw_sha256']=='f440b591899262ec6f8fe589d755636128a5be727f14f36f4fd9ed935ebd454c'
 assert hashlib.sha256(z.read('grounded_train.py')).hexdigest()==m['runner_sha256']=='538eb495a7c0f9978ce0524940be58fa80f4bf5ea0a62728629ebb0f2d74cb04'
 log=z.read('LIVE.log').decode()
 assert all(f'GROUND_STEP {i} ' in log for i in (1,*range(30,361,30))) and 'GROUND_COMPLETE' in log
 assert sha(p)==out['checkpoint_sha256']
 rows={'baseline':out['baseline'],**out['candidate']}
 ids=[v['id'] for v in rows['baseline']['rows']]
 assert len(set(ids))==len(ids)==192
 assert hashlib.sha256(''.join(ids).encode()).hexdigest()==m['dev_panel_sha256']
 for k,x in rows.items():
  assert x['n']==192 and [v['id'] for v in x['rows']]==ids,k
  assert x['exact']==sum(v['exact'] for v in x['rows']) and all(v['exact'] in (0,1) for v in x['rows'])
  assert all(0<=v['f1']<=1 for v in x['rows'])
  assert math.isclose(x['f1'],statistics.mean(v['f1'] for v in x['rows']),abs_tol=1e-13)
 supplied=rows['supplied']['exact']
 qualified=supplied>=48 and all(supplied-rows[k]['exact']>=39 for k in ('none','unrelated'))
 print(json.dumps(dict(pass_gate=qualified,scores={k:{q:v[q] for q in ('n','exact','f1')} for k,v in rows.items()},weights_sha256=sha(p),evidence_sha256=sha(r)),indent=2))
