import hashlib,json,os,shutil,subprocess,sys,zipfile
from pathlib import Path
import numpy as np
zipped=Path(sys.argv[1]).resolve()
official_hash=sys.argv[2]
base=Path(__file__).resolve().parent.parent
out=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(zipped.read_bytes())==official_hash
names={f'{s}-{a}' for s in (17,29,43) for a in ('main','future_tokens','future_latent')}
wrong=json.loads((base/'results/MISMATCH.json').read_bytes())
with zipfile.ZipFile(base/'upstream.zip') as ds:
 dev=ds.read(next(n for n in ds.namelist() if n.endswith('/quoref-dev-v0.1.json')))
 paras=[(i,q['context']) for i,d in enumerate(json.loads(dev)['data']) for q in d['paragraphs']]
with zipfile.ZipFile(zipped) as z, zipfile.ZipFile(base.parent/'cog-jepa-001/qualification-collection/COG-JEPA-001-QA.zip') as heads:
 assert z.testzip() is None
 assert set(z.namelist())=={n+'.jsonl' for n in names}|{'START.json','RUN.log','EXIT'}
 assert z.read('EXIT').strip()==b'0'
 start=json.loads(z.read('START.json')); assert start['optimizer_steps']==0 and start['checkpoints']==9 and 'RTX PRO 6000' in start['gpu']
 assert start['quoref_sha256']==sha((base/'upstream.zip').read_bytes()) and start['mismatch_sha256']==sha((base/'results/MISMATCH.json').read_bytes())
 assert start['fit_sha256']==sha((base.parent/'cog-jepa-001/collection/COG-JEPA-001-fits.zip').read_bytes())
 assert start['heads_sha256']==sha((base.parent/'cog-jepa-001/qualification-collection/COG-JEPA-001-QA.zip').read_bytes())
 assert start['runner_sha256']==sha((base/'followup_cog.py').read_bytes())
 receipts={}
 for l in z.read('RUN.log').decode().splitlines():
  if not l.startswith('{'):continue
  j=json.loads(l); n=f"{j['seed']}-{j['arm']}"; assert n not in receipts
  assert j['questions']==2418 and j['dev_sha256']==sha(dev)
  assert j['head_sha256']==sha(heads.read('head-'+n+'.pt'))
  assert j['windows']>=4836 and j['seconds']>0
  receipts[n]=j
 assert set(receipts)==names
 table={}
 for n in sorted(names):
  dst=out/n; dst.mkdir(exist_ok=True)
  pred=z.read(n+'.jsonl'); seen=set()
  for l in pred.splitlines():
   r=json.loads(l); assert r['id'] not in seen; seen.add(r['id'])
   m=wrong[r['id']]; i=r['paragraph']; j=m['paragraph']
   assert r['article']==paras[i][0] and r['mismatch_article']==m['article']==paras[j][0]!=r['article']
   for k,pidx in [('first',i),('all',i),('mismatch',j)]:
    v,s,lo,hi=r[k]; assert np.isfinite(v) and paras[pidx][1][lo:hi]==s and s
  assert seen==set(wrong) and len(seen)==2418
  (dst/'predictions.jsonl').write_bytes(pred)
  shutil.copy2(base/'results/OVERLAP.json',dst/'OVERLAP.json')
  cmd=[sys.executable,str(base/'score.py'),str(base/'upstream.zip'),str(dst)]
  subprocess.run(cmd,cwd=base,env={**os.environ,'PYTHONPATH':str(base/'deps')},check=True,stdout=subprocess.DEVNULL)
  table[n]=json.loads((dst/'metrics.json').read_text())
passes={a:all(table[f'{s}-{a}']['admit_reference'] for s in (17,29,43)) for a in ('main','future_tokens','future_latent')}
res=dict(metrics=table,receipts=receipts,run=start,input_archive_sha256=official_hash,
 entire_arm_passes_reading_gate=passes,admitted_for_revision=any(passes.values()),optimizer_updates=0)
(out/'VERIFIED_REPLAY.json').write_text(json.dumps(res,indent=2)+'\n')
for n,t in table.items():print(n,t['all']['overall'],t['mismatch']['overall'],t['all']['overlap_screened'],t['paired_em_differences'])
print('passes',passes)
