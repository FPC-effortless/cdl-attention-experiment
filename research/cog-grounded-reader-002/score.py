import hashlib,json,sys,types,zipfile
from pathlib import Path
import numpy as np
import official_drop
# Load upstream evaluator unmodified without unrelated AllenNLP dependencies.
for n in ('allennlp_models','allennlp_models.rc','allennlp_models.rc.tools'):
 sys.modules[n]=types.ModuleType(n)
sys.modules['allennlp_models.rc.tools'].drop=official_drop
import official_quoref
p=Path(sys.argv[1]); o=Path(sys.argv[2])
with zipfile.ZipFile(p) as z:
 src=z.read(next(n for n in z.namelist() if n.endswith('/quoref-dev-v0.1.json')))
gold=json.loads(src); answers=official_quoref._get_answers_from_data(gold)
ct=[]; expected={}
for i,a in enumerate(gold['data']):
 for pa in a['paragraphs']:
  j=len(ct); ct.append((i,pa['context']))
  for x in pa['qas']:
   assert x['id'] not in expected
   expected[x['id']]=(i,j)
rows=[json.loads(l) for l in (o/'predictions.jsonl').read_text().splitlines()]
assert set(expected)=={x['id'] for x in rows} and len(expected)==len(rows)
for r in rows:
 assert expected[r['id']]==(r['article'],r['paragraph']) and r['mismatch_article']!=r['article']
 for k in ('first','all'):
  _,s,a,b=r[k]; assert s==ct[r['paragraph']][1][a:b] and len(s)>0
def stats(vals):
 a=np.array(vals,float)
 return dict(n=len(vals),exact=int(a[:,0].sum()),em=100*a[:,0].mean(),f1=100*a[:,1].mean())
overlap=json.loads((o/'OVERLAP.json').read_text())
excluded=set().union(*(set(x['excluded_paragraph_indices']) for x in overlap.values()))
out={}; allvals={}
for k in ('first','all','mismatch'):
 pred={r['id']:r[k][1] for r in rows}; em,f1=official_quoref.evaluate_json(gold,pred)
 vals=[official_drop.get_metrics(pred[r['id']],tuple(answers[r['id']])) if answers[r['id']][0].strip() else (0,0) for r in rows]
 assert np.allclose([em,f1],np.mean(vals,axis=0))
 allvals[k]=np.array(vals)
 out[k]=dict(overall=stats(vals),single=stats([v for r,v in zip(rows,vals) if len(answers[r['id']])==1]),
   multi=stats([v for r,v in zip(rows,vals) if len(answers[r['id']])>1]),
   multiwindow=stats([v for r,v in zip(rows,vals) if r['n_windows']>1]),
   overlap_screened=stats([v for r,v in zip(rows,vals) if r['paragraph'] not in excluded]))
g=np.array([r['article'] for r in rows]); size=np.bincount(g)
rnd=np.random.default_rng(20261205)
s=rnd.integers(len(size),size=(5000,len(size))); intervals={}
for other in ('first','mismatch'):
 d=allvals['all'][:,0]-allvals[other][:,0]
 means=100*np.bincount(g,weights=d)[s].sum(1)/size[s].sum(1)
 intervals[other]=dict(pp=100*d.mean(),cluster_ci_95=np.percentile(means,[2.5,97.5]).tolist())
out['paired_em_differences']=intervals
out['admit_reference']=bool(out['all']['overall']['em']>=30 and intervals['mismatch']['pp']>=20)
out['upstream_scorer_sha256']={x:hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in ('official_quoref.py','official_drop.py')}
(o/'metrics.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
