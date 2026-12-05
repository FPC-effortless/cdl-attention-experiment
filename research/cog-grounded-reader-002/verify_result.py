import hashlib,json,zipfile
from pathlib import Path
path=Path('COG-GROUNDED-READER-002.zip')
with zipfile.ZipFile(path) as z:
 assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())
 names=set()
 for l in z.read('SHA256SUMS').decode().splitlines():
  d,n=l.split('  ',1); names.add(n)
  assert hashlib.sha256(z.read(n)).hexdigest()==d
 assert names|{'SHA256SUMS'}==set(z.namelist())
 m=json.loads(z.read('results/metrics.json'))
 v=json.loads(z.read('results/manifest.json'))
 rows=[json.loads(l) for l in z.read('results/predictions.jsonl').splitlines()]
 mp=json.loads(z.read('results/MISMATCH.json'))
 assert len(rows)==len({r['id'] for r in rows})==v['num_questions']==2418
 assert all(r['mismatch_article']==mp[r['id']]['article']!=r['article'] for r in rows)
 for k in ('first','all','mismatch'):
  q=m[k]['overall']
  assert q['n']==2418 and abs(q['exact']*100/q['n']-q['em'])<1e-10
 drop=m['all']['overall']['em']-m['mismatch']['overall']['em']
 assert abs(drop-m['paired_em_differences']['mismatch']['pp'])<1e-10
 assert m['admit_reference']==(m['all']['overall']['em']>=30 and drop>=20)
 assert z.read('REPORT.md')==Path('REPORT.md').read_bytes()
print(json.dumps(dict(archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),report_sha256=hashlib.sha256(Path('REPORT.md').read_bytes()).hexdigest(),metrics=m,manifest=v)))
