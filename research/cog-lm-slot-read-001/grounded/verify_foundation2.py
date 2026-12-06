import hashlib,json,random,statistics,sys,zipfile,re
from pathlib import Path
with zipfile.ZipFile('foundation-final-receipts.zip') as old:
 base={a:json.loads(old.read(f'{a}-1800.json')) for a in ('cog','attention')}
with zipfile.ZipFile('COG-LM-FOUNDATION-002-step300.zip') as old:
 prior={a:old.read(f'{a}-300.json') for a in ('cog','attention')}
p=Path(sys.argv[1])
s={}
with zipfile.ZipFile(p) as z:
 assert z.testzip() is None
 for name in z.namelist():
  mm=re.fullmatch('(cog|attention)-(300|900|1600|2400)\\.json',name)
  if not mm: continue
  a,n=mm[1],int(mm[2]); rec=json.loads(z.read(name))
  assert (rec['arm'],rec['step'])==(a,n)
  assert rec['meta']['protocol']=='COG-LM-FOUNDATION-002'
  assert rec['meta']['source']=='ebdf2b0c332e2e58c123edb1f77f7408e513cf9415092dd1d268db8ff94df2cf'
  assert rec['meta']['draw']=='e70942ac329ad1c3af85f3c5877a7100c32f6005a26321baf9f8f3e8acc8fea1'
  assert rec['meta']['parents'][a]==base[a]['checkpoint_sha256']
  assert len(rec['rows'])==60 and [v['id'] for v in rec['rows']]==[v['id'] for v in base[a]['rows']]
  assert rec['summary']['bpb']==statistics.mean(x['bpb'] for x in rec['rows'])
  if n==300:assert z.read(name)==prior[a]
  s[a,n]=rec
  print(a,n,rec['summary'],rec['checkpoint_sha256'])
for n in (900,1600,2400):
 if not all((a,n) in s for a in ('cog','attention')):continue
 paired=[d['bpb']-e['bpb'] for d,e in zip(s['cog',n]['rows'],s['attention',n]['rows'])]
 r=random.Random(64331);k=sorted(statistics.mean(r.choices(paired,k=60)) for _ in range(10000))
 print('paired',n,'COG minus attention',statistics.mean(paired),k[249],k[9749],sum(d<0 for d in paired))
