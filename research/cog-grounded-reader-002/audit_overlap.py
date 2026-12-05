import gzip,hashlib,json,re,sys,zipfile
from collections import defaultdict,Counter
from pathlib import Path
qa,dwie,quoref,out=map(Path,sys.argv[1:])
def split(x):return re.findall(r"[a-z0-9]+",x.casefold())
def digest(w):return hashlib.sha256(' '.join(w).encode()).hexdigest()
def shingles(w): return {hashlib.blake2b(' '.join(w[i:i+8]).encode(),digest_size=8).digest() for i in range(len(w)-7)}
def pars(o):return [(a.get('url',a.get('title','')),p['context']) for a in o['data'] for p in a['paragraphs']]
with zipfile.ZipFile(quoref) as z:
 dev=pars(json.loads(z.read(next(x for x in z.namelist() if x.endswith('/quoref-dev-v0.1.json')))))
 tr=pars(json.loads(z.read(next(x for x in z.namelist() if x.endswith('/quoref-train-v0.1.json')))))
sq=pars(json.loads(qa.read_text()))
with gzip.open(dwie,'rt') as f:
 doc=[json.loads(l) for l in f]
field=next(k for k in ('text','document','content') if k in doc[0])
sources={'squad_locked_train_only':sq,'dwie_manifest_all_local':[(d.get('id',''),d[field]) for d in doc],
         'quoref_train':tr}
normd=[split(d[1]) for d in dev]; shd=[shingles(x) for x in normd]
mapping=defaultdict(list)
for i,s in enumerate(shd):
 for h in s:mapping[h].append(i)
ret={}
for label,rows in sources.items():
 hashes={digest(w) for w in normd}; exact=set(); close=set()
 for _,t in rows:
  w=split(t)
  if (h:=digest(w)) in hashes:exact.add(h)
  s=shingles(w); c=Counter(i for h in s for i in mapping.get(h,()))
  close.update(i for i,n in c.items() if n>=8 and n>=0.40*min(len(s),len(shd[i])))
 ds={str(t) for t,_ in dev if t}; ss={str(t) for t,_ in rows if t}
 ret[label]=dict(paragraphs_or_documents=len(rows),exact_development_text_hashes=len(exact),
    dev_paragraphs_with_near_overlap=len(close),excluded_paragraph_indices=sorted(close|{i for i,w in enumerate(normd) if digest(w) in exact}),exact_source_id_or_title_overlap=len(ds&ss))
Path(out).write_text(json.dumps(ret,indent=2)+'\n');print(json.dumps(ret,indent=2))
