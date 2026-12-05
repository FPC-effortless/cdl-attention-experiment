"""Article- and subject-disjoint staging for the DWIE -> CLARK-News study."""
import argparse, collections as C, csv, hashlib, json, re, unicodedata
from pathlib import Path
def sha(b):return hashlib.sha256(b).hexdigest()
def words(t):return re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',t).casefold())
def h8(t):return hashlib.blake2b(t.encode(),digest_size=8).digest()
def shingles(w):return {h8(' '.join(w[i:i+8])) for i in range(len(w)-7)}
def main():
 p=argparse.ArgumentParser();p.add_argument('dwie',type=Path);p.add_argument('custody',type=Path);p.add_argument('clark',type=Path);p.add_argument('--out',type=Path,default=Path('data'));a=p.parse_args()
 d=a.clark/'external_sources.json'; b=d.read_bytes()
 assert sha(b)=='7cced9f9757b46aa277e42da7df52a75b2e1196fdcc771d323178554ea7bc43b'
 corpus=json.loads(b)
 exact={}; inverted=C.defaultdict(list); sizes={}; seen=set()
 for url,versions in sorted(corpus.items()):
  for date,v in sorted(versions.items()):
   t=v.get('source_text','')
   if not t.strip():continue
   w=words(t); key=sha(' '.join(w).encode())
   if key in seen:continue
   seen.add(key); exact[key]=sha((url+'|'+date).encode())
   ss=shingles(w); sizes[exact[key]]=len(ss)
   for h in ss:inverted[h].append(exact[key])
 subjects={}
 for r in csv.DictReader((a.clark/'property_to_results.csv').open()):
  w=tuple(words(r['subjectLabel']))
  # Single-token surnames and ordinary terms are intentionally not an identity oracle.
  if 2<=len(w)<=12:subjects[w]=sha(' '.join(w).encode())
 by=C.defaultdict(list)
 for w,key in subjects.items():by[w[0]].append((w,key))
 m=json.loads(a.custody.read_text()); rows=[]; textrows=[]; unique=set()
 alltrain=sorted((r for r in m['results'] if 'train' in r['split_tags']),key=lambda r:sha(r['id'].encode()))
 assert len(alltrain)==702
 for i,r in enumerate(alltrain):
  f=a.dwie/(r['id']+'.json');t=json.loads(f.read_text())['content'];u=t.encode()
  assert hashlib.sha1(u).hexdigest()==r['expected_sha1']
  w=words(t);normalized=sha(' '.join(w).encode()); g=shingles(w)
  counts=C.Counter(j for x in g for j in inverted.get(x,()))
  candidates=[(v,j) for j,v in counts.items() if v>=8 and v/min(len(g),sizes[j])>=.40]
  entities=sorted({key for j,x in enumerate(w) for e,key in by.get(x,()) if tuple(w[j:j+len(e)])==e})
  why=('exact-article' if normalized in exact else 'near-article' if candidates
       else 'known-subject-phrase' if entities else 'duplicate-dwie' if normalized in unique else None)
  unique.add(normalized)
  fold='dev' if i<88 else 'train'
  z=dict(id=r['id'],fold=fold,normalized_sha256=normalized,source_sha256=sha(u),words=len(w),excluded=why,shared_shingles_max=max(counts.values(),default=0),excluded_subject_hashes=entities)
  rows.append(z)
  if why is None:textrows.append(dict(id=r['id'],fold=fold,text=t))
 a.out.mkdir(exist_ok=True,parents=True)
 b=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in textrows).encode()
 (a.out/'LOCAL_DWIE.jsonl').write_bytes(b)
 o=dict(method='NFKC casefold words exact; disallow >=8 shared 8-grams and 40% containment vs any CLARK source; quarantine exact contiguous multiword CLARK subject phrases (not alias-independent entity isolation)',dwie_train_official=702,official_test_accessed=False,clark_unique_normalized_articles=len(exact),clark_subject_phrases=len(subjects),retained=C.Counter(x['fold'] for x in rows if not x['excluded']),excluded=C.Counter(x['excluded'] for x in rows if x['excluded']),pinned_input_sha256={x:sha((a.clark/x).read_bytes()) for x in ('external_sources.json','property_to_results.csv','questions.csv','timestamp_to_questions.json')},local_training_sha256=sha(b),rows=rows)
 (a.out/'AUDIT.json').write_text(json.dumps(o,indent=2)+'\n')
 print({k:o[k] for k in ('retained','excluded','clark_unique_normalized_articles','clark_subject_phrases','local_training_sha256')})
if __name__=='__main__':main()
