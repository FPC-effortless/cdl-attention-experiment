import argparse, collections, csv, hashlib, json, math, re, statistics, random
from pathlib import Path
from urllib.parse import urlsplit
from functools import lru_cache

def tokens(s): return re.findall(r"[^\W_]+",s.casefold())
def url(s):
 p=urlsplit(s.strip()); return (p.netloc.lower().removeprefix('www.'),p.path.rstrip('/'),p.query)
def sha(p): return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def evaluate(p):
 prow=list(csv.DictReader((p/'property_to_results.csv').open()))
 qrows=list(csv.DictReader((p/'questions.csv').open()))
 asks=json.loads((p/'timestamp_to_questions.json').read_text())
 raw=json.loads((p/'external_sources.json').read_text())
 hist=collections.defaultdict(list)
 for r in qrows:
  hist[r['Question']].append(r)
 docs=[]; seen=set()
 for t,link,r in sorted((t,k,v) for k,rt in raw.items() for t,v in rt.items()):
  archive=r['archive_url']
  if not archive or archive in seen or not r['source_text'].strip():continue
  seen.add(archive)
  if r['source_timestamp'] and r['source_timestamp'][:10]>t[:10]:
   continue
  c=collections.Counter(tokens(r['source_text']))
  docs.append((t,link,c,sum(c.values())))
 by=collections.defaultdict(list)
 for r in prow:
  if r['selected_link'] and r['subjectLabel'] and r['objectLabel']:
   by[r['propertyLabel'],r['objectLabel'].strip().casefold()].append(r)
 last={}; scores=[]; cuts=[]; paired=[]
 for t,qs in sorted(asks.items()):
  elig=[i for i,(d,*_) in enumerate(docs) if d<=t]; df=collections.Counter()
  for i in elig:df.update(docs[i][2].keys())
  ix=collections.defaultdict(list)
  for i in elig:ix[url(docs[i][1])].append(i)
  avg=statistics.mean(docs[i][3] for i in elig)
  transitions=collections.Counter()
  for q in sorted(set(qs)):
   valid=[r for r in hist[q] if (not r['Known start timestamp'] or r['Known start timestamp']<=t) and (not r['Known end timestamp'] or t<r['Known end timestamp']) and r['Answer'].strip()]
   answers={r['Answer'].strip().casefold() for r in valid}
   if len(answers)!=1: transitions['no_unique_answer']+=1;continue
   a=next(iter(answers))
   if a in ('yes','no','none'): transitions['binary_or_none']+=1;continue
   prior=last.get(q)
   mode='first' if prior is None else 'stable' if a==prior[0] else 'changed'
   last[q]=(a,None)
   links={url(r['selected_link']) for v in valid for r in by[v['Question type'],a] if ' '+ ' '.join(tokens(r['subjectLabel']))+' ' in ' '+' '.join(tokens(q))+' ' and (not r['startDate'] or r['startDate']==v['Start timestamp'])}
   gold={i for l in links for i in ix[l]}
   transitions[mode]+=1
   if not gold: transitions[mode+'_unmapped']+=1;continue
   qt=set(tokens(q))
   def score(i):
    c=docs[i][2]; dv=.25+.75*docs[i][3]/avg
    return sum(math.log1p((len(elig)-df[w]+.5)/(df[w]+.5))*(2.2*c[w])/(c[w]+1.2*dv) for w in qt if c[w])
   s={i:score(i) for i in elig}
   # Conservative date tie-break versus a bounded recency prior. Neither sees answer labels.
   from datetime import date
   today=date.fromisoformat(t[:10])
   fresh={i:2**(-(today-date.fromisoformat(docs[i][0][:10])).days/365.25) for i in elig}
   ranks={}
   for k in ('recent','bm25','bm25_recent'):
    if k=='recent': order=sorted(elig,key=lambda i:(docs[i][0],-i),reverse=True)
    else:order=sorted(elig,key=lambda i:(s[i]+(2*fresh[i] if k=='bm25_recent' else 0),docs[i][0],-i),reverse=True)
    ranks[k]=next(j for j,i in enumerate(order,1) if i in gold)
   qhash=hashlib.sha256(q.encode()).hexdigest()
   scores.append(dict(cut=t,q=qhash,slice=mode,ranks=ranks))
   if mode=='changed' and prior[1] is not None:paired.append((ranks,prior[1]))
   last[q]=(a,ranks)
  cuts.append(dict(cut=t,documents=len(elig),**transitions))
 out={}
 for mode in ('first','stable','changed','all'):
  rows=[r for r in scores if mode=='all' or r['slice']==mode]
  out[mode]=dict(n=len(rows),unique_questions=len({r['q'] for r in rows}),metrics={k:{'r1':sum(r['ranks'][k]<=1 for r in rows),'r5':sum(r['ranks'][k]<=5 for r in rows),'mrr':sum(1/r['ranks'][k] for r in rows)/max(1,len(rows))} for k in ('recent','bm25','bm25_recent')})
 bq=collections.defaultdict(list)
 for r in scores:
  if r['slice']=='changed':bq[r['q']].append(r)
 vals=[(sum((r['ranks']['bm25_recent']==1)-(r['ranks']['bm25']==1) for r in rr),len(rr)) for rr in bq.values()]
 rng=random.Random(107); diffs=[]
 for i in range(2000):
  pick=rng.choices(vals,k=len(vals));diffs.append(sum(x for x,_ in pick)/sum(y for _,y in pick))
 diffs.sort()
 pair=dict(n=len(paired),**{k:{'both_r1':sum(a[k]<=1 and b[k]<=1 for a,b in paired),'both_r5':sum(a[k]<=5 and b[k]<=5 for a,b in paired)} for k in ('recent','bm25','bm25_recent')})
 return dict(paired_changed=pair,changed_r1_delta_query_bootstrap95=[diffs[50],diffs[1949]],hashes={x:sha(p/x) for x in ('external_sources.json','timestamp_to_questions.json','questions.csv','property_to_results.csv')},released_question_strings=len(hist),annotation_rows=len(prow),versioned_documents=len(docs),cutoffs=cuts,results=out),scores
if __name__=='__main__':
 pa=argparse.ArgumentParser();pa.add_argument('path',type=Path); a=pa.parse_args()
 report,scores=evaluate(a.path);Path('RESULTS.json').write_text(json.dumps(report,indent=2)+'\n')
 Path('ranks.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in scores))
 print(json.dumps(report,indent=2))
