"""Screen the actual SQuAD paragraphs admitted to supervised readout training."""
import argparse, collections as C, csv, json
from pathlib import Path
from audit import words,shingles,sha
def main():
 p=argparse.ArgumentParser();p.add_argument('squad',type=Path);p.add_argument('clark',type=Path);p.add_argument('--out',type=Path,default=Path('data'));a=p.parse_args()
 parsed=json.loads(a.squad.read_text()); cms=(a.clark/'external_sources.json').read_bytes()
 assert sha(cms)=='7cced9f9757b46aa277e42da7df52a75b2e1196fdcc771d323178554ea7bc43b'
 ss=C.defaultdict(list);lens={}; seen=set()
 for u,vs in sorted(json.loads(cms).items()):
  for date,v in sorted(vs.items()):
   w=words(v.get('source_text','')); h=sha(' '.join(w).encode())
   if h in seen:continue
   seen.add(h); f=shingles(w);lens[h]=len(f)
   for s in f:ss[s].append(h)
 keys=C.defaultdict(set)
 for r in csv.DictReader((a.clark/'property_to_results.csv').open()):
  e=tuple(words(r['subjectLabel']))
  if 2<=len(e)<=12:keys[e[0]].add(e)
 out=[]; why=C.Counter()
 for arow in parsed['data']:
  curr=[]
  for par in arow['paragraphs']:
   w=words(par['context']); f=shingles(w); h=sha(' '.join(w).encode())
   c=C.Counter(d for z in f for d in ss.get(z,()))
   reason=('exact' if h in seen else 'near' if any(k>=8 and k/min(len(f),lens[z])>=.40 for z,k in c.items())
           else 'subject' if any(tuple(w[i:i+len(e)])==e for i,t in enumerate(w) for e in keys.get(t,())) else None)
   if reason:why[reason]+=1
   else:curr.append(par)
  if curr:out.append({'title':arow['title'],'paragraphs':curr})
 b=json.dumps({'version':parsed['version'],'data':out},ensure_ascii=False,separators=(',',':')).encode()
 a.out.mkdir(exist_ok=True,parents=True);(a.out/'LOCAL_SQUAD.json').write_bytes(b)
 metrics=dict(source_squad_sha256=sha(a.squad.read_bytes()),filtered_squad_sha256=sha(b),clark_external_sources_sha256=sha(cms),paragraphs_excluded=why,retained_articles=len(out),retained_paragraphs=sum(len(d['paragraphs']) for d in out))
 (a.out/'QA_AUDIT.json').write_text(json.dumps(metrics,indent=2)+'\n')
 print(metrics)
if __name__=='__main__':main()
