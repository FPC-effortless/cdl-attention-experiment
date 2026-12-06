"""Build an evidence-supplied contrastive panel from pinned CLARK-News; never fit to model scores."""
import collections as C,csv,hashlib,json,re,sys
from pathlib import Path
from urllib.parse import urlsplit
def tok(s): return re.findall(r'[^\W_]+',s.casefold())
def norm(s): return ' '+' '.join(tok(s))+' '
def url(s):
 p=urlsplit(s.strip()); return (p.netloc.lower().removeprefix('www.'),p.path.rstrip('/'),p.query)
def sha(b):return hashlib.sha256(b).hexdigest()
def window(src,q):
 b=re.sub(r'\s+',' ',src).strip().encode()
 variants=[]
 for j in range(0,max(1,len(b)-512+1),128):
  w=b[j:j+512]
  if len(w)!=512:continue
  try:w=w.decode()
  except UnicodeDecodeError:continue
  variants.append((len(set(tok(q))&set(tok(w))),-j,w))
 return max(variants,default=(0,0,''))[2]
def make(p):
 qrows=list(csv.DictReader((p/'questions.csv').open()))
 asks=json.loads((p/'timestamp_to_questions.json').read_text())
 raw=json.loads((p/'external_sources.json').read_text())
 hist=C.defaultdict(list); by=C.defaultdict(list); docs=C.defaultdict(list)
 for r in qrows:hist[r['Question']].append(r)
 for r in csv.DictReader((p/'property_to_results.csv').open()):
  if r['selected_link'] and r['subjectLabel'] and r['objectLabel']:
   by[r['propertyLabel'],r['objectLabel'].strip().casefold()].append(r)
 for k,rt in raw.items():
  for t,v in rt.items():
   if v['archive_url'] and v['source_text'].strip() and not (v['source_timestamp'] and v['source_timestamp'][:10]>t[:10]):
    docs[url(k)].append((t,v['archive_url'],v['source_text']))
 def bank(q,a,t,vs):
  links={url(r['selected_link']) for v in vs for r in by[v['Question type'],a.casefold()] if norm(r['subjectLabel']) in norm(q) and (not r['startDate'] or r['startDate']==v['Start timestamp'])}
  return sorted((t0,arch,window(s,q)) for l in links for t0,arch,s in docs[l] if t0<=t)
 first=min(asks); generic=next((t,a,window(s,'')) for t,a,s in sorted(sum(docs.values(),[])) if t<=first and window(s,'') and len(tok(window(s,'')))>=40)
 last={}; panel={}; observed=0
 for t,qs in sorted(asks.items()):
  for q in sorted(set(qs)):
   vs=[v for v in hist[q] if (not v['Known start timestamp'] or v['Known start timestamp']<=t) and (not v['Known end timestamp'] or t<v['Known end timestamp']) and v['Answer'].strip()]
   ss={v['Answer'].strip() for v in vs}
   if len(ss)!=1: continue
   a=ss.pop()
   if a.casefold() in ('yes','no','none') or not 2<=len(a.encode())<=64:continue
   prev=last.get(q);last[q]=(a,t,vs)
   if not prev or prev[0].casefold()==a.casefold(): continue
   observed+=1
   if q in panel:continue
   old,t0,ov=prev
   if norm(old) in norm(a) or norm(a) in norm(old) or any(norm(x) in norm(q) or norm(x) in norm(generic[2]) for x in (old,a)):continue
   before=[(r,s,w) for r,s,w in bank(q,old,t0,ov) if norm(old) in norm(w) and norm(a) not in norm(w)]
   after=[(r,s,w) for r,s,w in bank(q,a,t,vs) if norm(a) in norm(w) and norm(old) not in norm(w)]
   rows=[(b,c) for b in before for c in after if b[1]!=c[1] and b[0]<c[0] and b[2]!=c[2]]
   if not rows:continue
   (x,y)=rows[-1]; panel[q]=dict(id=sha(q.encode()),q=q,answer=[old,a], evidence=[x[2],y[2]], archive=[x[1],y[1]], dates=[t0,t], filler=generic[2],filler_archive=generic[1])
 selected=sorted(panel.values(),key=lambda r:r['id'])[:48]
 return dict(n=len(selected),eligible_one_per_question=len(panel),observed_transitions=observed,inputs={p0.name:sha(p0.read_bytes()) for p0 in [p/'questions.csv',p/'timestamp_to_questions.json',p/'external_sources.json',p/'property_to_results.csv']},ids_sha256=sha(''.join(r['id'] for r in selected).encode()), rows=selected)
if __name__=='__main__':
 panel=make(Path(sys.argv[1]));Path(sys.argv[2]).write_text(json.dumps(panel,ensure_ascii=False));print({k:v for k,v in panel.items() if k!='rows'})
