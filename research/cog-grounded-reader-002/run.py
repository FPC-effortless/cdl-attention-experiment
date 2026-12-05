import hashlib,json,sys,time,unicodedata,zipfile,re
from collections import defaultdict,Counter
from pathlib import Path
import torch
import numpy as np
from transformers import AutoModelForQuestionAnswering,AutoTokenizer
p=Path(sys.argv[1]); root=Path(sys.argv[2]); out=Path(sys.argv[3]); out.mkdir(exist_ok=True)
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv)>4 else 6)
tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
model=AutoModelForQuestionAnswering.from_pretrained(root,use_safetensors=True,local_files_only=True).eval()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
with zipfile.ZipFile(p) as z:
 dev=next(x for x in z.namelist() if x.endswith('/quoref-dev-v0.1.json'))
 blob=z.read(dev)
data=json.loads(blob)['data']
rows=[]; contexts=[]; groups=[]
for i,doc in enumerate(data):
 for para in doc['paragraphs']:
  context=para['context']; j=len(contexts); contexts.append(context);groups.append(i)
  for q in para['qas']:
   rows.append((i,j,q['id'],q['question'],q['answers']))
lens=[len(x) for x in tok(contexts,add_special_tokens=False,verbose=False)['input_ids']]
order=sorted(range(len(contexts)),key=lambda j:(lens[j],j))
mismatch={}
for k,j in enumerate(order):
 other=next(b for b in sorted((x for x in range(len(order)) if groups[order[x]]!=groups[j]),key=lambda x:(abs(lens[order[x]]-lens[j]),abs(x-k),x)))
 mismatch[j]=order[other]
@torch.inference_mode()
def predict(batch, wrong=False):
 cs=[contexts[mismatch[r[1]] if wrong else r[1]] for r in batch]
 enc=tok([r[3] for r in batch],cs,truncation='only_second',max_length=384,stride=96,
     return_overflowing_tokens=True,return_offsets_mapping=True,padding=True,return_tensors='pt')
 mapping=enc.pop('overflow_to_sample_mapping').tolist()
 offsets=enc.pop('offset_mapping').tolist()
 ans=model(**enc)
 start=ans.start_logits; end=ans.end_logits
 first={}; best={}; window_counts=Counter(mapping)
 for w,i in enumerate(mapping):
  ids=enc.sequence_ids(w); pos=[j for j,x in enumerate(ids) if x==1]
  if not pos: continue
  idx=torch.tensor(pos); delta=idx[None,:]-idx[:,None]
  scores=start[w,idx,None]+end[w,None,idx]-(start[w,0]+end[w,0])
  scores.masked_fill_((delta<0)|(delta>=30),-torch.inf)
  k=int(scores.argmax()); a=pos[k//len(pos)]; b=pos[k%len(pos)]
  lo=offsets[w][a][0]; hi=offsets[w][b][1]
  v=(float(scores.flatten()[k]),cs[i][lo:hi],lo,hi)
  first.setdefault(i,v)
  if i not in best or v[0]>best[i][0]: best[i]=v
 return [(first[i],best[i],window_counts[i]) for i in range(len(batch))]
start=time.perf_counter()
path=out/'predictions.jsonl'
resume_at=0
if '--resume' in sys.argv[5:] and path.exists():
 raw=path.read_bytes().splitlines(keepends=True)
 prior=[json.loads(l) for l in raw if l.endswith(b'\n')]
 assert len({r['id'] for r in prior})==len(prior)
 for old,row in zip(prior,rows,strict=False):
  assert (old['article'],old['paragraph'],old['id'])==row[:3]
 assert len(prior)<=len(rows)
 # Resume at a complete original batch to preserve exactly the tensor shapes.
 resume_at=len(prior) if len(prior)==len(rows) else len(prior)//12*12
 print(f'Verified ordered partial rows: {len(prior)}; resuming at {resume_at}',flush=True)
 keep=b''.join(raw[:resume_at])
 if path.read_bytes()!=keep:
  tmp=path.with_suffix('.resume-tmp'); tmp.write_bytes(keep); tmp.replace(path)
with path.open('a' if resume_at else 'w') as f:
 for b in range(resume_at,len(rows),12):
  batch=rows[b:b+12]; n=predict(batch); m=predict(batch,True)
  for r,x,y in zip(batch,n,m):
   rec=dict(id=r[2],article=r[0],paragraph=r[1],mismatch_article=groups[mismatch[r[1]]],multi_span=None,n_windows=x[2],first=x[0],all=x[1],mismatch=y[1])
   f.write(json.dumps(rec,ensure_ascii=False)+'\n')
  f.flush()
  if b%240==0: print(b,flush=True)
(out/'manifest.json').write_text(json.dumps(dict(model_revision=(root/'REVISION').read_text().strip(),model_sha256=sha(root/'model.safetensors'),source_zip_sha256=sha(p),dev_json_sha256=hashlib.sha256(blob).hexdigest(),num_articles=len(data),num_contexts=len(contexts),num_questions=len(rows),resume_at=resume_at,invocation_seconds=time.perf_counter()-start,python=sys.version,torch=torch.__version__,numpy=np.__version__,protocol_sha256=sha(Path('PROTOCOL.md'))),indent=2)+'\n')
