"""Reconstruct the reference's length-matched mismatch panel without answer labels."""
import json,sys,zipfile
from pathlib import Path
from transformers import AutoTokenizer
data,z,out=map(Path,sys.argv[1:]); tok=AutoTokenizer.from_pretrained(z,local_files_only=True)
with zipfile.ZipFile(data) as h:
 d=json.loads(h.read(next(x for x in h.namelist() if x.endswith('/quoref-dev-v0.1.json'))))
p=[(i,x) for i,a in enumerate(d['data']) for x in a['paragraphs']]
lens=[len(x) for x in tok([q['context'] for _,q in p],add_special_tokens=False,verbose=False)['input_ids']]
order=sorted(range(len(p)),key=lambda j:(lens[j],j))
result={}
for k,j in enumerate(order):
 x=min((x for x in range(len(order)) if p[order[x]][0]!=p[j][0]),key=lambda x:(abs(lens[order[x]]-lens[j]),abs(x-k),x))
 b=order[x]
 for q in p[j][1]['qas']:result[q['id']]=dict(article=p[b][0],paragraph=b)
out.write_text(json.dumps(result,separators=(',',':'))+'\n')
