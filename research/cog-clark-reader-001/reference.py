"""Unmatched QA-trained reference, using the same COG-selected text windows."""
import argparse,csv,json
from pathlib import Path
import torch
from transformers import AutoModelForQuestionAnswering,AutoTokenizer
from tokenizers import Tokenizer
from run import clark,digest,metrics,norm
from intake import sha
p=argparse.ArgumentParser();p.add_argument('cog_tokenizer');p.add_argument('clark',type=Path);p.add_argument('reference',type=Path);a=p.parse_args()
torch.set_num_threads(4)
qs={digest(v['Question']):v['Question'] for v in csv.DictReader((a.clark/'questions.csv').open())}
rows,meta=clark(Tokenizer.from_file(a.cog_tokenizer),a.clark)
qmap={k:qs[r['q']] for r in meta for k in r['indices'] if k is not None}
model=AutoModelForQuestionAnswering.from_pretrained(str(a.reference),local_files_only=True,use_safetensors=True).eval()
tok=AutoTokenizer.from_pretrained(str(a.reference),local_files_only=True,use_fast=True)
ix=sorted(qmap); pred={}
with torch.inference_mode():
 for j in range(0,len(ix),16):
    bs=ix[j:j+16]
    tx=[rows[k][3][rows[k][2][0][0]:rows[k][2][-1][1]] for k in bs]
    batch=tok([qmap[k] for k in bs],tx,padding=True,max_length=384,truncation='only_second',return_tensors='pt',return_offsets_mapping=True)
    off=batch.pop('offset_mapping')
    out=model(**batch)
    N=out.start_logits.shape[1]; ii=torch.arange(N); dist=ii[None,:]-ii[:,None]
    valid=torch.tensor([[id==1 for id in batch.sequence_ids(i)] for i in range(len(bs))])
    comb=out.start_logits[:,:,None]+out.end_logits[:,None,:]
    m=(dist>=0)&(dist<20)&valid[:,:,None]&valid[:,None,:]
    value,idx=comb.masked_fill(~m,-1e5).flatten(1).max(-1)
    for i,k in enumerate(bs):
        s,e=divmod(int(idx[i]),N)
        z=norm(tx[i][int(off[i,s,0]):int(off[i,e,1])])
        pred[k]=(z,float(value[i]-out.start_logits[i,0]-out.end_logits[i,0]))
o={}
for agg in ('rank1','max_margin'):
    ans=[]
    for z in meta:
        rr=[pred[i] for i in z['indices'] if i is not None]
        ans.append((rr[0] if agg=='rank1' else max(rr,key=lambda j:j[1]))[0] if rr else '')
    o[agg]=metrics(meta,ans)
print(json.dumps(dict(model='deepset/minilm-uncased-squad2',revision=(a.reference/'REVISION').read_text().strip(),model_parameters=sum(x.numel() for x in model.parameters()),artifacts={x.name:sha(x) for x in a.reference.iterdir() if x.is_file() and x.suffix in ('.json','.txt','.safetensors')},results=o),indent=2))
