"""All official dev questions, official DROP/Quoref exact & F1, evidence vs unrelated."""
import argparse, collections, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from official_drop import get_metrics
from reader import confirm,load,predict,split,sha,QUOREF_SHA

p=argparse.ArgumentParser()
for x in ('data','checkpoint','mismatch','out'): p.add_argument(x,type=Path)
p.add_argument('--device',default='cuda')
p.add_argument('--limit',type=int)
p.add_argument('--smoke',action='store_true')
a=p.parse_args()
confirm(not a.limit or a.smoke,'partial scoring must be marked smoke')
confirm(sha(a.data.read_bytes())==QUOREF_SHA,'incorrect dataset')
confirm(sha(a.mismatch.read_bytes())=='809152a4e09cf3fed5be2e3679a21dca3c1b33d652e3f312a2a8d99182741772','incorrect mismatch map')
torch.set_num_threads(2)
m,t=load(a.checkpoint,a.device,a.smoke)
pars=[(i,pa) for i,doc in enumerate(split(a.data,'dev')) for pa in doc['paragraphs']]
mismatch=json.loads(a.mismatch.read_text())
questions=[(i,j,pa['context'],q) for j,(i,pa) in enumerate(pars) for q in pa['qas']]
confirm(len(questions)==2418 and len({q['id'] for _,_,_,q in questions})==2418,'incorrect panel')
buckets=collections.defaultdict(list)
lat=[]
with a.out.open('x') as f:
    for i,j,c,q in questions[:a.limit]:
        w=mismatch[q['id']]
        ai,bad=pars[w['paragraph']]
        confirm(ai==w['article'] and ai!=i,'incorrect mismatch article')
        now=time.perf_counter()
        pred=predict(m,t,q['question'],c,a.device)
        lat.append(1000*(time.perf_counter()-now))
        mis=predict(m,t,q['question'],bad['context'],a.device)
        gold=tuple(r['text'] for r in q['answers'])
        results=[get_metrics(v['answer'],gold) if v['answer'] and gold[0].strip() else (0,0) for v in (pred,mis)]
        for k in ('all','single' if len(gold)==1 else 'multi'): buckets[k].append(results)
        f.write(json.dumps(dict(id=q['id'],article=i,paragraph=j,correct=pred,unrelated=mis,scores=results),ensure_ascii=False)+'\n')
        if (len(lat)%100)==0: print('scored',len(lat),flush=True)
def summarize(v):
    z=np.array(v)
    return dict(n=len(v),with_evidence_em=int(z[:,0,0].sum()),unrelated_em=int(z[:,1,0].sum()),mean_scores=z.mean(0).tolist())
s=dict(checkpoint_sha256=sha(a.checkpoint.read_bytes()),smoke=a.smoke,scoring_device=a.device,scores={k:summarize(v) for k,v in buckets.items()},latency_definition='batch-one correct-evidence request including tokenizer/windowing and offset extraction; no generation',p50_ms=float(np.quantile(lat,.50)),p95_ms=float(np.quantile(lat,.95)))
a.out.with_suffix('.summary.json').write_text(json.dumps(s,indent=2)+'\n')
print(s)
