"""Natural held-out name recovery. Deterministic case selection from literal ' named NAME' introductions.
No task-specific training, no answer injection; compare next-token logits on identical targets with full versus short prefix.
"""
import json,re,math,argparse,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from reference.model import Model,Config
root=Path(__file__).resolve().parent

def cases():
    v=np.fromfile(root/'corpus'/'valid.bin',dtype='<u2').astype(np.int64);t=json.loads((root/'corpus'/'tokenizer.json').read_text());voc={i:s for s,i in t['model']['vocab'].items()};named=t['model']['vocab']['Ġnamed'];start=0;out=[]
    def complete_name(seq,i):
        if not 0<=i<len(seq)-1:return False
        s=voc[int(seq[i])];n=voc[int(seq[i+1])];return bool(re.fullmatch(r'Ġ[A-Z][a-z]{2,}',s)) and (n.startswith(('Ġ','Ċ')) or bool(re.match(r'[^A-Za-z0-9]',n)))
    for end in np.flatnonzero(v==1):
        doc=v[start:end]
        for i in np.flatnonzero(doc==named):
            if not complete_name(doc,int(i+1)):continue
            target=int(doc[i+1]);matches=np.flatnonzero(doc==target)
            for p in matches:
                p=int(p)
                if p<128 or p<=i+1 or not complete_name(doc,p):continue
                prior=matches[matches<p]
                if len(prior) and 33<=p-int(prior[-1])<=128 and p-(i+1)<=128:
                    out.append(dict(offset=int(start+p),name=voc[target][1:],target=target,distance=p-int(prior[-1]),intro_distance=int(p-i-1),full=doc[p-128:p].tolist(),short=doc[p-32:p].tolist()));break
            else:continue
            break
        start=int(end)+1
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,default=4);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    panel=cases();assert panel;target=torch.tensor([c['target'] for c in panel]);full=torch.tensor([c['full'] for c in panel]);short=torch.tensor([c['short'] for c in panel]);out=root/f'name_{a.shard}.jsonl';assert not out.exists()
    for d in sorted((root/'runs').glob('nano-*'))[a.shard::a.shards]:
        ck=torch.load(d/'checkpoint.pt',weights_only=True,map_location='cpu');ident=ck['identity'];m=Model(Config(**ident['config'])).eval();m.load_state_dict(ck['model'],strict=True);del ck;preds=[]
        with torch.inference_mode():
            for ctx in (full,short):
                rec=[]
                for x,y in zip(ctx.split(16),target.split(16)):
                    logits=m(x)[:,-1];logp=logits.log_softmax(-1);tgt=logp.gather(1,y[:,None]).squeeze(1);rank=(logits>logits.gather(1,y[:,None])).sum(-1)+1;pred=logits.argmax(-1)
                    rec.extend(dict(nll=-float(v),rank=int(r),pred=int(q)) for v,r,q in zip(tgt,rank,pred))
                preds.append(rec)
        row=dict(arm=ident['config']['arm'],seed=ident['seed'],cases=len(panel),full=preds[0],short=preds[1]);
        with out.open('a') as f:f.write(json.dumps(row)+'\n')
        print(d.name,len(panel),sum(r['rank']==1 for r in preds[0]),sum(r['rank']==1 for r in preds[1]),flush=True)
if __name__=='__main__':main()
