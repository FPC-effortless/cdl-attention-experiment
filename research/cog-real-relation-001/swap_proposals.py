"""Decouple entity proposals from relation scoring using learned proposals only."""
import json
from pathlib import Path
import numpy as np
import torch
from train import CUTS, Model, doc, encode, groups, metrics, owners, predicted, read

@torch.inference_mode()
def evaluate_pair(models,ds,cuts):
    rows={k:[] for k in cuts}
    for j in range(0,len(ds),16):
        batch=ds[j:j+16];x,_=encode(batch)
        outs=[model(x) for model in models]
        T=[t.argmax(-1).numpy() for _,t in outs]
        for i,d in enumerate(batch):
            for key,cut in cuts.items():
                proposal,scorer=key
                spans=predicted(T[proposal][i],len(d['toks']))
                gs=groups(spans,d['toks']);own=owners(gs,d)
                ok={a for a in own if a is not None}
                ids=[a if a is not None else -1-k for k,a in enumerate(own)]
                s=models[scorer].pairs(outs[scorer][0][i],gs).sigmoid().numpy()
                a,b,r=np.where(s>=cut)
                p={}
                for A,B,R in zip(a,b,r):
                    if A==B: continue
                    k=(ids[A],ids[B],int(R))
                    p[k]=max(p.get(k,0.),float(s[A,B,R]))
                cap={k for k in d['exact'] if k[0] in ok and k[1] in ok}
                rows[key].append((d,p,ids,cap,spans))
    return rows

def main():
    torch.set_num_threads(1)
    names=['local','attention']
    data,_=read()
    codes=sorted({r['r'] for d in data[0] for r in d['labels']})
    all_codes=codes+sorted({r['r'] for ds in data for d in ds for r in d['labels']}-set(codes))
    rel={c:i for i,c in enumerate(all_codes)}
    dev,test=[[doc(d,rel) for d in ds] for ds in data[1:]]
    seed=107
    models=[]
    for a in names:
        model=Model(a,len(codes)).eval()
        model.load_state_dict(torch.load(f'{a}-{seed}.pt',map_location='cpu',weights_only=True));models.append(model)
    keys=[(a,b) for a in range(2) for b in range(2)]
    dv=evaluate_pair(models,dev,{k:.1 for k in keys})
    cuts={k:max((metrics(dv[k],c) for c in CUTS),key=lambda m:m['F1'])['threshold'] for k in keys}
    tst=evaluate_pair(models,test,cuts)
    out={f'{names[p]}_proposes__{names[s]}_scores':metrics(tst[p,s],cuts[p,s]) for p,s in keys}
    for a in names:
        same=out[f'{a}_proposes__{a}_scores']
        first=json.loads(Path(f'{a}-{seed}.json').read_text())['test']
        # Dot product rounding can change predictions exactly at the threshold.
        assert abs(first['F1']-same['F1'])<.0002,(a,first,same)
    Path('SWAP.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
