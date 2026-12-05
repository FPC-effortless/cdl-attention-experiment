"""Evaluator-only evidence coverage; labels never used in inference."""
import collections,json
from pathlib import Path
import torch
from evidence import decode,read,Model
def main():
    torch.set_num_threads(1)
    raw,_=read()
    codes=sorted({r['r'] for d in raw[0] for r in d['labels']})
    rel={c:i for i,c in enumerate(codes)}
    summary=[]
    for seed in [107,113,127]:
        frozen=Model('local',len(codes)).eval()
        frozen.load_state_dict(torch.load(f'../cog-real-relations/local-{seed}.pt',weights_only=True))
        rows=decode(frozen,raw[2],rel)
        out=collections.Counter()
        for audit,row in zip(raw[2],rows):
            d,h,c,near,far,ids,pos=row
            lookup=collections.defaultdict(list)
            for i,v in enumerate(ids):
                if v>=0:lookup[v].append(i)
            ev=collections.defaultdict(set)
            for p in audit['labels']:
                ev[p['h'],p['t'],rel[p['r']]].update(p['evidence'])
            for (a,b,r),e in ev.items():
                out['all_triples']+=1
                if not e:continue
                out['annotated_evidence']+=1
                if a==b or a not in lookup or b not in lookup:continue
                i,j=lookup[a][0],lookup[b][0]
                out['eligible']+=1
                out['near_any']+=bool(e.intersection(near[i,j].tolist()))
                out['far_any']+=bool(e.intersection(far[i,j].tolist()))
                out['near_all']+=e.issubset(near[i,j].tolist())
                out['far_all']+=e.issubset(far[i,j].tolist())
        summary.append(dict(seed=seed,**out))
    Path('AUDIT_EVIDENCE.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))
if __name__=='__main__':main()
