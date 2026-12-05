"""Check that teacher alignment uses identical COG span lists across batching."""
import json,torch
from distill import P,SRC,SEEDS,base
@torch.no_grad()
def proposals(model,docs,size):
    out=[]
    for j in range(0,len(docs),size):
        d=docs[j:j+size]
        x,_=base.encode(d);_,t=model(x)
        for ss,row in zip(t,d):
            out.append(base.predicted(ss.argmax(-1).numpy(),len(row['toks'])))
    return out
def main():
    torch.set_num_threads(1)
    ds,_=base.read()
    v=json.loads((P/'RESULTS.json').read_text())
    rel={c:i for i,c in enumerate(v['relation_codes']+v['unseen'])}
    tr=[base.doc(x,rel) for x in ds[0]]
    all=[]
    for s in SEEDS:
        m=base.Model('local',len(v['relation_codes'])).eval()
        m.load_state_dict(torch.load(SRC.parent/'cog-real-relations'/f'local-{s}.pt',weights_only=True))
        a=proposals(m,tr,12);b=proposals(m,tr,16)
        match=sum(x==y for x,y in zip(a,b));all.append(dict(seed=s,exact_span_lists=match,documents=len(a)))
        assert match==len(a)
    from pathlib import Path
    Path('PROPOSAL_CHECK.json').write_text(json.dumps(all,indent=2)+'\n');print(all)
if __name__=='__main__':main()
