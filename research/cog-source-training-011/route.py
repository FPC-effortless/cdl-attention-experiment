"""Measure the earlier source marker's effect after direct training on revision decisions."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from fit import build_model, design, ids, render
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"cog-source-revision-010"))
from measure import geometry


def inject(rec,don,part):
    if part=="whole":return don
    blocks=[]
    for i,((h,b),(other,c)) in enumerate(zip(rec[0],don[0])):
        bank=torch.cat([c[:,:8] if part=="protected" else b[:,:8],
                        c[:,8:] if part in ("background",f"background{i}") else b[:,8:]],1)
        blocks.append((other if part=="fast" else h,bank))
    return blocks,rec[1],don[2] if part=="slow" else rec[2]

@torch.no_grad()
def run(m,seed):
    _,worlds=design(seed);rows=[];maxdiff=np.zeros(3);parity=0.
    for i in range(0,len(worlds),16):
        group=[render(w,"familiar") for w in worlds[i:i+16]]
        states=[];geom=[]
        for k in (0,2):
            histories=[w[k][0].split("What code")[0] for w in group]
            x=ids(histories)
            _,pre,_=m(x[:,:-3],features=True)
            key,_,value,rate,_=geometry(m,x[:,-3:-2],pre[1])
            geom.append((key,value,rate))
            _,state,_=m(x[:,-3:],state=pre,features=True);states.append(state)
        maxdiff=np.maximum(maxdiff,[float((a-b).abs().max()) for a,b in zip(*geom)])
        qs=[ids(["What code"+w[k][0].split("What code")[1] for w in group]) for k in (0,1)]
        pred={}
        for source in (0,1):
            for part in ("native","background0","background1","background","protected","fast","slow","whole"):
                st=states[source] if part=="native" else inject(states[source],states[1-source],part)
                values=[]
                for k,q in enumerate(qs):
                    z=m(q,state=st,features=True)[0][:,-1]
                    if part=="native" and i==0:
                        direct=m(ids([w[2*source+k][0] for w in group]))[:,-1]
                        parity=max(parity,float((direct-z).abs().max()))
                    values.append((z.argmax(-1)-48).numpy())
                pred[source,part]=np.stack(values,1)
        for j,w in enumerate(group):
            rows.append(dict(y=[c-48 for _,c in w],p={f"{s}/{p}":v[j].tolist() for (s,p),v in pred.items()}))
    assert parity<.002 and max(maxdiff)==0
    return dict(parity=parity,maxdiff=maxdiff.tolist(),rows=rows)

if __name__=="__main__":
    torch.set_num_threads(1);root=Path(sys.argv[1]);out={}
    for file in sorted((root/"weights").glob("C-*.pt")):
        _,s,_=file.stem.split("-");model=build_model("C",int(s));model.load_state_dict(torch.load(file,weights_only=True));model.eval()
        out[file.stem]=run(model,int(s))
    (root/"route.json").write_text(json.dumps(out,separators=(",",":")))
