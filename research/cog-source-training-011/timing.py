"""Locate when swapping first-layer background state can transfer the learned source decision."""
from pathlib import Path
import json
import sys
from route import inject
from fit import build_model, design, ids, render, torch

@torch.no_grad()
def test(model,worlds):
    out={}
    for i in range(0,len(worlds),16):
        g=[render(w,"familiar") for w in worlds[i:i+16]]
        xs=[ids([w[2*s][0].split("What code")[0] for w in g]) for s in (0,1)]
        for label,remaining in (("before_marker",12),("after_marker",9),("before_digit",3),("after_digit",2)):
            states=[model(x[:,:-remaining],features=True)[1] for x in xs]
            pred=[]
            for s in (0,1):
                st=inject(states[s],states[1-s],"background0")
                _,st,_=model(xs[s][:,-remaining:],state=st,features=True)
                for j in (0,1):
                    q=ids(["What code"+w[j][0].split("What code")[1] for w in g])
                    pred.append(model(q,state=st,features=True)[0][:,-1].argmax(-1).tolist())
            hits=[all(pred[j][n]==w[(j+2)%4][1] for j in range(4)) for n,w in enumerate(g)]
            out[label]=out.get(label,0)+sum(hits)
    return out

if __name__=="__main__":
    torch.set_num_threads(1);root=Path(sys.argv[1]);out={}
    for seed in (9731,9743,9769):
        name=f"C-{seed}-varied"
        r=json.loads((root/"results"/(name+".json")).read_text())["metrics"]["familiar"]
        _,held=design(seed)
        subset=[w for w,p in zip(held,r["predictions"]) if p==[v-48 for _,v in render(w,"familiar")]]
        model=build_model("C",seed);model.load_state_dict(torch.load(root/"weights"/(name+".pt"),weights_only=True));model.eval()
        out[name]=dict(total=len(subset),transferred=test(model,subset))
    (root/"timing.json").write_text(json.dumps(out,indent=2))
