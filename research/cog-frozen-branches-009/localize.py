"""Swap background-state rows in one layer at a time, in both directions."""
import json
from pathlib import Path
import sys
from assay import build_model, ids, NAMES, pairs, pools, torch, np

def substitute(rec,don,layers):
    core=[]
    for i,((h,bank),(_,other)) in enumerate(zip(rec[0],don[0])):
        core.append((h,torch.cat([bank[:,:8],other[:,8:]],1) if i in layers else bank))
    return core,rec[1],rec[2]

@torch.no_grad()
def evaluate(m,seed):
    _,worlds=pools(seed);out={}
    for start in range(0,len(worlds),8):
        group=worlds[start:start+8]
        pre=[s for w in group for s in pairs(w,"before")]
        _,prefix,_=m(ids(pre),features=True);states={}
        for c in ("delay","record","rumor"):
            full=[s for w in group for s in pairs(w,c)]
            _,states[c],_=m(ids([s[len(t):] for s,t in zip(full,pre)]),state=prefix,features=True)
        truth=np.array([[w[2],w[3],w[3],w[2]] for w in group])
        for rec,don in (("delay","record"),("record","delay"),("delay","rumor"),("rumor","delay")):
            for name,layers in (("none",()),("first",(0,)),("second",(1,)),("both",(0,1))):
                hybrid=substitute(states[rec],states[don],layers)
                pred=[]
                for j in (0,1):
                    q=ids([f"What code for {NAMES[w[j]]}?" for w in group for _ in range(2)])
                    pred.append(m(q,state=hybrid,features=True)[0][:,-1].argmax(-1).numpy()-48)
                right=(np.stack(pred,1).reshape(-1,4)==truth).all(1)
                out.setdefault(f"{rec}<-{don}/{name}",[]).extend(right.astype(int).tolist())
    return out

if __name__=="__main__":
    torch.set_num_threads(1);root=Path(sys.argv[1]);out={}
    for seed in (9731,9743,9769):
        m=build_model("C",seed)
        m.load_state_dict(torch.load(root/"weights"/f"C-{seed}-delay.pt",weights_only=True));m.eval()
        out[seed]=evaluate(m,seed)
    (root/"localize.json").write_text(json.dumps(out,separators=(",",":")))
