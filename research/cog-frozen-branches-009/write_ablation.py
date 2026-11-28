"""Suppress a first-layer background update at a single suffix byte during frozen inference."""
import json
from pathlib import Path
import sys
from localize import build_model, ids, NAMES, pairs, pools, torch, np, substitute

@torch.no_grad()
def evaluate(m,seed):
    _,worlds=pools(seed);result={}
    for start in range(0,64,8):
        g=worlds[start:start+8]
        pre=[s for w in g for s in pairs(w,"before")]
        _,base,_=m(ids(pre),features=True)
        ys=np.array([[w[2],w[3],w[3],w[2]] for w in g])
        for c in ("delay","record","rumor"):
            full=[s for w in g for s in pairs(w,c)]
            x=ids([s[len(t):] for s,t in zip(full,pre)])
            trajectory=[base]
            for pos in range(x.shape[1]):
                _,st,_=m(x[:,pos:pos+1],state=trajectory[-1],features=True)
                trajectory.append(st)
            for pos in [*range(x.shape[1]),"none","all"]:
                if pos=="none":st=trajectory[-1]
                elif pos=="all":
                    st=base
                    for i in range(x.shape[1]):
                        _,nxt,_=m(x[:,i:i+1],state=st,features=True)
                        st=substitute(nxt,st,(0,))
                else:
                    st=substitute(trajectory[pos+1],trajectory[pos],(0,))
                    if pos+1<x.shape[1]:
                        _,st,_=m(x[:,pos+1:],state=st,features=True)
                pred=[]
                for j in (0,1):
                    q=ids([f"What code for {NAMES[w[j]]}?" for w in g for _ in range(2)])
                    pred.append(m(q,state=st,features=True)[0][:,-1].argmax(-1).numpy()-48)
                ok=(np.stack(pred,1).reshape(-1,4)==ys).all(1)
                result.setdefault(c+"/"+str(pos),[]).extend(ok.astype(int).tolist())
    return result

if __name__=="__main__":
    root=Path(sys.argv[1]);torch.set_num_threads(1);out={}
    for seed in (9731,9743,9769):
        m=build_model("C",seed);m.load_state_dict(torch.load(root/"weights"/f"C-{seed}-delay.pt",weights_only=True));m.eval()
        out[seed]=evaluate(m,seed)
    (root/"write_ablation.json").write_text(json.dumps(out,separators=(",",":")))
