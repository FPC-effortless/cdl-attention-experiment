"""Out-of-fold keyed decoding on the exact native success-to-failure transitions."""
from pathlib import Path
import json
import sys
from assay import NAMES, build_model, ids, get_state, pairs, pools, probe, torch, np

@torch.no_grad()
def test(model,seed,native):
    train,held=pools(seed);worlds=train+held
    keys=np.array([q for a,b,*_ in worlds for q in (a,b,a,b)])
    y=np.array([v for _,_,x,z,_,_ in worlds for v in (x,z,z,x)])
    folds=np.repeat(np.random.default_rng(7041).permutation(72)%6,4)
    features={}
    for c in ("delay","record","rumor"):
        chunks=[]
        for start in range(0,72,8):
            rows=worlds[start:start+8]
            pre=[s for w in rows for s in pairs(w,"before")]
            full=[s for w in rows for s in pairs(w,c)]
            _,st,_=model(ids(pre),features=True)
            _,st,_=model(ids([s[len(t):] for s,t in zip(full,pre)]),state=st,features=True)
            x=torch.cat([get_state(st,p) for p in ("fast","protected","background","slow")],1)
            chunks.append(np.repeat(x.numpy(),2,axis=0))
        features[c]=np.concatenate(chunks)
    target=y.reshape(-1,4)[8:]
    blank=(np.array(native["delay"]["pred"])==target).all(1)
    result={}
    for c in ("record","rumor"):
        right=(np.array(native[c]["pred"])==target).all(1)
        lost=blank&~right
        result[c]={"lost":int(lost.sum())}
        for source in ("delay",c):
            p=np.empty_like(y)
            for f in range(6):
                for k in range(4):
                    tr=(folds!=f)&(keys==k);te=(folds==f)&(keys==k)
                    if te.any():
                        p[te]=probe(features[source][tr],features[c][te],y[tr],y[te])
            correct=(p.reshape(-1,4)[8:]==target)
            result[c][source]=dict(all_digits_on_lost=int(correct[lost].all(1).sum()),single_on_lost=int(correct[lost].sum()),all_grids=int(correct.all(1).sum()))
    return result

if __name__=="__main__":
    torch.set_num_threads(1)
    root=Path(sys.argv[1]);out={}
    for p in sorted((root/"results").glob("C-*.json")):
        d=json.loads(p.read_text());model=build_model("C",d["seed"])
        model.load_state_dict(torch.load(root/"weights"/(p.stem+".pt"),weights_only=True));model.eval()
        out[p.stem]=test(model,d["seed"],d["native"])
    (root/"lost.json").write_text(json.dumps(out,indent=2))
