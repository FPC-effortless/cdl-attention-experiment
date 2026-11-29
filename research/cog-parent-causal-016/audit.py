"""Counterfactual state substitutions on unmodified experiment 014 parents."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"cog-load-transfer-015"))
import sweep as s

def patch(a,b,k):
    if k=="self":return a
    if k=="full":return b
    if k=="tail":return (a[0],b[1],*a[2:])
    if k=="side":return (*a[:2],*b[2:])
    l=int(k[-1]);part=k[:-1];layers=list(a[0])
    h,bank=layers[l];h2,bank2=b[0][l]
    if part=="bg":bank=torch.cat((bank[:,:8],bank2[:,8:]),1)
    if part=="slots":bank=torch.cat((bank2[:,:8],bank[:,8:]),1)
    if part=="hidden":h=h2
    layers[l]=(h,bank)
    return (layers,*a[1:])
PARTS=["self","full","tail","side"]+[p+str(l) for l in (0,1) for p in ("bg","slots","hidden")]
@torch.inference_mode()
def run(seed):
    m=s.setup(seed,False).eval();_,(_,worlds)=s.old.split(seed)
    rows=[(w,f) for w in worlds for f in range(4) if s.old.parity(w,f)==1]
    out={}
    for panel in ("load","word","held_first"):
        rng=np.random.default_rng(3315);result=defaultdict(list)
        for ix in range(0,len(rows),12):
            group=rows[ix:ix+12];dst=[];src=[];ys=[]
            for w,f in group:
                pair=s.FAMILIES[f]
                if panel=="load":
                    a=s.render(w,f,s.NAMES,pair,2,rng)
                    b=[(x[:x.index("What code")-24]+" "*24+x[x.index("What code"):],y) for x,y in a]
                    cut=a[0][0].index("What code")
                    assert "Log: " in a[0][0][cut-24:cut]
                else:
                    a=s.render(w,f,s.NAMES,s.TEST_WORDS,0,rng)
                    if panel=="held_first":
                        b=[(x.replace(s.TEST_WORDS[j//2]+":",s.TEST_WORDS[1-j//2][0]+s.TEST_WORDS[j//2][1:]+":"),y) for j,(x,y) in enumerate(a)]
                        cut=a[0][0].index("True:")+1
                    else:
                        b=s.render(w,f,s.NAMES,pair,0,rng)
                        cut=a[0][0].index("True:")+4
                dst.extend(x for x,y in a);src.extend(x for x,y in b);ys.extend(y for x,y in a)
            x=s.old.ids(dst);d=s.old.ids(src);assert torch.equal(x[:,cut:],d[:,cut:])
            _,a=m(x[:,:cut],carry=True);_,b=m(d[:,:cut],carry=True)
            def pred(z):return z[:,-1].argmax(1).reshape(-1,4)
            target=torch.tensor(ys).reshape(-1,4);native=pred(m(x));donor=pred(m(d))
            for k in PARTS:
                pp=pred(m(x[:,cut:],state=patch(a,b,k)))
                if k=="self":assert torch.equal(native,pp)
                if k=="full":assert torch.equal(donor,pp)
                result[k].extend(pp.tolist())
            result["truth"].extend(target.tolist())
        out[panel]=dict(result)
    return out
if __name__=="__main__":
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:result=dict(zip(s.SEEDS,ex.map(run,s.SEEDS)))
    Path(__file__).with_name("raw.json").write_text(json.dumps(result,separators=(",",":")))
