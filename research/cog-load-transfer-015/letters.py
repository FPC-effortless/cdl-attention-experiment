"""Single-position source counterfactuals; nonce strings have no assigned meaning."""
import os,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import confirm as c
import sweep as s
@torch.inference_mode()
def test(seed):
    fam=json.loads((s.ROOT/"decision.json").read_text())["best"];m,_=c.load(fam,seed);m.eval()
    _,(_,held)=s.old.split(seed);cases=[(w,f) for w in held for f in range(4) if s.old.parity(w,f)==1]
    cases=[cases[i] for i in np.random.default_rng(9415+seed).choice(len(cases),64,replace=False)]
    out={};a,b=s.TEST_WORDS
    for pos in (-1,0,1,2):
        pair=(a,b) if pos<0 else (a[:pos]+b[pos]+a[pos+1:],b[:pos]+a[pos]+b[pos+1:])
        rng=np.random.default_rng(1);rows=[s.render(w,f,s.NAMES,pair,0,rng) for w,f in cases]
        forward=[];reverse=[]
        for j in range(0,len(rows),8):
            z,y=s.old.forward(m,sum(rows[j:j+8],[]));y=y.reshape(-1,4);p=z.argmax(1).reshape(-1,4)
            forward.extend(((p[:,0]==y[:,0])&(p[:,2]==y[:,2])).int().tolist())
            reverse.extend(((p[:,0]==y[:,2])&(p[:,2]==y[:,0])).int().tolist())
        out["/".join(pair)]=dict(first_accept=forward,second_accept=reverse)
    return out
if __name__=="__main__":
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:r=dict(zip(s.SEEDS,ex.map(test,s.SEEDS)))
    (s.ROOT/"letters.json").write_text(json.dumps(r,separators=(",",":")))
