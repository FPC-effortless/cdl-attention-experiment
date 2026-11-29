"""Check the name-diversity repair on four additional disjoint rosters."""
import os,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import sweep as s
import confirm as c
import conditioned
from name_repeat import CASES
@torch.inference_mode()
def audit(job):
    seed,initial,wide=job;i=json.loads((s.ROOT/"cond_audit.json").read_text())["best"]
    m=conditioned.build(seed,i,initial);m.load_state_dict(torch.load(s.ROOT/"weights"/f"names{wide}_{initial}-{i}-{seed}.pt",weights_only=True));m.eval()
    _,(_,held)=s.old.split(seed);cases=[(w,f) for w in held for f in range(4) if s.old.parity(w,f)==1]
    subset=np.random.default_rng(9415+seed).choice(len(cases),64,replace=False)
    out=[]
    for names in c.NAMES2:
        rng=np.random.default_rng(61615)
        rows=[s.render(cases[i][0],cases[i][1],names,s.FAMILIES[cases[i][1]],0,rng) for i in subset]
        flags=[]
        for i in range(0,len(rows),8):
            z,y=s.old.forward(m,sum(rows[i:i+8],[]));flags.extend((z.argmax(1)==y).reshape(-1,4).all(1).int().tolist())
        out.append(flags)
    return out
if __name__=="__main__":
    torch.set_num_threads(1);jobs=[(seed,init,w) for w in (0,1) for seed,init in CASES]
    with ProcessPoolExecutor(3) as ex:r=list(ex.map(audit,jobs))
    (s.ROOT/"fresh_names.json").write_text(json.dumps({f"{seed}:{init}:{wide}":v for (seed,init,wide),v in zip(jobs,r)},separators=(",",":")))
