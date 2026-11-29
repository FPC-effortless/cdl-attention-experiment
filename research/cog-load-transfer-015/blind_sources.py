"""One fixed, newly reserved source vocabulary for the targeted spelling repair."""
import json,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import sweep as s
import confirm as c
import spelling as sp
import lex_search as lex
NEW=(("Sworn","Shaky"),("Cited","Dodgy"),("Legit","Phony"),("Verity","Canard"),("Solid","Fishy"),("Credible","Doctored"))
seen={w for pair in s.TRAIN_WORDS+s.FAMILIES+lex.EXTRA+sp.PAIRS+c.WORDS2+(s.TEST_WORDS,s.DEV_WORDS) for w in pair}
assert all(a not in seen and b not in seen and len(a)==len(b) for a,b in NEW)
@torch.inference_mode()
def run(job):
    seed,kind=job
    if kind in ("followup","completed"):
        i=json.loads((s.ROOT/"spelling.json").read_text())["best"] if kind=="followup" else 1;m=sp.build(seed,i)
        m.load_state_dict(torch.load(s.ROOT/"weights"/f"spell-{i}-{seed}.pt",weights_only=True))
    else:m=c.load(kind,seed)[0]
    m.eval();_,(_,held)=s.old.split(seed)
    cases=[(w,f) for w in held for f in range(4) if s.old.parity(w,f)==1]
    cases=[cases[i] for i in np.random.default_rng(9415+seed).choice(len(cases),64,replace=False)]
    results={}
    for idx,pair in enumerate(NEW+c.WORDS2):
        for stress in (0,1):
            rng=np.random.default_rng(61615);names=c.NAMES2[idx%4] if stress else s.NAMES
            rows=[s.render(w,f,names,pair,2*stress,rng) for w,f in cases];flags=[]
            for k in range(0,len(rows),8):
                z,y=s.old.forward(m,sum(rows[k:k+8],[]));flags.extend((z.argmax(1)==y).reshape(-1,4).all(1).int().tolist())
            results[f"{idx}:{stress}"]=flags
    return results
if __name__=="__main__":
    torch.set_num_threads(1);d=json.loads((s.ROOT/"decision.json").read_text())
    jobs=[(seed,kind) for kind in ("parent",d["best"],"followup") for seed in s.SEEDS]
    with ProcessPoolExecutor(4) as ex:r=list(ex.map(run,jobs))
    (s.ROOT/"blind_sources.json").write_text(json.dumps(dict(new=NEW,previous=c.WORDS2,rows={f"{seed}:{kind}":v for (seed,kind),v in zip(jobs,r)}),separators=(",",":")))
