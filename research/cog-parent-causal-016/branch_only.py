"""Compare native logits, branch logits, and their learned blend on identical inputs."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from audit import s
import confirm as c
@torch.inference_mode()
def evaluate(seed):
    model,_=c.load("cond",seed);model.eval();_,(_,ws)=s.old.split(seed)
    cases=[(w,f) for w in ws for f in range(4) if s.old.parity(w,f)==1]
    out={}
    for panel in s.PANEL:
        rng=np.random.default_rng(3315);flags=[]
        for i in range(0,len(cases),12):
            rows=sum([s.render(w,f,s.TEST_NAMES if panel in ("names","combined") else s.NAMES,s.TEST_WORDS if panel in ("words","combined") else s.FAMILIES[f],2 if panel in ("load","combined") else 0,rng) for w,f in cases[i:i+12]],[])
            x,y=s.old.tensor(rows);z,g,_,_=model.memory(x)
            ok=(z[:,-1].argmax(1)==y).reshape(-1,4).all(1)
            flags.extend(ok.int().tolist())
        out[panel]=flags
    return out
if __name__=="__main__":
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:r=dict(zip(s.SEEDS,ex.map(evaluate,s.SEEDS)))
    Path(__file__).with_name("branch.json").write_text(json.dumps(r,separators=(",",":")))
