"""Test one global write-gate operating point selected without audit outcomes."""
import json,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import sweep as s
import confirm as c
GRID=[(1,0)]+[(t,off) for t in (1.,2.) for off in (-3.,-1.5,-.5,.5,1.5,3.)]
def apply(m,setting):
    t,o=setting
    layer=getattr(m,"write",None)
    if layer is None:layer=getattr(m,"in_gate",None)
    if layer is None:return False
    with torch.no_grad():layer.weight.mul_(t);layer.bias.mul_(t).add_(o)
    return True
def run(job):
    seed,index,phase=job;fam=json.loads((s.ROOT/"decision.json").read_text())["best"]
    m,p=c.load(fam,seed);apply(m,GRID[index]);audit=phase=="audit"
    if audit and index:torch.save(m.state_dict(),s.ROOT/"weights"/f"gate-{seed}.pt")
    flags=s.assess(m,seed,audit,phase!="short")
    return {k:sum(v)/len(v) for k,v in flags.items()} if not audit else flags
def evaluate(phase,indices):
    jobs=[(seed,i,phase) for i in indices for seed in s.SEEDS]
    with ProcessPoolExecutor(4) as ex:rows=list(ex.map(run,jobs))
    return {i:rows[k*3:k*3+3] for k,i in enumerate(indices)}
def metric(rows):return np.mean([r["words"]+r["combined"] for r in rows])
def eligible(rows,ref):
    return all(np.mean([r[p] for r in rows])>=np.mean([r[p] for r in ref])-.03 for p in ("load","names","normal"))
if __name__=="__main__":
    torch.set_num_threads(1)
    short=evaluate("short",list(range(len(GRID))))
    allowed=[i for i,r in short.items() if eligible(r,short[0])]
    finalists=sorted(set([0]+sorted(allowed,key=lambda i:metric(short[i]),reverse=True)[:3]))
    full=evaluate("full",finalists);valid=[i for i,r in full.items() if eligible(r,full[0])]
    best=max(valid,key=lambda i:metric(full[i]));audit=evaluate("audit",[best])[best]
    (s.ROOT/"gate_calibration.json").write_text(json.dumps(dict(grid=GRID,screen=short,development=full,best=best,audit=audit),separators=(",",":")))
