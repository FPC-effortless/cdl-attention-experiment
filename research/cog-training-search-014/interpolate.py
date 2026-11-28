"""Search single-checkpoint weight interpolations under a prose-loss constraint."""
import hashlib,json,os
from concurrent.futures import ProcessPoolExecutor
import torch
import search as s
from stress import group
# Fractions from CE-only weights in (write, read/combine, remaining weights).
RULES=((0,0,0),(.125,.125,.125),(.25,.25,.25),(.5,.5,.5),(.75,.75,.75),
       (.5,0,0),(0,.5,0),(.5,.5,0),(0,0,.25))
def evaluate(job):
    seed,index,audit=job;h=json.loads((s.HERE/"horizon.json").read_text())["horizon"]
    raw,ce=[torch.load(s.WEIGHTS/f"curve-{label}-{seed}-{h}.pt",weights_only=True) for label in ("selected","matched_ce")]
    weights={}
    for n,v in raw.items():
        g=group(n);i=0 if g=="write" else 1 if g in ("read_address","combine") else 2
        alpha=RULES[index][i];weights[n]=torch.lerp(v,ce[n],alpha) if v.is_floating_point() else v
    m=s.build_model("C",seed);m.load_state_dict(weights)
    if audit:torch.save(weights,s.WEIGHTS/f"interpolated-{seed}.pt")
    return s.eval_model(m,seed,int(audit),audit)
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    jobs=[(seed,i,False) for i in range(len(RULES)) for seed in s.SEEDS]
    with ProcessPoolExecutor(3) as ex:rows=list(ex.map(evaluate,jobs))
    cells=[rows[i:i+3] for i in range(0,len(rows),3)]
    eligible=[i for i,cell in enumerate(cells) if all(r["bpb"]<=base["bpb"]+.3 for r,base in zip(cell,cells[0]))]
    def value(i):
        cell=cells[i]
        return sum(r["strict"]/r["n"]+.4*r["binding"]/r["grids"] for r in cell)/3+.25*min(r["strict"]/r["n"] for r in cell)
    best=max(eligible,key=value)
    with ProcessPoolExecutor(3) as ex:audit=list(ex.map(evaluate,[(seed,best,True) for seed in s.SEEDS]))
    (s.HERE/"interpolation.json").write_text(json.dumps(dict(rules=RULES,development=cells,eligible=eligible,best=best,audit=audit)))
