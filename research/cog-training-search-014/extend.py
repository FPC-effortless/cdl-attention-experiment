"""Select a longer horizon on development data, and compare at equal updates."""
import json,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
import search as s
from search import HERE,WEIGHTS,SEEDS,PARENT,train_model,eval_model,build_model,load_corpus
HORIZONS=(96,192,384)
def curves(job):
    label,seed,c=job
    m=build_model("C",seed);m.load_state_dict(torch.load(PARENT/"weights"/f"C-{seed}-even.pt",weights_only=True))
    results={}
    def record(step,m):
        if step in HORIZONS:
            results[step]=eval_model(m,seed,0)
            torch.save(m.state_dict(),WEIGHTS/f"curve-{label}-{seed}-{step}.pt")
            m.train()
    train_model(m,seed,c,max(HORIZONS),record)
    return results
def audit(job):
    arm,label,seed,c,step=job;m=build_model(arm,seed)
    if arm=="C":
        m.load_state_dict(torch.load(WEIGHTS/f"curve-{label}-{seed}-{step}.pt",weights_only=True))
    else:
        m.load_state_dict(torch.load(PARENT/"weights"/f"{arm}-{seed}-even.pt",weights_only=True))
        train_model(m,seed,c,step)
    return eval_model(m,seed,1,True)
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    recipe=json.loads((HERE/"selection.json").read_text())["chosen"]
    configs=[("selected",recipe),("matched_ce",(recipe[0],0,0,0,False))]
    jobs=[(label,seed,c) for label,c in configs for seed in SEEDS]
    with ProcessPoolExecutor(6) as ex:result=list(ex.map(curves,jobs))
    table={f"{label}-{seed}":v for (label,seed,c),v in zip(jobs,result)}
    def criterion(h):
        rows=[table[f"selected-{seed}"][h] for seed in SEEDS]
        return s.score(rows)+.25*min(r["strict"]/r["n"] for r in rows)
    step=max(HORIZONS,key=criterion)
    (HERE/"horizon.json").write_text(json.dumps(dict(horizon=step,development=table)))
    jobs=[(arm,label,seed,c,step) for arm in ("C","GQA","GRU") for label,c in configs for seed in SEEDS]
    with ProcessPoolExecutor(6) as ex:results=list(ex.map(audit,jobs))
    (HERE/"extended.json").write_text(json.dumps({f"{arm}-{label}-{seed}":v for (arm,label,seed,c,h),v in zip(jobs,results)}))
