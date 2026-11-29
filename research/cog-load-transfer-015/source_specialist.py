"""Independent extra-vocabulary test on the highest development source-score family."""
import json,os
from concurrent.futures import ProcessPoolExecutor
import torch
import sweep as s
import confirm as c
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.old.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    d=json.loads((s.ROOT/"decision.json").read_text())["development"]
    fam=max(c.FAMS,key=lambda f:sum(sum(d[f"{f}:{seed}"][p]) for seed in s.SEEDS for p in ("words","combined")))
    with ProcessPoolExecutor(3) as ex:rows=list(ex.map(c.extra,[(fam,seed) for seed in s.SEEDS]))
    (s.ROOT/"specialist.json").write_text(json.dumps(dict(family=fam,rows=dict(zip(s.SEEDS,rows))),separators=(",",":")))
