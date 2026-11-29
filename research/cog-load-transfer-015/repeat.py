"""Replicate the conditioned branch on the failed parent at fixed data order."""
import os,json
from concurrent.futures import ProcessPoolExecutor
import torch
import conditioned as c
import lag_search as ls
import sweep as s
def run(initial):
    seed=9731;i=json.loads((s.ROOT/"cond_audit.json").read_text())["best"]
    ls.build=lambda seed,i:c.build(seed,i,initial)
    ls.CONFIGS=[(64,.0025)]*3
    prefix=f"repeat{initial}"
    ls.train(("long",seed,i,1024),prefix=prefix)
    m=c.build(seed,i,initial);m.load_state_dict(torch.load(s.ROOT/"weights"/f"{prefix}-{i}-{seed}.pt",weights_only=True))
    return s.assess(m,seed,True,True)
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.old.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    seeds=(13115,34115)
    with ProcessPoolExecutor(2) as ex:results=dict(zip(seeds,ex.map(run,seeds)))
    (s.ROOT/"repeat.json").write_text(json.dumps(results,separators=(",",":")))
